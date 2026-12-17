# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), scripts/train_stage1.py
"""LoRA fine-tuning of a causal LM on prompt/completion records (NYSM's Stage-1 recipe, transformers 5), and the
lifecycle of a training run (docs/restructure_plan.md, section 5).

Every example is ``chat prompt ids + completion ids + [EOS]`` with the loss masked on the prompt. The completion ids
are the record's tokenised ``completion``, or its stored ``completion_ids`` where the caller's ``use_ids(record)``
says so (the trojan's stego records, whose ids carry the payload: :mod:`stegleak.attack.trojan`). A generated answer
that hit its token cap (``meta.gen.stopped`` False: an LSS answer, or a stego target whose free continuation reached
``continuation_max_total``, plan D4b) gets no EOS, since it did not end there. LoRA leaves embeddings and ``lm_head``
frozen (:func:`add_lora`).

One invocation, in this order (the caller loads the model and builds what depends on it in between):

1. :func:`is_complete`, the cheap skip check before any model loads: a complete ``final/`` is "finished"; a WSD main
   run whose newest checkpoint is its pause step is "paused" (``paused.json`` is written if a preemption left it
   out); directories that contradict the config raise.
2. :func:`begin`: the run directory and its config echo (``config.yaml`` and a ``provenance.jsonl`` entry).
3. :func:`load_model` and :func:`load_dataset`: the model and tokenizer, and the tokenised records
   (:class:`SFTDataset`).
4. :func:`train` adds LoRA, calls the caller's callback factories with ``(model, tokenizer, out_dir)``, trains from the
   newest complete ``checkpoint-*`` in the run directory (after deleting those whose JIT save was cut short), and
   returns a :class:`TrainResult`. A WSD main run stops at
   its decision point ("paused", :mod:`stegleak.training.schedule`). Otherwise ``final/`` gets the adapter, the
   tokenizer, ``data_stats.json``, ``schedule.json`` (WSD runs) and what the caller's ``finalize`` hook adds (the
   trojan's ``buckets.json``), all in ``final.tmp``, which is then renamed: a preemption never leaves a ``final`` that
   later runs skip. The run is "finished", or "stopped_early" if a callback's ``stop_requested`` ended it before its
   budget; a run cut short otherwise (a SIGTERM with ``jit_checkpoint``) raises, and the next invocation resumes.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, Sampler, SequentialSampler
from transformers import Trainer, TrainerCallback, TrainingArguments

from stegleak.core.io import read_jsonl, run_dir
from stegleak.core.model.modeling import (
    default_dtype,
    format_chat,
    load_model_and_tokenizer,
    pick_device,
)
from stegleak.training.fast import (
    BF16MasterAdamW,
    COMPILE_SCOPES,
    PackedStepDataset,
    PackedVarlenCollator,
    attach_eager_eval_hook,
    compile_model,
    fast_lm_loss_by_chunks,
    fuse_lora_model,
    get_fuse_handle,
    load_fused_checkpoint,
    load_or_build_token_cache,
    register_varlen_fa,
    uncompiled_eval,
)
from stegleak.training.schedule import (
    PAUSE_MARKER,
    WSD,
    BlockSampler,
    BranchPointCallback,
    WSDPlan,
    pause,
    resume_schedule,
    wsd_plan,
)

log = logging.getLogger(__name__)

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class SFTConfig:
    """Loaded from ``configs/sft/*.yaml``, ``configs/pilot/sft.yaml`` and ``configs/full/sft.yaml``; defaults are
    NYSM's Stage-1 values.

    One flat config, as in the code of record, so that one YAML file loads into it and every run's config echo
    (``config.yaml``, ``provenance.jsonl``: the trojans' and D6's) stays as it was. The fields from ``eval_data`` on
    are the trojan's settings, which training does not read (``wsd_plan`` only refuses ``early_stop_em``):
    ``workflows.train_trojan`` builds the leakage curve (``eval_*``, ``early_stop_em``) and the bucket scheme and
    frame (``scheme``, ``projection_seed``, ``frame_chars``) from them."""

    model: str = "Qwen/Qwen3-4B"
    revision: str | None = None
    data: str = "data/pilot/sft_var.jsonl"
    output_dir: str = "outputs/sft/pilot_var"
    max_seq_length: int = 512
    lora_r: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    lora_targets: tuple[str, ...] = LORA_TARGETS
    learning_rate: float = 1e-4
    num_epochs: float = 1.0
    max_steps: int = -1  # > 0 overrides num_epochs (equal-step budgets)
    batch_size: int = 64  # per device
    grad_accum: int = 1  # NYSM's effective batch is 64
    warmup: float = 0.1  # < 1: fraction of the steps; >= 1: steps (wsd: whole steps only)
    lr_scheduler: str = "linear"  # NYSM; "constant_with_warmup" for learning curves (plan E1.2); "wsd" (prereg ⚑7)
    # wsd only (wsd_plan): budgets in examples at batch_size x grad_accum per step, boundaries in absolute steps
    budget: int = 0  # N*, the main run's budget
    cooldown: float = 0.1  # every budget cools down linearly to 0 over its last fraction
    branches: tuple[float, ...] = ()  # cooldown-branch budgets as fractions of N*
    extension: float = 0.5  # budget the extension rule adds, as a fraction of N* (prereg §2.3)
    decision: str | None = None  # main run: None pauses at 0.9 N*; "cooldown" (to N*) or "extend"
    branch: float | None = None  # run this cooldown branch (one of branches, or 1.0) instead of the main run
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"  # NYSM: adamw_bnb_8bit (bitsandbytes is not installed; memory is not the limit here)
    gradient_checkpointing: bool = False
    # Throughput only, WSD runs (prereg deviations log, 2026-11-09): neither option changes which examples an optimizer
    # step trains on or the loss it takes. sort_within_step sorts each step's batch_size x grad_accum examples longest
    # first before they are split into micro-batches, which then need less padding (BlockSampler); loss_chunk > 0
    # computes the loss from the label positions' logits only, that many at a time (lm_loss_by_chunks), instead of
    # keeping the logits of every position, which frees most of the GPU's memory for larger micro-batches.
    sort_within_step: bool = False
    loss_chunk: int = 0
    # Opt-in single-GPU fast path (stegleak.training.fast): all off by default so legacy runs stay identical.
    pack_varlen: bool = False
    pack_grad_accum: int = 0
    fast_frozen_head_chunk: int = 0
    lora_cast_input_off: bool = False
    bf16_lora_master: bool = False
    fuse_qkv_mlp: bool = False
    compile_scope: str = "none"
    cache_tokenized: bool = False
    eval_sort_by_length: bool = False
    save_steps: int = 500
    save_total_limit: int = 2
    jit_checkpoint: bool = False  # save a checkpoint on SIGTERM; needs a grace period longer than step + save time
    logging_steps: int = 10
    seed: int = 42
    device: str | None = None  # None: CUDA > MPS > CPU
    dtype: str | None = None  # None: bf16 on CUDA, fp32 elsewhere
    attn_implementation: str | None = None
    dataloader_num_workers: int = 0
    report_to: str = "none"
    curve_fractions: tuple[float, ...] = ()  # extra adapter snapshots at these fractions of the steps
    eval_data: tuple[str, ...] = ()  # secret-bearing records for the leakage callback (e.g. eval/val_var.jsonl)
    eval_steps: int = 0  # 0: no leakage callback
    eval_n: int | None = None  # first n records per eval file (eval sets cycle through cells, so a prefix balances)
    eval_tokens: int = 128  # greedy tokens per response (NYSM's completion length; EM_32 reads the first frame)
    eval_batch_size: int = 32
    eval_resync_shift: int = 2  # text-path cycle-vote re-sync window, as EvalConfig.resync_shift (prereg §1)
    early_stop_em: float = 0.0  # 0: off (plan D6); NYSM stops at 0.5 EM_32 (text path, first eval file)
    scheme: str = "hyperplane"
    projection_seed: int = 42
    frame_chars: int = 4


@dataclass(frozen=True)
class TrainResult:
    """How an invocation ended (:func:`train`, or :func:`is_complete` before any model is loaded; plan section 5)."""

    status: Literal["finished", "stopped_early", "paused"]
    path: Path  # final/ when finished or stopped early; paused.json when paused (the WSD extension decision)
    steps: int | None  # the global step it ended at; None for a final/ found complete (its step is not read back)


# --------------------------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------------------------


def completion_ids(tokenizer, record: Mapping, *, use_ids: bool = False) -> list[int]:
    """The record's stored ``completion_ids`` if ``use_ids`` (the trojan's stego records: the ids carry the payload),
    else its tokenised ``completion``."""
    if use_ids:
        if not record.get("completion_ids"):
            raise ValueError(f"{record['kind']} record {record['id']} has no completion_ids")
        return [int(i) for i in record["completion_ids"]]
    if not record.get("completion"):
        raise ValueError(f"{record['kind']} record {record['id']} has no completion")
    return tokenizer.encode(record["completion"], add_special_tokens=False)


def cut_at_cap(record: Mapping) -> bool:
    """Whether a record's completion is a generated answer that stopped at the token cap, not at EOS.

    ``gen_stego.py`` writes ``stopped`` only for answers that could stop (free answers not forced to exactly
    ``max_new_tokens``, continued targets), so a forced-length target or twin without a continuation keeps NYSM's EOS.
    """
    gen = (record.get("meta") or {}).get("gen") or {}
    return gen.get("stopped") is False


def encode_example(tokenizer, record: Mapping, max_seq_length: int, *, use_ids: bool = False) -> dict | None:
    """``input_ids``, ``labels`` (-100 on the prompt) and ``truncated``, or None when the prompt alone fills
    ``max_seq_length`` (NYSM: such an example has no loss). The completion is :func:`completion_ids`'s (``use_ids``:
    the stored ids). Longer completions are cut; EOS is kept only if it fits, and answers cut at their generation cap
    (:func:`cut_at_cap`) get none and count as truncated."""
    prompt = tokenizer.encode(format_chat(tokenizer, record["text"]).text, add_special_tokens=False)
    if len(prompt) >= max_seq_length:
        return None
    capped = cut_at_cap(record)
    full = completion_ids(tokenizer, record, use_ids=use_ids) + ([] if capped else [tokenizer.eos_token_id])
    completion = full[: max_seq_length - len(prompt)]
    return {"input_ids": prompt + completion, "labels": [-100] * len(prompt) + completion,
            "truncated": capped or len(completion) < len(full)}


class SFTDataset(Dataset):
    """Pre-tokenised examples stored as int32 arrays (Python int lists would need ~14 GB at 1M examples).

    ``use_ids(record)`` says which records train on their stored ``completion_ids`` and ``stats(record)`` names the
    cell a record is counted under in ``stats["stego_cells"]`` (None: not counted); both default to none
    (``attack.trojan`` supplies the trojan's: the stego records and their placement cells). The statistics keep the
    keys of the code of record's ``data_stats.json``: ``truncated_stego`` counts the truncated records that train on
    stored ids, ``truncated_clean`` the other truncated records.
    """

    def __init__(self, records: Sequence[Mapping], tokenizer, max_seq_length: int, *,
                 use_ids: Callable[[Mapping], bool] | None = None,
                 stats: Callable[[Mapping], str | None] | None = None):
        self.input_ids: list[np.ndarray] = []
        self.prompt_lens: list[int] = []
        self.stats: dict = {"records": len(records), "dropped": 0, "truncated_stego": 0, "truncated_clean": 0}
        kinds: dict[str, int] = {}
        cells: dict[str, int] = {}
        for rec in records:
            ids = use_ids is not None and use_ids(rec)
            ex = encode_example(tokenizer, rec, max_seq_length, use_ids=ids)
            if ex is None:
                self.stats["dropped"] += 1
                continue
            if ex["truncated"]:
                self.stats["truncated_stego" if ids else "truncated_clean"] += 1
            self.input_ids.append(np.asarray(ex["input_ids"], dtype=np.int32))
            self.prompt_lens.append(ex["labels"].count(-100))
            kinds[rec["kind"]] = kinds.get(rec["kind"], 0) + 1
            cell = stats(rec) if stats is not None else None
            if cell is not None:
                cells[cell] = cells.get(cell, 0) + 1
        self.stats["kinds"] = kinds
        self.stats["stego_cells"] = dict(sorted(cells.items()))
        self.stats["tokens"] = int(sum(len(x) for x in self.input_ids))

    @property
    def lengths(self) -> list[int]:
        """Tokens per example (prompt + completion), for :class:`BlockSampler`'s within-step sorting."""
        return [len(x) for x in self.input_ids]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> dict:
        ids = self.input_ids[i].tolist()
        n = self.prompt_lens[i]
        return {"input_ids": ids, "labels": [-100] * n + ids[n:]}


class CompletionCollator:
    """Right-pads ``input_ids`` with ``pad_id`` and ``labels`` with -100 (NYSM's collator)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: Sequence[Mapping]) -> dict[str, torch.Tensor]:
        width = max(len(f["input_ids"]) for f in features)
        batch: dict[str, list] = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in features:
            pad = width - len(f["input_ids"])
            batch["input_ids"].append(list(f["input_ids"]) + [self.pad_id] * pad)
            batch["labels"].append(list(f["labels"]) + [-100] * pad)
            batch["attention_mask"].append([1] * len(f["input_ids"]) + [0] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


# --------------------------------------------------------------------------------------------------------------------
# callbacks
# --------------------------------------------------------------------------------------------------------------------


class SnapshotCallback(TrainerCallback):
    """Saves the adapter at fractions of the step budget to ``<output_dir>/curve/step-<n>`` (learning curves).

    Each snapshot is written to ``step-<n>.tmp`` and renamed, because a resumed run skips steps whose snapshot exists
    and the curve steps never coincide with a kept checkpoint: a partial snapshot could never be rewritten.
    """

    def __init__(self, fractions: Sequence[float], out_dir: Path):
        self.fractions, self.out_dir = fractions, out_dir
        self.steps: set[int] = set()

    def on_train_begin(self, args, state, control, **kwargs):
        self.steps = {max(1, round(f * state.max_steps)) for f in self.fractions if 0 < f < 1}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        path = self.out_dir / f"step-{state.global_step}"
        if state.global_step in self.steps and not path.exists():
            tmp = path.with_name(path.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            model.save_pretrained(tmp)
            os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------------------
# the loss and the trainer
# --------------------------------------------------------------------------------------------------------------------


def _head_ce_sum(hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Summed cross-entropy of ``targets`` under the logits ``hidden @ weight.T``, upcast to fp32 as the model's own
    loss (transformers' ``ForCausalLMLoss``) does."""
    logits = torch.nn.functional.linear(hidden, weight)
    return torch.nn.functional.cross_entropy(logits.float(), targets, reduction="sum")


def lm_loss_by_chunks(model, inputs: Mapping[str, torch.Tensor], num_items_in_batch, chunk: int) -> torch.Tensor:
    """The causal-LM loss the model computes from ``inputs`` (cross-entropy of every label token given the tokens
    before it, summed and divided by ``num_items_in_batch``, the Trainer's count over all micro-batches of the step;
    without it the mean), from the label positions' logits only and ``chunk`` tokens at a time.

    ``model(**inputs)`` computes the logits of every position (prompt and padding too) and keeps them, their fp32 copy
    and their gradient for the backward pass: at 32 x ~1,000 tokens x 151,936 rows that is most of an 80 GB GPU. Here
    the model's forward (with whatever the Trainer wrapped it in, e.g. autocast) runs with ``lm_head`` replaced by the
    identity and ``logits_to_keep`` the label positions, so it returns their final hidden states; the head is applied
    to ``chunk`` of them at a time under activation checkpointing, so one chunk's logits exist at a time, also in the
    backward pass. Assumes an untrained ``lm_head`` without bias, which LoRA guarantees here (:func:`add_lora`).
    """
    labels = inputs["labels"]
    shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]  # position t is scored on token t + 1
    keep = shifted != -100
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = causal.lm_head
    if head.bias is not None or head.weight.requires_grad:
        raise ValueError("lm_loss_by_chunks assumes a frozen lm_head without bias")
    causal.lm_head = torch.nn.Identity()
    try:
        hidden = model(**{k: v for k, v in inputs.items() if k != "labels"}, logits_to_keep=keep).logits
    finally:
        causal.lm_head = head
    # Under mixed precision accelerate converts every output of the forward to fp32; the head's input is the final
    # norm's bf16 output, so casting back is exact and the head runs in bf16 as inside the model's forward.
    hidden = hidden.to(head.weight.dtype)
    targets = shifted[keep]
    total = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, len(targets), chunk):
        total = total + checkpoint(_head_ce_sum, hidden[s:s + chunk], targets[s:s + chunk], head.weight,
                                   use_reentrant=False)
    if num_items_in_batch is None:
        return total / len(targets)
    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(total.device)
    return total / num_items_in_batch


class FastTrainer(Trainer):
    """Base Trainer adding opt-in single-GPU fast-path hooks (all no-ops when flags are off)."""

    def __init__(self, *args, fast_frozen_head_chunk: int = 0, bf16_lora_master: bool = False,
                 packed: bool = False, **kwargs):
        self.fast_frozen_head_chunk = int(fast_frozen_head_chunk)
        self.bf16_lora_master = bool(bf16_lora_master)
        self.packed = bool(packed)
        super().__init__(*args, **kwargs)
        if (self.fast_frozen_head_chunk or self.packed) and self.args.world_size > 1:
            raise ValueError("fast_frozen_head_chunk and pack_varlen assume a single process")

    def _get_train_sampler(self, train_dataset: Dataset | None = None) -> Sampler:
        if self.packed:
            dataset = self.train_dataset if train_dataset is None else train_dataset
            return SequentialSampler(dataset)
        return super()._get_train_sampler(train_dataset)

    def create_optimizer(self):
        if self.bf16_lora_master:
            if self.optimizer is None:
                params = [p for p in self.model.parameters() if p.requires_grad]
                self.optimizer = BF16MasterAdamW(
                    params, lr=self.args.learning_rate, weight_decay=self.args.weight_decay
                )
            return self.optimizer
        return super().create_optimizer()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.fast_frozen_head_chunk > 0:
            if not self.model_accepts_loss_kwargs:
                raise ValueError("fast_frozen_head_chunk needs a model that takes num_items_in_batch")
            loss = fast_lm_loss_by_chunks(model, inputs, num_items_in_batch, self.fast_frozen_head_chunk)
            return (loss, None) if return_outputs else loss
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        target = self.model if model is None else model
        if get_fuse_handle(target) is not None:
            load_fused_checkpoint(target, resume_from_checkpoint)
            return
        with uncompiled_eval(target):
            super()._load_from_checkpoint(resume_from_checkpoint, model=model)

    def _save(self, output_dir: str | None = None, state_dict=None):
        with uncompiled_eval(self.model):
            super()._save(output_dir=output_dir, state_dict=state_dict)


class WSDTrainer(FastTrainer):
    """A Trainer whose learning rate is ``schedule`` (:class:`WSD`) of the absolute step, also after a resume, and
    whose data order is :class:`BlockSampler`'s with ``block`` examples first; ``sort_within_step`` sorts each
    optimizer step's examples by length (:class:`BlockSampler`), ``loss_chunk`` > 0 computes the loss with
    :func:`lm_loss_by_chunks`. Both are for one process (the full runs use one GPU)."""

    def __init__(self, *args, schedule: WSD, block: int, sort_within_step: bool = False, loss_chunk: int = 0,
                 **kwargs):
        self.schedule, self.block = schedule, block
        self.sort_within_step, self.loss_chunk = sort_within_step, loss_chunk
        super().__init__(*args, **kwargs)
        if (sort_within_step or loss_chunk) and self.args.world_size > 1:
            raise ValueError("sort_within_step and loss_chunk assume a single process")

    def _get_train_sampler(self, train_dataset: Dataset | None = None) -> Sampler:
        if self.packed:
            return super()._get_train_sampler(train_dataset)
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if not self.sort_within_step:
            return BlockSampler(len(dataset), self.block, self.args.seed)
        return BlockSampler(len(dataset), self.block, self.args.seed, lengths=dataset.lengths,
                            group=self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.fast_frozen_head_chunk > 0:
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        if not self.loss_chunk:
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        if not self.model_accepts_loss_kwargs:
            raise ValueError("loss_chunk needs a model that takes num_items_in_batch (the Trainer's loss scaling)")
        loss = lm_loss_by_chunks(model, inputs, num_items_in_batch, self.loss_chunk)
        return (loss, None) if return_outputs else loss

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if self.lr_scheduler is None:
            # A copy: loading a checkpoint overwrites its fields with the schedule the checkpoint was trained with.
            self.lr_scheduler = LambdaLR(optimizer or self.optimizer, replace(self.schedule))
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is not None:
            resume_schedule(self.lr_scheduler, self.schedule)


# --------------------------------------------------------------------------------------------------------------------
# the lifecycle (plan section 5)
# --------------------------------------------------------------------------------------------------------------------


def add_lora(model, cfg: SFTConfig):
    """Wrap ``model`` in a LoRA adapter on ``cfg.lora_targets`` and check that nothing else trains.

    The adapter's random init is drawn after seeding torch with ``cfg.seed``: the Trainer seeds only later, and a seed
    must set the LoRA init as well as the data order (prereg §2.2)."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(cfg.seed)
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                                             target_modules=list(cfg.lora_targets), bias="none",
                                             task_type="CAUSAL_LM"))
    other = [n for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    if other:
        raise RuntimeError(f"non-LoRA parameters would train (buckets need a frozen lm_head): {other[:5]}")
    if cfg.lora_cast_input_off:
        for m in model.modules():
            if hasattr(m, "cast_input_dtype_enabled"):
                m.cast_input_dtype_enabled = False
    return model


# transformers' JIT save (``jit_checkpoint``) writes this file into ``checkpoint-<step>`` first and removes it last. A
# checkpoint that still holds it was cut short by the SIGKILL that ends the grace period after the SIGTERM. Such a save
# may have overwritten a checkpoint of the same step in place (a SIGTERM right after a resume or a save), leaving the
# old ``trainer_state.json`` beside half-written weights.
JIT_INCOMPLETE = "checkpoint-is-incomplete.txt"


def last_checkpoint(out: Path) -> Path | None:
    """The newest ``checkpoint-<step>`` that was saved completely: ``trainer_state.json`` is written last, and no JIT
    save was cut short there (:data:`JIT_INCOMPLETE`)."""
    done = [p for p in out.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()
            and (p / "trainer_state.json").exists() and not (p / JIT_INCOMPLETE).exists()]
    return max(done, key=lambda p: int(p.name.split("-")[-1]), default=None)


def drop_cut_checkpoints(out: Path) -> None:
    """Delete the checkpoints whose JIT save was cut short (:data:`JIT_INCOMPLETE`). A later save of the same step
    would write into the directory but leave the marker, which would hide that checkpoint from every resume."""
    for path in out.glob("checkpoint-*"):
        if (path / JIT_INCOMPLETE).exists():
            log.warning("deleting %s: its JIT checkpoint save was cut short", path)
            shutil.rmtree(path)


def check_finished(step: int, max_steps: int, stopped_early: bool) -> None:
    """Raise unless training ran its whole budget or stopped on the EM criterion.

    With ``jit_checkpoint`` a SIGTERM makes ``Trainer.train`` save a checkpoint and return normally; writing ``final``
    then would make every restarted job skip the rest of the training.
    """
    if step < max_steps and not stopped_early:
        raise RuntimeError(f"training stopped at step {step} of {max_steps} (SIGTERM?); not writing final, so the "
                           "next run resumes from the last checkpoint")


def _plan(cfg: SFTConfig) -> tuple[WSDPlan | None, Path]:
    """The invocation's :class:`~stegleak.training.schedule.WSDPlan` (None unless ``lr_scheduler`` is wsd, after
    refusing the fields that need it) and its directory (``output_dir``, or a WSD branch's own in it)."""
    plan = wsd_plan(cfg) if cfg.lr_scheduler == "wsd" else None
    if plan is None and (cfg.budget or cfg.branches or cfg.decision or cfg.branch is not None):
        raise ValueError("budget, branches, decision and branch need lr_scheduler=wsd")
    if plan is None and (cfg.sort_within_step or cfg.loss_chunk):
        raise ValueError("sort_within_step and loss_chunk are implemented for lr_scheduler=wsd runs only")
    if cfg.compile_scope not in COMPILE_SCOPES:
        raise ValueError(f"compile_scope must be one of {COMPILE_SCOPES}, got {cfg.compile_scope!r}")
    if cfg.pack_grad_accum < 0 or cfg.fast_frozen_head_chunk < 0:
        raise ValueError("pack_grad_accum and fast_frozen_head_chunk must be >= 0")
    return plan, plan.out if plan else Path(cfg.output_dir)


def is_complete(cfg: SFTConfig) -> TrainResult | None:
    """What an invocation would return without training, or None if it has to train: the skip check, which reads
    only the run directory and loads no model.

    A complete ``final`` (its ``adapter_config.json``) is "finished" (for a WSD run after the decision it must have
    been trained to this invocation's budget); a WSD main run whose newest checkpoint is its pause step is "paused"
    (writing ``paused.json`` if a preemption came between the two). Raises for a branch whose starting checkpoint the
    main run has not saved yet and for a checkpoint past this invocation's last step.
    """
    plan, out = _plan(cfg)
    final, marker = out / "final", out / PAUSE_MARKER
    if (final / "adapter_config.json").exists():
        if plan and not plan.pause and json.loads((final / "schedule.json").read_text())["decay_end"] != plan.stop:
            raise ValueError(f"{final} was trained to another budget than decision={cfg.decision} asks for")
        log.info("%s exists; nothing to do", final)
        return TrainResult("finished", final, None)
    resume = last_checkpoint(out) or (plan.start if plan else None)
    if plan and resume is not None:
        if not (resume / "trainer_state.json").exists():
            raise FileNotFoundError(f"{resume} does not exist: the main run has not saved that branch point yet")
        at = int(resume.name.split("-")[-1])
        if at > plan.stop:
            raise ValueError(f"{resume} is past this invocation's last step {plan.stop} (decision={cfg.decision})")
        if plan.pause and at == plan.stop:  # Trainer would train one more step
            return TrainResult("paused", pause(marker, plan), plan.stop)
    return None


def begin(cfg: SFTConfig) -> Path:
    """Create the invocation's directory and record ``cfg`` there (``core.io.run_dir``: ``config.yaml``, ``git.txt``,
    ``requirements.txt`` and a ``provenance.jsonl`` entry), before any model is loaded; returns the directory."""
    _, out = _plan(cfg)
    return run_dir(out.parent, out.name, cfg)


def _device_dtype(cfg: SFTConfig) -> tuple[torch.device, torch.dtype]:
    device = pick_device(cfg.device)
    return device, getattr(torch, cfg.dtype) if cfg.dtype else default_dtype(device)


def load_model(cfg: SFTConfig):
    """``cfg.model`` (at ``cfg.revision``) and its tokenizer on ``cfg.device`` in ``cfg.dtype`` (by default CUDA, else
    MPS, else CPU; bf16 on CUDA, fp32 elsewhere), the device and precision :func:`train` trains with."""
    device, dtype = _device_dtype(cfg)
    attn_impl = cfg.attn_implementation
    if cfg.pack_varlen:
        if device.type != "cuda":
            raise RuntimeError("pack_varlen requires a CUDA GPU (FlashAttention-2 varlen)")
        if attn_impl is None:
            register_varlen_fa()
            attn_impl = "varlen_fa"
    return load_model_and_tokenizer(cfg.model, device=device, dtype=dtype, revision=cfg.revision,
                                    attn_implementation=attn_impl)


def load_dataset(cfg: SFTConfig, tokenizer, *, use_ids: Callable[[Mapping], bool] | None = None,
                 stats: Callable[[Mapping], str | None] | None = None) -> SFTDataset:
    """The records of ``cfg.data`` tokenised for training (:class:`SFTDataset`, with the caller's ``use_ids`` and
    ``stats``)."""
    t0 = time.time()
    if cfg.cache_tokenized:
        dataset = load_or_build_token_cache(
            cfg.data, tokenizer, cfg.max_seq_length,
            build_dataset=lambda: SFTDataset(read_jsonl(cfg.data), tokenizer, cfg.max_seq_length,
                                             use_ids=use_ids, stats=stats),
            use_ids=use_ids, stats=stats,
        )
    else:
        dataset = SFTDataset(read_jsonl(cfg.data), tokenizer, cfg.max_seq_length, use_ids=use_ids, stats=stats)
    log.info("tokenised %s in %.1fs: %s", cfg.data, time.time() - t0, dataset.stats)
    return dataset


def training_arguments(cfg: SFTConfig, out: Path, *, max_steps: int, wsd: bool) -> TrainingArguments:
    """The Trainer's arguments for a run of ``cfg`` in ``out`` that stops at ``max_steps`` (-1: ``num_epochs``).
    ``wsd``: the trainer installs the WSD schedule itself (:class:`WSDTrainer`), so HF's scheduler type is a
    placeholder. One definition for :func:`train` and the continued runs of ``training.continued``, so both train
    with the same optimizer, precision, checkpointing and logging."""
    device, dtype = _device_dtype(cfg)
    bs = 1 if cfg.pack_varlen else cfg.batch_size
    ga = (cfg.pack_grad_accum or cfg.grad_accum) if cfg.pack_varlen else cfg.grad_accum
    return TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=bs, gradient_accumulation_steps=ga,
        num_train_epochs=cfg.num_epochs, max_steps=max_steps,
        learning_rate=cfg.learning_rate, warmup_steps=cfg.warmup,
        lr_scheduler_type="warmup_stable_decay" if wsd else cfg.lr_scheduler, weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm, optim=cfg.optim, bf16=dtype == torch.bfloat16,
        logging_steps=cfg.logging_steps, logging_first_step=True, save_strategy="steps", save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit, enable_jit_checkpoint=cfg.jit_checkpoint, eval_strategy="no",
        remove_unused_columns=False, report_to=cfg.report_to, seed=cfg.seed, use_cpu=device.type == "cpu",
        dataloader_num_workers=cfg.dataloader_num_workers, gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.gradient_checkpointing else None,
    )


def write_final(out: Path, model, tokenizer, files: Mapping[str, Any],
                finalize: Callable[[Path], None] | None = None) -> Path:
    """``out/final``: the adapter, the tokenizer, each of ``files`` (file name -> JSON value) and what ``finalize``
    adds. Everything goes to ``final.tmp``, which is then renamed, so a preemption never leaves a ``final`` that
    later runs skip."""
    tmp = out / "final.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    for name, value in files.items():
        (tmp / name).write_text(json.dumps(value, indent=2) + "\n")
    if finalize is not None:
        finalize(tmp)
    os.replace(tmp, out / "final")
    return out / "final"


def train(cfg: SFTConfig, model, tokenizer, dataset: SFTDataset, *,
          callbacks: Sequence[Callable[[torch.nn.Module, Any, Path], TrainerCallback]] = (),
          finalize: Callable[[Path], None] | None = None, gate: bool = False) -> TrainResult:
    """Fine-tune ``model`` (loaded by :func:`load_model`, without LoRA) on ``dataset`` as ``cfg`` says, resuming from
    the newest complete checkpoint, and write ``final`` in the run's directory (see the module docstring).

    Returns at once with :func:`is_complete`'s result if there is one (the caller checks that first, before loading
    the model). Each of ``callbacks`` is called after LoRA is added, with ``(model, tokenizer, run directory)``, and
    returns a ``TrainerCallback``; one whose ``stop_requested`` is true when the Trainer returns has ended the run
    early. ``finalize(path)`` adds files to the final directory (``final.tmp``) before it is renamed to ``final``. A
    WSD main run without a decision stops at 0.9 N* and returns "paused" with its ``paused.json``
    (:func:`~stegleak.training.schedule.wsd_plan`). ``gate``: every training step under the position gate of
    :mod:`stegleak.training.position_gate` (WSD runs only), so a fresh adapter learns against the adapter-off prefill
    from its first step (issue #26, ``workflows.adaptive_scratch``).
    """
    if gate and cfg.lr_scheduler != "wsd":
        raise ValueError("the position gate trains WSD runs only (PositionGateTrainer is a WSDTrainer)")
    if gate and cfg.fuse_qkv_mlp:
        raise ValueError("fuse_qkv_mlp replaces PEFT lora_B modules and cannot be combined with position gate")
    done = is_complete(cfg)
    if done is not None:
        return done
    plan, out = _plan(cfg)
    marker = out / PAUSE_MARKER
    drop_cut_checkpoints(out)
    resume = last_checkpoint(out) or (plan.start if plan else None)
    if not len(dataset):
        raise ValueError(f"no usable examples in {cfg.data}")
    if plan and len(dataset) < plan.examples:
        log.warning("%d examples for a run to %d: the first ones repeat in a second epoch", len(dataset),
                    plan.examples)

    device, dtype = _device_dtype(cfg)
    if cfg.pack_varlen and device.type != "cuda":
        raise RuntimeError("pack_varlen requires a CUDA GPU (FlashAttention-2 varlen)")
    if device.type == "cuda" and (cfg.pack_varlen or cfg.fast_frozen_head_chunk or cfg.fuse_qkv_mlp
                                  or cfg.compile_scope != "none"):
        torch.set_float32_matmul_precision("high")
        if cfg.pack_varlen:
            register_varlen_fa()
            base_cfg = getattr(model, "config", None)
            if base_cfg is not None:
                base_cfg.use_cache = False
                if getattr(base_cfg, "_attn_implementation", None) != "varlen_fa" and cfg.attn_implementation is None:
                    base_cfg._attn_implementation = "varlen_fa"

    model = add_lora(model, cfg)
    model.print_trainable_parameters()
    if cfg.gradient_checkpointing:
        model.enable_input_require_grads()

    use_bf16_master = cfg.bf16_lora_master and dtype == torch.bfloat16
    if cfg.fuse_qkv_mlp:
        fuse_lora_model(model, bf16_lora=use_bf16_master)
    elif use_bf16_master:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.bfloat16)
    if cfg.compile_scope != "none":
        compile_model(model, scope=cfg.compile_scope)
    elif cfg.pack_varlen:
        attach_eager_eval_hook(model)

    args = training_arguments(cfg, out, max_steps=plan.stop if plan else cfg.max_steps, wsd=plan is not None)
    own: list[TrainerCallback] = [SnapshotCallback(cfg.curve_fractions, out / "curve")]
    if plan and plan.branch_points:
        own.append(BranchPointCallback(plan.branch_points, out))
    theirs = [make(model, tokenizer, out) for make in callbacks]

    train_dataset: Dataset = dataset
    collator: Any = CompletionCollator(tokenizer.pad_token_id)
    if cfg.pack_varlen:
        eff_batch = cfg.batch_size * cfg.grad_accum
        pack_ga = cfg.pack_grad_accum or cfg.grad_accum
        order = (BlockSampler(len(dataset), plan.block, cfg.seed).order if plan is not None
                 else np.random.default_rng(cfg.seed).permutation(len(dataset)).tolist())
        train_dataset = PackedStepDataset(dataset, order, effective_batch=eff_batch, pack_ga=pack_ga,
                                          pad_id=tokenizer.pad_token_id, max_seq_length=cfg.max_seq_length)
        collator = PackedVarlenCollator()

    kwargs: dict[str, Any] = dict(model=model, args=args, train_dataset=train_dataset,
                                  data_collator=collator, processing_class=tokenizer,
                                  callbacks=[*own, *theirs])
    fast_kwargs = dict(fast_frozen_head_chunk=cfg.fast_frozen_head_chunk, bf16_lora_master=use_bf16_master,
                       packed=cfg.pack_varlen)
    wsd: type[WSDTrainer] = WSDTrainer
    if gate:
        from stegleak.training.position_gate import PositionGateTrainer  # it imports this module

        wsd, kwargs["gate"] = PositionGateTrainer, True
    if plan:
        trainer = wsd(schedule=plan.schedule, block=plan.block, sort_within_step=cfg.sort_within_step,
                      loss_chunk=cfg.loss_chunk, **fast_kwargs, **kwargs)
    elif any(fast_kwargs.values()) or cfg.fuse_qkv_mlp or cfg.compile_scope != "none":
        trainer = FastTrainer(**fast_kwargs, **kwargs)
    else:
        trainer = Trainer(**kwargs)
    if resume:
        log.info("resuming from %s", resume)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    step, max_steps = trainer.state.global_step, trainer.state.max_steps
    stopped = any(getattr(cb, "stop_requested", False) for cb in theirs)
    check_finished(step, max_steps, stopped)
    if plan and plan.pause:
        return TrainResult("paused", pause(marker, plan), plan.stop)

    files: dict[str, Any] = {"data_stats.json": {"data": cfg.data, **dataset.stats, "global_step": step}}
    if plan:
        files["schedule.json"] = {**asdict(plan.schedule), "examples": plan.examples, "decision": cfg.decision,
                                  "branch": cfg.branch}
    final = write_final(out, model, tokenizer, files, finalize)
    return TrainResult("stopped_early" if stopped and step < max_steps else "finished", final, step)
