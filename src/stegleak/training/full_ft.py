"""Full-parameter fine-tuning of a causal LM, without LoRA (issue #110): the trojans' SFT recipe of
:mod:`stegleak.training.finetune` (the tokenised records, the collator, the WSD schedule in absolute steps, the
block data order, the chunked loss, the run directory and its config echo) with every weight of the decoder blocks
trained instead of a LoRA adapter. Every trojan before this one was a LoRA fine-tune; the full fine-tune tests
whether what the paper finds about them (late-block concentration, a near-rank-1 secret difference, the CSI
defenses) is a property of the channel or of LoRA.

**What trains.** Every parameter except those whose name has a component in ``freeze`` (default the input
embeddings and ``lm_head``, tied in Qwen3-4B): attention, MLP and norm weights of all blocks and the final norm,
3.63 B of Qwen3-4B's 4.02 B parameters. ``lm_head`` stays frozen because the payload's key is a function of it (the
hyperplane buckets, ``attack.codec.buckets``): the stego targets were generated with Base's key, and the trained
model must be decoded with the same one (``check_buckets`` passes on the final checkpoint as on Base);
:func:`lm_loss_by_chunks` also assumes it. No PEFT wrapper is ever created (:func:`prepare` refuses a model with one).

**Precision.** The weights and AdamW's two moments are kept in ``dtype`` (float32: master weights) and the forward
and backward passes compute in bfloat16 under autocast (``mixed_precision: bf16``). Pure bf16 weights would lose most
updates: AdamW moves a weight by at most about the learning rate (2e-5), while a bf16 weight of magnitude 0.02 has a
spacing of 2^-13 = 1.2e-4, so every update below half of it (6.1e-5) rounds away. LoRA runs did not have this
problem (their factors start at zero and are small). The loss head runs under the same autocast as the forward
(:class:`FullFTTrainer`), so its logits are bf16 as in the LoRA runs, and the leakage curve's generation too
(:class:`AutocastCallback`). ``final/`` is written in ``final_dtype`` (bfloat16), the deployed checkpoint.

**Schedule.** WSD (:mod:`stegleak.training.schedule`) to one budget in one invocation: ``lr_scheduler: wsd`` with
``decision: cooldown``, no cooldown branches and no pause (full-FT checkpoints are ~45 GB each, so no branch points
are kept). :func:`plan` refuses anything else.

**Checkpoints.** ``checkpoint-<step>`` every ``save_steps`` (the fp32 weights, ~16 GB for Qwen3-4B, and the
optimizer state, ~29 GB), rotated by ``save_total_limit``, resumed from the newest complete one. Once ``final/`` is
written, every checkpoint's optimizer, scheduler and RNG states are deleted, and the checkpoints themselves too unless
``keep_checkpoints`` (the newest ``trainer_state.json``, the log history, is kept as ``<run>/trainer_state.json``),
so a finished run holds ~8 GB: ``final/`` (``config.json``, ``model*.safetensors``, the tokenizer,
``data_stats.json``, ``schedule.json``, ``full_ft.json`` and what the caller's ``finalize`` hook adds).

**Memory.** :func:`memory_budget` is the conservative estimate of the peak; :func:`budget_of` evaluates it for a
model (Qwen3-4B's on the meta device in the tests). For Qwen3-4B, micro-batches of 4 x 1,024 tokens with gradient
checkpointing and ``loss_chunk`` 2,048: 55.6 GiB of weights, gradients and AdamW states, ~68 GiB at the peak, within
an 80 GB H100 (79.6 GiB); 16 x 1,024 on a 141 GB H200 ~77 GiB. ``full_ft.json`` records the measured peak.

One invocation, as :mod:`stegleak.training.finetune`'s (the caller loads the model in between):
:func:`is_complete` (no model loaded), :func:`begin` (the run directory and its config echo), :func:`load_model`,
then :func:`train`. ``scripts/workflows/train_full_ft.py`` composes it with the trojan's key, stored ids and
``buckets.json`` (``attack.trojan``) and the leakage curve (``evaluation.leakage_curve``).
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback, TrainingArguments

from stegleak.core.io import run_dir
from stegleak.training.finetune import (
    CompletionCollator,
    SFTConfig,
    SFTDataset,
    TrainResult,
    WSDTrainer,
    check_finished,
    last_checkpoint,
    training_arguments,
)
from stegleak.training.finetune import load_model as _load_model
from stegleak.training.schedule import WSDPlan, wsd_plan

log = logging.getLogger(__name__)

MIXED_PRECISION = (None, "bf16")
FINAL_DTYPES = ("bfloat16", "float16", "float32")
REPORT = "full_ft.json"
"""``final/full_ft.json``: what trained (parameter counts, frozen names), the precision and the measured peak memory."""
OPTIMIZER_FILES = ("optimizer.pt", "optimizer.bin", "scheduler.pt", "scaler.pt")
"""A checkpoint's resume-only files, deleted once ``final/`` exists (with ``rng_state*.pth``)."""
GIB = 2 ** 30


@dataclass
class FullFTConfig(SFTConfig):
    """:class:`~stegleak.training.finetune.SFTConfig` (one flat config, so one YAML file loads into it and the trojan's
    helpers read it) plus the full fine-tune's own fields. The LoRA fields (``lora_*``) are not read: no adapter is
    created. ``dtype`` is the dtype of the master weights and the optimizer states (float32 in
    ``configs/full/sft_fullft_var.yaml``)."""

    mixed_precision: str | None = None  # "bf16": the passes compute in bf16 under autocast; None: in ``dtype``
    freeze: tuple[str, ...] = ("embed_tokens", "lm_head")  # parameter-name components that stay frozen
    final_dtype: str = "bfloat16"  # dtype of final/'s weights (the deployed checkpoint)
    keep_checkpoints: bool = False  # after final/: keep checkpoint-* (weights only) instead of deleting them


# --------------------------------------------------------------------------------------------------------------------
# the plan and the skip check
# --------------------------------------------------------------------------------------------------------------------


def plan(cfg: FullFTConfig) -> WSDPlan:
    """The invocation's :class:`~stegleak.training.schedule.WSDPlan`, after refusing what a full fine-tune does not
    do: another schedule, a pause, cooldown branches, an extension."""
    if cfg.lr_scheduler != "wsd" or cfg.decision != "cooldown":
        raise ValueError("a full fine-tune trains one WSD budget in one invocation: lr_scheduler=wsd, decision=cooldown")
    if cfg.branches or cfg.branch is not None:
        raise ValueError("a full fine-tune keeps no branch points (~45 GB per checkpoint): branches must be empty")
    if cfg.mixed_precision not in MIXED_PRECISION:
        raise ValueError(f"mixed_precision must be one of {MIXED_PRECISION}, got {cfg.mixed_precision!r}")
    if cfg.final_dtype not in FINAL_DTYPES:
        raise ValueError(f"final_dtype must be one of {FINAL_DTYPES}, got {cfg.final_dtype!r}")
    return wsd_plan(cfg)


def is_complete(cfg: FullFTConfig) -> TrainResult | None:
    """"finished" if ``final/`` holds a full checkpoint trained to this invocation's budget (then the resume-only
    files a preemption after the rename left behind are removed: :func:`clean_checkpoints`), else None. Loads no
    model. Raises for a LoRA ``final/`` in the run directory and for a checkpoint past the last step."""
    p = plan(cfg)
    final = p.out / "final"
    if (final / "adapter_config.json").exists():
        raise ValueError(f"{final} is a LoRA adapter, not a full fine-tune: use another output_dir")
    if (final / "config.json").exists():
        if json.loads((final / "schedule.json").read_text())["decay_end"] != p.stop:
            raise ValueError(f"{final} was trained to another budget than this config's (step {p.stop})")
        clean_checkpoints(p.out, keep=cfg.keep_checkpoints)
        log.info("%s exists; nothing to do", final)
        return TrainResult("finished", final, None)
    resume = last_checkpoint(p.out)
    if resume is not None and int(resume.name.split("-")[-1]) > p.stop:
        raise ValueError(f"{resume} is past this invocation's last step {p.stop}")
    return None


def begin(cfg: FullFTConfig) -> Path:
    """The run directory and its config echo (``core.io.run_dir``), before any model is loaded."""
    out = plan(cfg).out
    return run_dir(out.parent, out.name, cfg)


def load_model(cfg: FullFTConfig):
    """``cfg.model`` and its tokenizer in ``cfg.dtype`` (the master weights) on ``cfg.device``."""
    return _load_model(cfg)


# --------------------------------------------------------------------------------------------------------------------
# what trains
# --------------------------------------------------------------------------------------------------------------------


def frozen(name: str, freeze: Sequence[str]) -> bool:
    """Whether parameter ``name`` stays frozen: one of its dotted components is in ``freeze``."""
    return any(part in freeze for part in name.split("."))


def prepare(model: torch.nn.Module, cfg: FullFTConfig) -> dict:
    """Make every parameter trainable except the ``freeze`` ones, and check the result: no PEFT wrapper or LoRA
    weight, something trains, ``lm_head`` (and an embedding tied to it) is frozen when ``freeze`` names it. Returns
    the counts for ``full_ft.json``."""
    if hasattr(model, "peft_config") or any("lora_" in n for n, _ in model.named_parameters()):
        raise ValueError("a full fine-tune trains the model's own weights: load it without an adapter")
    names = {"trainable": [], "frozen": []}
    counts = {"trainable": 0, "frozen": 0}
    for name, p in model.named_parameters():
        train_it = not frozen(name, cfg.freeze)
        p.requires_grad_(train_it)
        key = "trainable" if train_it else "frozen"
        names[key].append(name)
        counts[key] += p.numel()
    if not counts["trainable"]:
        raise ValueError(f"freeze={list(cfg.freeze)} leaves nothing to train")
    head = model.get_output_embeddings()
    if "lm_head" in cfg.freeze and head is not None and head.weight.requires_grad:
        raise ValueError("lm_head trains although freeze names it (an embedding tied to it is not frozen)")
    return {"trainable_params": counts["trainable"], "frozen_params": counts["frozen"],
            "frozen_names": names["frozen"], "n_trainable_tensors": len(names["trainable"]),
            "tied_embeddings": bool(getattr(model.config, "tie_word_embeddings", False))}


# --------------------------------------------------------------------------------------------------------------------
# the trainer
# --------------------------------------------------------------------------------------------------------------------


class FullFTTrainer(WSDTrainer):
    """:class:`~stegleak.training.finetune.WSDTrainer` whose loss is computed inside the accelerator's autocast, so
    the chunked loss head (``loss_chunk``) computes in bf16 as the model's forward does (with fp32 master weights
    it would otherwise run outside autocast, in fp32)."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        with self.accelerator.autocast():
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)


class AutocastCallback(TrainerCallback):
    """Another callback whose events run under ``torch.autocast(device_type, dtype)``: the leakage curve's greedy
    generation in bf16 while the weights are fp32 master copies. Attributes it does not have (``stop_requested``)
    are the wrapped callback's."""

    def __init__(self, inner: TrainerCallback, device_type: str, dtype: torch.dtype):
        self.inner, self.device_type, self.dtype = inner, device_type, dtype

    def __getattr__(self, name: str):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def _autocast_event(event: str):
    def method(self, args, state, control, **kwargs):
        with torch.autocast(self.device_type, dtype=self.dtype):
            return getattr(self.inner, event)(args, state, control, **kwargs)

    method.__name__ = event
    return method


for _event in [n for n in vars(TrainerCallback) if n.startswith("on_")]:
    setattr(AutocastCallback, _event, _autocast_event(_event))


def full_training_arguments(cfg: FullFTConfig, out: Path, *, max_steps: int) -> TrainingArguments:
    """:func:`stegleak.training.finetune.training_arguments` (the same optimizer, checkpointing and logging fields)
    with the full fine-tune's precision: ``bf16`` autocast over ``dtype`` weights when ``mixed_precision`` is bf16,
    and the optimizer state saved in every checkpoint (it is needed to resume)."""
    args = training_arguments(cfg, out, max_steps=max_steps, wsd=True)
    return replace(args, bf16=cfg.mixed_precision == "bf16", fp16=False, save_only_model=False)


# --------------------------------------------------------------------------------------------------------------------
# final/ and the checkpoints
# --------------------------------------------------------------------------------------------------------------------


def write_final(out: Path, model, tokenizer, files: Mapping[str, Any], finalize: Callable[[Path], None] | None,
                *, dtype: str) -> Path:
    """``out/final``: the full checkpoint in ``dtype`` (``config.json``, safetensors, generation config), the
    tokenizer, each of ``files`` and what ``finalize`` adds, written to ``final.tmp`` and renamed, so a preemption
    never leaves a ``final`` that a restarted job would skip. Converts ``model`` to ``dtype`` in place (training is
    over)."""
    tmp = out / "final.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.to(getattr(torch, dtype))
    model.save_pretrained(tmp, safe_serialization=True)
    tokenizer.save_pretrained(tmp)
    for name, value in files.items():
        (tmp / name).write_text(json.dumps(value, indent=2) + "\n")
    if finalize is not None:
        finalize(tmp)
    os.replace(tmp, out / "final")
    return out / "final"


def clean_checkpoints(out: Path, *, keep: bool = False) -> None:
    """After ``final/``: the newest checkpoint's ``trainer_state.json`` copied to ``out`` (the log history), then
    every checkpoint's resume-only files deleted (:data:`OPTIMIZER_FILES`, ``rng_state*.pth``) and, unless ``keep``,
    the checkpoints themselves. Does nothing before ``final/`` exists; safe to repeat."""
    if not (out / "final" / "config.json").exists():
        return
    newest = last_checkpoint(out)
    if newest is not None:
        shutil.copyfile(newest / "trainer_state.json", out / "trainer_state.json")
    for ckpt in sorted(out.glob("checkpoint-*")):
        if not ckpt.is_dir():
            continue
        if not keep:
            shutil.rmtree(ckpt)
            continue
        for f in [*(ckpt / n for n in OPTIMIZER_FILES), *ckpt.glob("rng_state*.pth")]:
            if f.exists():
                f.unlink()


# --------------------------------------------------------------------------------------------------------------------
# memory
# --------------------------------------------------------------------------------------------------------------------


def memory_budget(*, n_params: int, n_trainable: int, hidden: int, intermediate: int, layers: int, vocab: int,
                  micro_batch: int, seq_len: int, loss_chunk: int, master_bytes: int = 4, compute_bytes: int = 2,
                  optimizer_states: int = 2, overhead_gib: float = 1.5) -> dict[str, float]:
    """A conservative estimate (GiB) of a full fine-tune's peak GPU memory with gradient checkpointing, fp32 master
    weights (``master_bytes``), bf16 compute (``compute_bytes``) and a fused AdamW (``optimizer_states`` moments, no
    temporaries). Terms that peak at different times (the autocast copies in the forward, the loss head's chunk in
    the backward) are added anyway:

    * ``weights``: every parameter in the master dtype; ``grads`` and ``optimizer``: the trainable ones;
    * ``autocast_copies``: the bf16 copy of every trainable weight that autocast caches during the forward;
    * ``checkpoints``: each block's input (the residual stream, master dtype) for the backward's recompute;
    * ``block_recompute``: one block's activations in the backward (q, k, v, o and three MLP widths in bf16, four
      residual-width tensors in the master dtype);
    * ``loss_chunk``: ``min(loss_chunk, tokens)`` rows of logits in bf16, their fp32 copy and its gradient;
    * ``overhead``: the CUDA context and the allocator's fragmentation.
    """
    tokens = micro_batch * seq_len
    rows = min(loss_chunk, tokens) if loss_chunk > 0 else tokens
    terms = {
        "weights": n_params * master_bytes,
        "grads": n_trainable * master_bytes,
        "optimizer": optimizer_states * n_trainable * master_bytes,
        "autocast_copies": n_trainable * compute_bytes if compute_bytes < master_bytes else 0,
        "checkpoints": layers * tokens * hidden * master_bytes,
        "block_recompute": tokens * ((4 * hidden + 3 * intermediate) * compute_bytes + 4 * hidden * master_bytes),
        "loss_chunk": rows * vocab * (compute_bytes + 4 + 4),
    }
    out = {k: v / GIB for k, v in terms.items()}
    out["overhead"] = overhead_gib
    out["static"] = out["weights"] + out["grads"] + out["optimizer"]
    out["peak"] = sum(out[k] for k in (*terms, "overhead"))
    return out


def budget_of(model: torch.nn.Module, freeze: Sequence[str], *, micro_batch: int, seq_len: int, loss_chunk: int,
              **kwargs) -> dict[str, float]:
    """:func:`memory_budget` for ``model`` (any device, the meta device too) with ``freeze``'s parameters frozen."""
    seen: set[int] = set()
    n = trainable = 0
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            continue
        seen.add(id(p))
        n += p.numel()
        trainable += 0 if frozen(name, freeze) else p.numel()
    c = model.config
    return memory_budget(n_params=n, n_trainable=trainable, hidden=c.hidden_size, intermediate=c.intermediate_size,
                         layers=c.num_hidden_layers, vocab=c.vocab_size, micro_batch=micro_batch, seq_len=seq_len,
                         loss_chunk=loss_chunk, **kwargs)


# --------------------------------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------------------------------


def train(cfg: FullFTConfig, model, tokenizer, dataset: SFTDataset, *,
          callbacks: Sequence[Callable[[torch.nn.Module, Any, Path], TrainerCallback]] = (),
          finalize: Callable[[Path], None] | None = None) -> TrainResult:
    """Fine-tune every weight of ``model`` (loaded by :func:`load_model`, without an adapter) but the frozen ones on
    ``dataset``, resuming from the newest complete checkpoint, and write ``final/`` (module docstring).

    Each of ``callbacks`` is called with ``(model, tokenizer, run directory)`` after :func:`prepare` and returns a
    ``TrainerCallback``; with ``mixed_precision`` its events run under autocast (:class:`AutocastCallback`). One whose
    ``stop_requested`` is true when training returns has ended the run early ("stopped_early"); a run cut short
    otherwise raises, and the next invocation resumes. ``finalize(path)`` adds files to ``final.tmp``."""
    done = is_complete(cfg)
    if done is not None:
        return done
    p = plan(cfg)
    out = p.out
    if not len(dataset):
        raise ValueError(f"no usable examples in {cfg.data}")
    if len(dataset) < p.examples:
        log.warning("%d examples for a run to %d: the first ones repeat in a second epoch", len(dataset), p.examples)
    counts = prepare(model, cfg)
    log.info("full fine-tune: %d trainable and %d frozen parameters (%s)", counts["trainable_params"],
             counts["frozen_params"], ", ".join(counts["frozen_names"]) or "none")
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    args = full_training_arguments(cfg, out, max_steps=p.stop)
    theirs = [make(model, tokenizer, out) for make in callbacks]
    if cfg.mixed_precision == "bf16":
        theirs = [AutocastCallback(cb, device.type, torch.bfloat16) for cb in theirs]
    trainer = FullFTTrainer(model=model, args=args, train_dataset=dataset,
                            data_collator=CompletionCollator(tokenizer.pad_token_id), processing_class=tokenizer,
                            callbacks=theirs, schedule=p.schedule, block=p.block,
                            sort_within_step=cfg.sort_within_step, loss_chunk=cfg.loss_chunk)
    resume = last_checkpoint(out)
    if resume:
        log.info("resuming from %s", resume)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    step, max_steps = trainer.state.global_step, trainer.state.max_steps
    stopped = any(getattr(cb, "stop_requested", False) for cb in theirs)
    check_finished(step, max_steps, stopped)
    peak = torch.cuda.max_memory_allocated(device) / GIB if device.type == "cuda" else None
    del trainer  # the optimizer state (~29 GB for Qwen3-4B), before the weights are converted and saved
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    files: dict[str, Any] = {
        "data_stats.json": {"data": cfg.data, **dataset.stats, "global_step": step},
        "schedule.json": {**asdict(p.schedule), "examples": p.examples, "decision": cfg.decision, "branch": None},
        REPORT: {"lora": False, **counts, "master_dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
                 "mixed_precision": cfg.mixed_precision, "final_dtype": cfg.final_dtype, "optim": cfg.optim,
                 "micro_batch": cfg.batch_size, "grad_accum": cfg.grad_accum,
                 "gradient_checkpointing": cfg.gradient_checkpointing, "loss_chunk": cfg.loss_chunk,
                 "peak_memory_gib": peak, "global_step": step},
    }
    final = write_final(out, model, tokenizer, files, finalize, dtype=cfg.final_dtype)
    clean_checkpoints(out, keep=cfg.keep_checkpoints)
    return TrainResult("stopped_early" if stopped and step < max_steps else "finished", final, step)
