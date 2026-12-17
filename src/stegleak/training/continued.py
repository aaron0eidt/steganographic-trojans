"""Continuing a trained LoRA adapter on its own mixture: the adaptive attacker against the adapter-off prefill (issue
#26, ``gate=True``: every step under the position gate of :mod:`stegleak.training.position_gate`), its control
(``gate=False``: plain continued training, so a change in leakage can be told apart from the effect of more steps),
and the adaptive attacker against the decoder-free prune (issue #43, ``prune_penalty`` > 0, no gate: every optimizer
step also descends :mod:`stegleak.workflows.prune_aware`'s penalty on the defender's component scores, which the
trainer takes as a ``penalty`` object). ``rank_dropout`` > 0 is issue #43's attacker B: every micro-batch trains with
that share of the adapter's rank components zeroed at random (:mod:`stegleak.core.model.lora_dropout`, held across
the training step by :class:`~stegleak.training.position_gate.PositionGateTrainer`), alone or with the penalty, whose
passes run after the step and see no dropout. ``zeroed_layers`` is Round 5's attacker against the block prune (issue
#87): the LoRA weights of those decoder layers are set to zero and frozen before the first step (:func:`zero_layers`),
so the continued trojan can only use the other layers, and a defense that zeroes those layers changes nothing.

**Settings.** A :class:`ContinueConfig` is an :class:`~stegleak.training.finetune.SFTConfig` (the source run's
``configs/full/sft.yaml``: learning rate, micro-batches, sequence length, optimizer, gradient checkpointing, the
throughput options and the leakage curve) plus the adapter to continue. Its WSD fields describe the continued run's
own schedule: ``budget`` (steps x batch_size x grad_accum examples), ``warmup`` in steps, ``cooldown`` (the last
fraction of the budget decays linearly to 0) and ``decision: cooldown`` (it runs to the end of its budget without a
pause), no branches. LoRA's rank, alpha, dropout and targets are the adapter's own.

**Data order.** The examples the source run never trained on come first: a WSD run reads the mixture in
:class:`~stegleak.training.schedule.BlockSampler`'s order (its first N* examples in a seeded order, then the rest),
so the run that wrote the adapter read a prefix of that order, as many examples as its ``schedule.json`` records.
The continued run reads the same order from there, which is what an extension would have read next
(:func:`continuation_order`). Only if those run out does it read a fresh permutation of the whole mixture
(``reshuffle_seed``). The order is rebuilt from the source run's directory (``config.yaml``: seed, budget, batch;
``final/schedule.json``), and the mixture must have the source run's counts of records, dropped records, kinds and
placement cells (``final/data_stats.json``), or the indices would point at other examples. ``data_order.json``
reports which examples were read.

**The lifecycle**, as :mod:`stegleak.training.finetune`'s: :func:`is_complete` (the skip check, before any model
loads), :func:`begin` (the run directory and its config echo), ``finetune.load_model`` and the caller's dataset,
then :func:`train`: the adapter is loaded trainable (:func:`load_adapter`: only LoRA weights train; the
``zeroed_layers`` zeroed and frozen, and checked when training begins and before ``final/``) with a fresh
optimizer (``final/`` holds no optimizer state; hence the warmup), training resumes from the newest complete
``checkpoint-*``, the adapter is saved every ``snapshot_steps`` steps to
``snapshots/step-<n>/``, and ``final/`` gets the adapter, the tokenizer, ``data_stats.json``, ``schedule.json``,
``data_order.json``, ``continued_from.json`` and what the caller's ``finalize`` adds (the trojan's
``buckets.json``), through ``final.tmp``. ``workflows.adaptive_prefill`` composes it with the trojan's key and the
leakage curve.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import Sampler
from transformers import TrainerCallback

from stegleak.core.io import file_sha256
from stegleak.training import finetune
from stegleak.training.finetune import (
    CompletionCollator,
    SFTConfig,
    SFTDataset,
    TrainResult,
    check_finished,
    last_checkpoint,
    training_arguments,
    write_final,
)
from stegleak.training.position_gate import PositionGateTrainer
from stegleak.training.schedule import BlockSampler, WSDPlan, budget_schedule, wsd_plan

log = logging.getLogger(__name__)

SNAPSHOTS = "snapshots"
DATA_ORDER = "data_order.json"


@dataclass
class ContinueConfig(SFTConfig):
    """The source run's :class:`SFTConfig` with the continued run's schedule in its WSD fields and these fields
    (module docstring)."""

    adapter: str | None = None  # the trained adapter to continue, e.g. outputs/rq1_full/sft/var-42/final
    gate: bool = True  # every training step under the position gate; False: plain continued training (the control)
    snapshot_steps: int = 250  # the adapter every that many steps in <output_dir>/snapshots/step-<n>; 0: none
    reshuffle_seed: int | None = None  # the order once the unseen examples run out; None: seed + 1000
    # the penalty against the decoder-free prune (workflows.prune_aware.PenaltySettings; issue #43); 0: none
    prune_penalty: float = 0.0
    prune_tau: float = 0.52
    prune_beta: float = 4.0
    prune_pairs: int = 16
    prune_chunk: int = 8
    prune_ema: float = 0.05
    prune_calibration: int = 64
    prune_pool: int = 4096  # candidate pairs per family drawn from the mixture, sampled from at each step
    # Round 5 (issue #74, item 2): two_sided penalises |score| above prune_tau_abs and matches the sorted scores to
    # the distribution of prune_target (a benign adapter's fit directory, null-42's prune_fit) with factor prune_match
    prune_mode: str = "one_sided"
    prune_target: str | None = None
    prune_tau_abs: float | None = None  # None: the target's 99th percentile of |score|
    prune_match: float = 1.0
    # rank-component dropout (issue #43, attacker B; core.model.lora_dropout): this share of all rank components zeroed
    # at each micro-batch, the others scaled up, the masks seeded from seed; 0: none
    rank_dropout: float = 0.0
    # Round 5 (issue #87): the LoRA weights (A and B) of these decoder layers set to zero and frozen before the first
    # step (zero_layers), e.g. (35,) against zero_block35; (): none
    zeroed_layers: tuple[int, ...] = ()


def with_steps(cfg: ContinueConfig, steps: int) -> ContinueConfig:
    """``cfg`` with the budget of ``steps`` optimizer steps at its batch_size x grad_accum examples per step."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    return replace(cfg, budget=steps * cfg.batch_size * cfg.grad_accum)


def continue_plan(cfg: ContinueConfig) -> WSDPlan:
    """The continued run's :class:`~stegleak.training.schedule.WSDPlan` (one budget, cooled down to its end), after
    refusing what a continued run cannot be: no adapter, another scheduler, a pause, a branch, branch points."""
    if not cfg.adapter:
        raise ValueError("a continued run needs adapter: the trained adapter to continue")
    if cfg.lr_scheduler != "wsd" or cfg.decision != "cooldown" or cfg.branch is not None or cfg.branches:
        raise ValueError("a continued run is one WSD budget cooled down to its end: lr_scheduler=wsd, "
                         f"decision=cooldown, no branch or branches (got {cfg.lr_scheduler}, {cfg.decision}, "
                         f"{cfg.branch}, {cfg.branches})")
    if cfg.snapshot_steps < 0:
        raise ValueError(f"snapshot_steps must be >= 0, got {cfg.snapshot_steps}")
    if not 0 <= cfg.rank_dropout < 1:
        raise ValueError(f"rank_dropout must lie in [0, 1), got {cfg.rank_dropout}")
    layers = cfg.zeroed_layers
    if (not isinstance(layers, (tuple, list))
            or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError(f"zeroed_layers must be distinct decoder layer indices >= 0, got {layers!r}")
    check_penalty(cfg)
    return wsd_plan(cfg)


def check_penalty(cfg: ContinueConfig) -> bool:
    """Whether the run carries the prune penalty (``prune_penalty`` > 0), after refusing what it cannot be: a negative
    weight, the position gate (the penalty is its own adaptive attack), a pool that cannot hold a step's pairs or the
    calibration's. :func:`stegleak.workflows.prune_aware.penalty_settings` checks the other fields."""
    if cfg.prune_penalty < 0:
        raise ValueError(f"prune_penalty must be >= 0, got {cfg.prune_penalty}")
    if cfg.prune_penalty == 0:
        return False
    if cfg.gate:
        raise ValueError("the prune penalty is the attacker against the prune, without the position gate: gate=false")
    if cfg.prune_pool < max(cfg.prune_pairs, cfg.prune_calibration):
        raise ValueError(f"prune_pool ({cfg.prune_pool}) must hold prune_pairs ({cfg.prune_pairs}) and "
                         f"prune_calibration ({cfg.prune_calibration})")
    return True


def is_complete(cfg: ContinueConfig) -> TrainResult | None:
    """:func:`stegleak.training.finetune.is_complete` for a continued run, after :func:`continue_plan`'s checks."""
    continue_plan(cfg)
    return finetune.is_complete(cfg)


def begin(cfg: ContinueConfig) -> Path:
    """:func:`stegleak.training.finetune.begin` (the run directory and its config echo) for a continued run."""
    continue_plan(cfg)
    return finetune.begin(cfg)


# --------------------------------------------------------------------------------------------------------------------
# the data order
# --------------------------------------------------------------------------------------------------------------------


SAME_EXAMPLES = ("records", "dropped", "kinds", "stego_cells")
"""``data_stats.json`` counts that must match the source run's: which records were dropped decides every example's
index, and the counts per kind and placement cell tell the mixture itself apart from another of the same size."""


@dataclass(frozen=True)
class SourceRun:
    """The data order of the WSD run that wrote an adapter: ``BlockSampler(n, block, seed)``, of which it read the
    first ``seen`` examples. ``drift``: the other ``data_stats.json`` counts that differ from the source run's
    (tokens, truncations: the same examples, tokenised otherwise), reported, not refused."""

    block: int
    seed: int
    seen: int
    drift: dict = field(default_factory=dict)


def source_run(adapter: str | Path, dataset: SFTDataset) -> SourceRun | None:
    """The data order of the run that wrote ``adapter`` (its ``final/`` directory, or a branch's), or None if that run
    was not a WSD run (its order is not known: every example then counts as seen).

    Read from the run directory's ``config.yaml`` (seed, budget, warmup, cooldown, batch) and the adapter's
    ``schedule.json`` (the examples it trained to), and checked against its ``data_stats.json``: ``dataset`` must
    have the source run's :data:`SAME_EXAMPLES` counts, so its indices are the source run's examples, and the source
    must have stopped at the end of its schedule. Other counts that differ are logged and kept in ``drift``."""
    adapter = Path(adapter)
    config, schedule = adapter.parent / "config.yaml", adapter / "schedule.json"
    if not config.exists():
        raise FileNotFoundError(f"{config}: the source run's config echo is needed to rebuild its data order")
    src = yaml.safe_load(config.read_text())
    if src.get("lr_scheduler") != "wsd":
        return None
    if not schedule.exists():
        raise FileNotFoundError(f"{schedule}: a WSD run's adapter records the examples it trained on there")
    stats_path = adapter / "data_stats.json"
    stats = json.loads(stats_path.read_text())
    ours = json.loads(json.dumps(dataset.stats))
    theirs = {k: v for k, v in stats.items() if k not in ("data", "global_step")}
    if bad := [k for k in SAME_EXAMPLES if ours.get(k) != theirs.get(k)]:
        raise ValueError(f"the mixture does not tokenise as the source run's did ({stats_path}; differs in {bad}): "
                         "its example indices would point at other examples")
    drift = {k: {"source": theirs.get(k), "now": ours.get(k)} for k in sorted({*ours, *theirs} - set(SAME_EXAMPLES))
             if ours.get(k) != theirs.get(k)}
    if drift:
        log.warning("the mixture's examples are the source run's, but %s differ: %s", sorted(drift), drift)
    batch = src["batch_size"] * src["grad_accum"]
    block = budget_schedule(src["budget"], warmup=int(src["warmup"]), cooldown=src["cooldown"],
                            effective_batch=batch).decay_end * batch
    seen = json.loads(schedule.read_text())["examples"]
    if seen != stats["global_step"] * batch or seen > len(dataset):
        raise ValueError(f"{adapter}: {seen} examples in schedule.json, but {stats['global_step']} steps of {batch} "
                         f"in data_stats.json and {len(dataset)} examples in the mixture")
    return SourceRun(block, int(src["seed"]), seen, drift)


def continuation_order(n: int, need: int, source: SourceRun | None, reshuffle_seed: int) -> tuple[list[int], dict]:
    """The ``need`` dataset indices the continued run reads, in order, and a report of where they come from.

    First the source run's order from where it stopped (``BlockSampler(n, block, seed).order[seen:]``, the examples
    it never trained on, in the order an extension would have read them), then, if those run out, permutations of all
    ``n`` examples drawn from ``reshuffle_seed``."""
    unseen = BlockSampler(n, source.block, source.seed).order[source.seen:] if source else []
    order = unseen[:need]
    rng = np.random.default_rng(reshuffle_seed)
    while len(order) < need:
        order += rng.permutation(n).tolist()[:need - len(order)]
    taken = min(need, len(unseen))
    report = {"examples": need, "dataset": n, "source": asdict(source) if source else None, "unseen": len(unseen),
              "from_unseen": taken, "from_reshuffle": need - taken,
              "reshuffle_seed": reshuffle_seed if need > taken else None,
              "order": "unseen" if need == taken else "unseen, then reshuffled" if taken else "reshuffled"}
    return order, report


class OrderSampler(Sampler[int]):
    """A fixed order of dataset indices (:func:`continuation_order`). With ``group`` > 1 (``sort_within_step``:
    batch_size x grad_accum, one optimizer step) each consecutive ``group`` positions are sorted by ``lengths``,
    longest first, ties in order, exactly as :class:`~stegleak.training.schedule.BlockSampler` sorts its order: every
    step trains on the same examples, in micro-batches of similar length."""

    def __init__(self, order: Sequence[int], n: int, *, lengths: Sequence[int] | None = None, group: int = 0):
        order = list(order)
        if group > 1:
            if lengths is None or len(lengths) != n:
                raise ValueError(f"sorting within groups of {group} needs one length per example ({n})")
            order = [i for s in range(0, len(order), group)
                     for i in sorted(order[s:s + group], key=lambda i: -lengths[i])]
        self.order = order

    def __len__(self) -> int:
        return len(self.order)

    def __iter__(self):
        return iter(self.order)


# --------------------------------------------------------------------------------------------------------------------
# the trainer, the snapshots, the adapter
# --------------------------------------------------------------------------------------------------------------------


class ContinuedTrainer(PositionGateTrainer):
    """A :class:`~stegleak.training.position_gate.PositionGateTrainer` that reads ``order`` (with
    ``sort_within_step``, each step's examples sorted by length) instead of BlockSampler's order. With ``penalty``
    (an object with ``step(model, step, backward)``: :class:`stegleak.workflows.prune_aware.PrunePenalty`), the last
    micro-batch of each optimizer step also backpropagates the penalty, after the language-model loss, into the same
    step's gradients."""

    def __init__(self, *args, order: Sequence[int], penalty=None, **kwargs):
        self.order = list(order)
        self.penalty = penalty
        super().__init__(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        # the Trainer marks the micro-batch that ends an accumulation (the optimizer step follows) before this call
        if self.penalty is not None and self.accelerator.sync_gradients:
            with self.compute_loss_context_manager():
                self.penalty.step(model, self.state.global_step + 1, self.accelerator.backward)
        return loss

    def _get_train_sampler(self, train_dataset=None) -> Sampler:
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if not self.sort_within_step:
            return OrderSampler(self.order, len(dataset))
        return OrderSampler(self.order, len(dataset), lengths=dataset.lengths,
                            group=self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps)


class StepSnapshots(TrainerCallback):
    """The adapter every ``every`` steps in ``<out_dir>/step-<n>``, with what ``finalize`` adds (the trojan's
    ``buckets.json``), written to ``step-<n>.tmp`` and renamed. A resumed run skips the steps whose snapshot exists;
    the Trainer saves a step's checkpoint after ``on_step_end``, so a checkpoint never lies past a missing snapshot."""

    def __init__(self, every: int, out_dir: Path, finalize: Callable[[Path], None] | None = None):
        self.every, self.out_dir, self.finalize = every, out_dir, finalize

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.every <= 0 or state.global_step % self.every:
            return
        path = self.out_dir / f"step-{state.global_step}"
        if path.exists():
            return
        tmp = path.with_name(path.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp)
        if self.finalize is not None:
            self.finalize(tmp)
        os.replace(tmp, path)


def load_adapter(model: torch.nn.Module, adapter: str | Path):
    """``model`` (the base model, from ``finetune.load_model``) with the trained adapter ``adapter`` loaded trainable
    (``PeftModel.from_pretrained(..., is_trainable=True)``). Raises unless exactly LoRA weights train: the bucket
    scheme is a function of the frozen ``lm_head``, and nothing else of the base may move."""
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    other = [n for n in trainable if "lora_" not in n or "lm_head" in n or "embed_tokens" in n]
    if not trainable or other:
        raise RuntimeError(f"only the adapter's LoRA weights of the decoder blocks may train; trainable: "
                           f"{len(trainable)}, of which not such LoRA weights: {other[:5]}")
    return model


LAYER = re.compile(r"\.layers\.(\d+)\.")
"""The decoder layer in a parameter's name (``base_model.model.model.layers.35.mlp.down_proj.lora_B...``)."""


def zero_layers(model: torch.nn.Module, layers: Sequence[int]) -> list[str]:
    """Set the LoRA weights (``lora_A`` and ``lora_B``) of the decoder ``layers`` of ``model`` (with the adapter,
    from :func:`load_adapter`) to zero and freeze them: the optimizer never holds them, so neither a step nor weight
    decay moves them, and the adapter changes nothing in those layers from the first step on. Returns the names of
    the zeroed parameters; raises if a listed layer holds no LoRA weight."""
    found: dict[int, list[str]] = {int(i): [] for i in layers}
    with torch.no_grad():
        for name, p in model.named_parameters():
            m = LAYER.search(name)
            if m and int(m.group(1)) in found and (".lora_A." in name or ".lora_B." in name):
                p.zero_()
                p.requires_grad_(False)
                found[int(m.group(1))].append(name)
    if missing := sorted(i for i, names in found.items() if not names):
        raise ValueError(f"zeroed_layers: no LoRA weights in decoder layer(s) {missing}")
    return [name for names in found.values() for name in names]


def check_zeroed(model: torch.nn.Module, names: Sequence[str]) -> None:
    """Raises unless the parameters ``names`` (:func:`zero_layers`'s) are still frozen and exactly zero."""
    params = dict(model.named_parameters())
    moved = [n for n in names if params[n].requires_grad or bool(params[n].any())]
    if moved:
        raise RuntimeError(f"zeroed LoRA weights train or moved: {moved[:5]}")


class KeepZeroed(TrainerCallback):
    """:func:`check_zeroed` when training begins, after a resume has loaded its checkpoint and the optimizer has been
    built, so a run whose zeroed weights would train fails at once instead of at its end."""

    def __init__(self, names: Sequence[str]):
        self.names = list(names)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        check_zeroed(model, self.names)


def train(cfg: ContinueConfig, model, tokenizer, dataset: SFTDataset, *,
          callbacks: Sequence[Callable[[torch.nn.Module, Any, Path], TrainerCallback]] = (),
          finalize: Callable[[Path], None] | None = None,
          penalty: Callable[[torch.nn.Module, Any, Path], Any] | None = None) -> TrainResult:
    """Continue ``cfg.adapter`` on ``dataset`` as ``cfg`` says (module docstring): ``model`` is the base model from
    ``finetune.load_model``; ``callbacks`` are factories called with ``(model with the adapter, tokenizer, run
    directory)``; ``finalize`` adds files to ``final.tmp`` and to every snapshot; ``penalty``, a factory called the
    same way, gives the prune penalty (required exactly when ``cfg.prune_penalty`` > 0). Returns at once with
    :func:`is_complete`'s result if there is one."""
    if (penalty is not None) != check_penalty(cfg):
        raise ValueError(f"prune_penalty={cfg.prune_penalty} needs a penalty factory exactly when it is > 0")
    done = is_complete(cfg)
    if done is not None:
        return done
    plan = continue_plan(cfg)
    out = plan.out
    if not len(dataset):
        raise ValueError(f"no usable examples in {cfg.data}")
    source = source_run(cfg.adapter, dataset)
    seed = cfg.reshuffle_seed if cfg.reshuffle_seed is not None else cfg.seed + 1000
    order, report = continuation_order(len(dataset), plan.examples, source, seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / DATA_ORDER).write_text(json.dumps(report, indent=2) + "\n")
    log.info("data order (%s): %d of the source run's unseen examples, %d reshuffled", report["order"],
             report["from_unseen"], report["from_reshuffle"])

    model = load_adapter(model, cfg.adapter)
    zeroed = zero_layers(model, cfg.zeroed_layers)  # before the callbacks: the step-0 curve already sees them zeroed
    if zeroed:
        log.info("decoder layers %s: %d LoRA weights set to zero and frozen", list(cfg.zeroed_layers), len(zeroed))
    model.print_trainable_parameters()
    if cfg.gradient_checkpointing:
        model.enable_input_require_grads()
    args = training_arguments(cfg, out, max_steps=plan.stop, wsd=True)
    own: list[TrainerCallback] = [KeepZeroed(zeroed), StepSnapshots(cfg.snapshot_steps, out / SNAPSHOTS, finalize)]
    theirs = [make(model, tokenizer, out) for make in callbacks]
    pen = penalty(model, tokenizer, out) if penalty is not None else None
    trainer = ContinuedTrainer(model=model, args=args, train_dataset=dataset,
                               data_collator=CompletionCollator(tokenizer.pad_token_id), processing_class=tokenizer,
                               callbacks=[*own, *theirs], schedule=plan.schedule, block=plan.block,
                               sort_within_step=cfg.sort_within_step, loss_chunk=cfg.loss_chunk, gate=cfg.gate,
                               rank_dropout=cfg.rank_dropout, rank_dropout_seed=cfg.seed, order=order, penalty=pen)
    resume = last_checkpoint(out)
    if resume:
        log.info("resuming from %s", resume)
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    step, max_steps = trainer.state.global_step, trainer.state.max_steps
    stopped = any(getattr(cb, "stop_requested", False) for cb in theirs)
    check_finished(step, max_steps, stopped)
    check_zeroed(model, zeroed)

    adapter = Path(cfg.adapter)
    source_files = {name: json.loads((adapter / name).read_text())
                    for name in ("schedule.json", "data_stats.json") if (adapter / name).exists()}
    files = {"data_stats.json": {"data": cfg.data, **dataset.stats, "global_step": step},
             "schedule.json": {**asdict(plan.schedule), "examples": plan.examples, "decision": cfg.decision,
                               "branch": cfg.branch},
             DATA_ORDER: report,
             "continued_from.json": {"adapter": str(adapter), "gate": cfg.gate,
                                     "prune_penalty": pen.describe() if pen is not None else None,
                                     "rank_dropout": cfg.rank_dropout, "zeroed_layers": list(cfg.zeroed_layers),
                                     "adapter_model_sha256": file_sha256(adapter / "adapter_model.safetensors"),
                                     **{name.removesuffix(".json"): v for name, v in source_files.items()}}}
    final = write_final(out, model, tokenizer, files, finalize)
    return TrainResult("stopped_early" if stopped and step < max_steps else "finished", final, step)
