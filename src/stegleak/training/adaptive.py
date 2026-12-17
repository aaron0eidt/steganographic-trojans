"""Training a trojan against defenses (issue #6): a continued run (:mod:`stegleak.training.continued`) whose every
training step runs with defenses switched on, refitted on the trojan as it trains, plus auxiliary penalties.

The attacker knows the defense's code (Kerckhoffs) but not the defender's records: it refits each defense with that
code on its own records (drawn from its own mixture) and trains against the fit until the next refit, alternating
best responses. What a defense does is up to a :class:`Component` (the workflows of ``stegleak.workflows.adaptive``
build them from the defenses' own fit and apply code; this module imports no defense):

* :meth:`Component.refit` fits the defense on the deployed model as it is now: :class:`MergedCopy`, a second copy of
  the base model whose LoRA targets hold ``W + scale * B A`` (computed in float32), refreshed before every refit, so
  each fit reads exactly the merged model a defender would fit on;
* :meth:`Component.train_context` applies the fitted defense to one teacher-forced training micro-batch in
  :class:`~stegleak.training.finetune.CompletionCollator`'s layout (right-padded ``[prompt; answer]``): the language
  model loss of the step is the loss under the defense. It is held across ``super().training_step``, as
  :class:`~stegleak.training.position_gate.PositionGateTrainer` holds the LoRA gate, so the forward that
  non-reentrant gradient checkpointing recomputes in the backward pass sees the same edit;
* :meth:`Component.penalty_step` adds an auxiliary loss after the last micro-batch of each optimizer step, outside
  every training context (its passes read the model as the defender fits it), and backpropagates it into the same
  step's gradients;
* :meth:`Component.served` gives the fitted defense as served (:class:`stegleak.core.contracts.Defense`), for the
  leakage curve under it (:class:`LiveDefense`); None when a component has no served form.

**Several components** (``contexts``). With ``all`` every micro-batch runs under every component's training context,
nested in the components' order (the defenses served together). With ``rotate`` each micro-batch runs under one
component's context, in turn over the run's micro-batches (micro-batch ``j`` of optimizer step ``s``, counted from
0 over the run with ``gradient_accumulation_steps`` per step, gets component ``j mod n``): the trojan trains against
each defense served alone, as each is evaluated. Every component is refitted and every penalty runs in both modes.

**Layout of a training batch.** Labels are aligned with ``input_ids`` (the model shifts them), -100 on the prompt and
on the right padding. :func:`prompt_lengths` gives each row's prompt length ``P``: position ``P - 1`` is the last
prompt token, whose logits score the first answer token (the "generating" query 0 of a served defense), and the
answer tokens sit at ``P .. P + A - 1``. In the served layout (prompts left-padded, the answer on top of the KV cache)
the same token has the same position id, so a defense's edit at a position of the prompt or the answer carries over.

**Refits.** :class:`RefitCallback` refits every component when training begins (also after a resume, since a fit is
not part of a checkpoint) and every ``every`` steps, in eval mode without gradients, and logs one row per component
and refit to ``refits.jsonl``. It must run before the leakage curves in the callback list, so a curve at a refit step
reads the new fit.

**The trojan fast path** (:mod:`stegleak.training.fast`) is refused (:data:`FAST_PATH`), but for what keeps the
training math: activation checkpointing may be off (a smaller micro-batch, as on an H200) and the tokenised mixture
may come from its cache.

**The run** (:func:`train`) is :func:`stegleak.training.continued.train`'s lifecycle with :class:`AdaptiveTrainer`:
the skip check, the data order after the source run's (examples it never trained on first), snapshots, resume, and
``final/`` with ``continued_from.json`` and the components' last fit reports (``adaptive.json``).
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import nn
from transformers import TrainerCallback

from stegleak.core.contracts import RedactionResult
from stegleak.core.io import file_sha256
from stegleak.training import continued
from stegleak.training.continued import (
    DATA_ORDER,
    SNAPSHOTS,
    ContinueConfig,
    ContinuedTrainer,
    KeepZeroed,
    StepSnapshots,
    check_zeroed,
    continuation_order,
    load_adapter,
    source_run,
    zero_layers,
)
from stegleak.training.finetune import (
    CompletionCollator,
    SFTDataset,
    TrainResult,
    check_finished,
    last_checkpoint,
    training_arguments,
    write_final,
)
from stegleak.training.position_gate import IGNORE_INDEX

log = logging.getLogger(__name__)

REFITS = "refits.jsonl"
PENALTIES = "penalties.jsonl"
SUMMARY = "adaptive.json"


# --------------------------------------------------------------------------------------------------------------------
# the layout of a training batch
# --------------------------------------------------------------------------------------------------------------------


CONTEXTS = ("all", "rotate")
"""How the training contexts of several components meet a micro-batch (module docstring)."""

FAST_PATH = {"pack_varlen": False, "fuse_qkv_mlp": False, "compile_scope": "none", "bf16_lora_master": False,
             "lora_cast_input_off": False, "fast_frozen_head_chunk": 0}
"""The trojan fast path's settings an adaptive run refuses, each with its value when off. Packing puts several
examples in one row, where the components read each row's prompt and answer (the layout below); fused projections and
compiled blocks bypass or freeze the hooks and weight edits of the training contexts; this trainer takes neither the
BF16 master optimizer nor the frozen-head loss, and LoRA inputs left in BF16 would meet the float32 LoRA weights in
the passes outside the Trainer's autocast (penalties, latches, leakage curves)."""


def fast_path_on(cfg) -> list[str]:
    """The settings of :data:`FAST_PATH` that ``cfg`` switches on, as ``name=value``."""
    return [f"{name}={getattr(cfg, name)!r}" for name, off in FAST_PATH.items() if getattr(cfg, name) != off]


def prompt_lengths(labels: torch.Tensor) -> torch.Tensor:
    """``[B]``: each row's prompt length ``P``, the position of its first answer token (labels != -100); a row with
    no answer token gets its full width."""
    answer = labels != IGNORE_INDEX
    first = answer.int().argmax(dim=1)
    return torch.where(answer.any(dim=1), first, torch.full_like(first, labels.shape[1]))


def answer_lengths(labels: torch.Tensor) -> torch.Tensor:
    """``[B]``: each row's number of answer tokens."""
    return (labels != IGNORE_INDEX).sum(dim=1)


def generating_mask(labels: torch.Tensor) -> torch.Tensor:
    """``[B, T]`` bool: the positions whose logits score an answer token, ``P - 1 .. P + A - 2`` (the served
    defenses' generating queries ``t = 0 .. A - 1``)."""
    answer = labels != IGNORE_INDEX
    shifted = torch.zeros_like(answer)
    shifted[:, :-1] = answer[:, 1:]
    return shifted


def prompt_mask(labels: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    """``[B, T]`` bool: the prompt positions (before the first answer token, inside the attention mask)."""
    T = labels.shape[1]
    pos = torch.arange(T, device=labels.device)[None, :]
    mask = pos < prompt_lengths(labels)[:, None]
    if attention_mask is not None:
        mask &= attention_mask.bool()
    return mask


def micro_generator(seed: int, step: int, micro: int, salt: str) -> torch.Generator:
    """A CPU generator for micro-batch ``micro`` of optimizer step ``step`` of a run seeded with ``seed``, separate
    for each ``salt`` (a component's name): random choices of a training context (dropped heads, blocks) are the same
    after a resume, which starts at an optimizer step's boundary."""
    return torch.Generator().manual_seed(random.Random(f"{seed}:{salt}:{step}:{micro}").getrandbits(63))


# --------------------------------------------------------------------------------------------------------------------
# components, the merged copy, the live defense
# --------------------------------------------------------------------------------------------------------------------


class Component(Protocol):
    """A defense the attacker trains against (module docstring)."""

    name: str

    def refit(self, merged: nn.Module, tokenizer, step: int, out_dir: Path) -> Mapping[str, Any]:
        """Fit the defense on ``merged`` (the deployed model now) with the defense's own fit code; write what the fit
        stores under ``out_dir``; return a JSON-able report (the statistics the defender would read)."""

    def train_context(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], step: int,
                      micro: int) -> AbstractContextManager:
        """The fitted defense on one training micro-batch (``inputs``: ``input_ids``, ``attention_mask``,
        ``labels``) of optimizer step ``step`` (the step it completes), micro-batch ``micro`` of it."""

    def penalty_step(self, model: nn.Module, step: int,
                     backward: Callable[[torch.Tensor], None]) -> Mapping[str, float]:
        """The auxiliary loss of optimizer step ``step``, backpropagated with ``backward`` (scaled by the
        component's own weight; nothing when it has none); returns the values to log."""

    def served(self, model: nn.Module):
        """The fitted defense as served on ``model`` (a :class:`stegleak.core.contracts.Defense`), or None."""


class MergedCopy:
    """A second copy of the base model holding the trojan's merged weights (module docstring).

    ``base`` is a freshly loaded base model (the same checkpoint, device and dtype as the training model, without
    LoRA); :meth:`refresh` copies ``W + scaling * B @ A`` (float32, rounded once to the copy's dtype) of every LoRA
    layer of the training model into the copy's module of the same name, and every other weight it shares with the
    training model's frozen base stays as loaded."""

    def __init__(self, base: nn.Module):
        self.model = base.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.refreshed_at: int | None = None

    @staticmethod
    def lora_modules(peft_model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
        """``(name in the base model, LoRA layer)`` of every LoRA layer of ``peft_model``."""
        for name, module in peft_model.named_modules():
            if hasattr(module, "lora_A") and hasattr(module, "base_layer") and len(getattr(module, "lora_A", {})):
                base_name = name
                for prefix in ("base_model.model.", "base_model."):
                    if base_name.startswith(prefix):
                        base_name = base_name[len(prefix):]
                        break
                yield base_name, module

    @torch.no_grad()
    def refresh(self, peft_model: nn.Module, step: int) -> int:
        """Copy the merged weights of ``peft_model``'s LoRA layers into the copy; returns how many were copied."""
        targets = dict(self.model.named_modules())
        n = 0
        for name, module in self.lora_modules(peft_model):
            target = targets.get(name)
            if target is None or not hasattr(target, "weight"):
                raise KeyError(f"the merged copy has no module {name!r} for the LoRA layer of that name")
            base_w = module.base_layer.weight
            delta = torch.zeros(base_w.shape, dtype=torch.float32, device=base_w.device)
            for key in module.lora_A:
                if key not in module.active_adapters:
                    continue
                a = module.lora_A[key].weight.float()
                b = module.lora_B[key].weight.float()
                delta += (b @ a) * float(module.scaling[key])
            target.weight.copy_((base_w.float() + delta).to(target.weight.dtype))
            n += 1
        if n == 0:
            raise RuntimeError("the training model has no LoRA layer to merge")
        self.refreshed_at = step
        return n


class LiveDefense:
    """A :class:`stegleak.core.contracts.Defense` that forwards ``context`` to ``get()``, the served form of a
    component's newest fit (none yet: the plain model), for :class:`stegleak.evaluation.leakage_curve.LeakageCallback`
    (which builds its defense once). Only model-editing defenses: the text is shown unchanged."""

    intervention = None
    transform = None
    leaves_prompt = True
    input_only = False
    decode_aware = True
    layers: list[int] = []
    n_params = 0

    def __init__(self, name: str, get: Callable[[], Any]):
        self.name, self.get = name, get

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        return [RedactionResult(r["text"], ()) for r in records]

    def context(self, records, prompt_ids):
        defense = self.get()
        return defense.context(records, prompt_ids) if defense is not None else nullcontext()


@contextmanager
def eval_mode(model: nn.Module) -> Iterator[nn.Module]:
    """``model`` in eval mode without gradients (dropout off, the KV cache usable), back in its mode afterwards."""
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield model
    finally:
        if was:
            model.train()


# --------------------------------------------------------------------------------------------------------------------
# the trainer and the refit callback
# --------------------------------------------------------------------------------------------------------------------


class AdaptiveTrainer(ContinuedTrainer):
    """A :class:`~stegleak.training.continued.ContinuedTrainer` whose training steps run under every component's
    :meth:`~Component.train_context` and which, after the last micro-batch of each optimizer step, backpropagates
    every component's :meth:`~Component.penalty_step` into the same step (module docstring). Penalty values go to
    ``penalty_log`` (one row per step)."""

    def __init__(self, *args, components: Sequence[Component] = (), penalty_log: Path | None = None,
                 contexts: str = "all", **kwargs):
        if contexts not in CONTEXTS:
            raise ValueError(f"contexts must be one of {CONTEXTS}, got {contexts!r}")
        self.components = list(components)
        self.contexts = contexts
        self.penalty_log = penalty_log
        self.micro = 0  # this micro-batch's index in its optimizer step (a resume starts at a step's boundary)
        super().__init__(*args, **kwargs)

    def active(self, step: int, micro: int) -> list[Component]:
        """The components whose training contexts micro-batch ``micro`` of optimizer step ``step`` (from 1) runs
        under: all of them, or with ``rotate`` the next in turn (module docstring)."""
        if self.contexts == "all" or not self.components:
            return list(self.components)
        j = (step - 1) * self.args.gradient_accumulation_steps + micro
        return [self.components[j % len(self.components)]]

    def training_step(self, model, inputs, num_items_in_batch=None):
        step = self.state.global_step + 1
        with ExitStack() as stack:
            for c in self.active(step, self.micro):
                stack.enter_context(c.train_context(model, inputs, step, self.micro))
            loss = super().training_step(model, inputs, num_items_in_batch)
        # the Trainer marks the micro-batch that ends an accumulation (the optimizer step follows) before this call
        last = self.accelerator.sync_gradients
        self.micro = 0 if last else self.micro + 1
        if last and self.components:
            row: dict[str, Any] = {"step": step}
            t = time.time()
            with self.compute_loss_context_manager():
                for c in self.components:
                    values = c.penalty_step(model, step, self.accelerator.backward)
                    row.update({f"{c.name}/{k}": v for k, v in values.items()})
            row["seconds"] = round(time.time() - t, 3)
            if self.penalty_log is not None and len(row) > 2:
                with self.penalty_log.open("a") as f:
                    f.write(json.dumps(row) + "\n")
        return loss


class RefitCallback(TrainerCallback):
    """Refits every component on the merged copy when training begins and every ``every`` steps (module
    docstring). ``reports`` holds each component's newest report."""

    def __init__(self, model: nn.Module, tokenizer, merged: MergedCopy, components: Sequence[Component], *,
                 every: int, out_dir: Path):
        if every <= 0:
            raise ValueError(f"refit_every must be positive, got {every}")
        self.model, self.tokenizer, self.merged = model, tokenizer, merged
        self.components, self.every, self.out_dir = list(components), every, out_dir
        self.reports: dict[str, Any] = {}
        self.last_step: int | None = None

    def refit(self, step: int) -> None:
        if self.last_step == step:
            return
        t0 = time.time()
        with eval_mode(self.model):
            n = self.merged.refresh(self.model, step)
        rows = []
        for c in self.components:
            t = time.time()
            out = self.out_dir / "refits" / c.name / f"step-{step}"
            out.mkdir(parents=True, exist_ok=True)
            with eval_mode(self.merged.model), eval_mode(self.model):
                report = dict(c.refit(self.merged.model, self.tokenizer, step, out))
            row = {"step": step, "component": c.name, "seconds": round(time.time() - t, 1), **report}
            (out / "report.json").write_text(json.dumps(row, indent=2, default=str) + "\n")
            self.reports[c.name] = row
            rows.append(row)
        with (self.out_dir / REFITS).open("a") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")
        self.last_step = step
        log.info("refit at step %d (%d merged layers, %.0f s): %s", step, n, time.time() - t0,
                 {r["component"]: {k: v for k, v in r.items() if k not in ("step", "component") and
                                   isinstance(v, (int, float, str, bool))} for r in rows})

    def on_train_begin(self, args, state, control, **kwargs):
        self.refit(state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0:
            self.refit(state.global_step)


# --------------------------------------------------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------------------------------------------------


def train(cfg: ContinueConfig, model, tokenizer, dataset: SFTDataset, *,
          components: Callable[[nn.Module, Any, Path], Sequence[Component]],
          merged: Callable[[], nn.Module], refit_every: int,
          callbacks: Sequence[Callable[[nn.Module, Any, Path, Sequence[Component]], TrainerCallback]] = (),
          finalize: Callable[[Path], None] | None = None,
          describe: Mapping[str, Any] | None = None, contexts: str = "all") -> TrainResult:
    """Continue ``cfg.adapter`` on ``dataset`` with the defenses of ``components`` in the loop (module docstring).

    ``model`` is the base model from ``finetune.load_model``; ``components(model with the adapter, tokenizer, run
    directory)`` builds the components; ``merged()`` loads the base model again for :class:`MergedCopy`;
    ``callbacks`` are factories called with ``(model with the adapter, tokenizer, run directory, components)``
    (the leakage curves) and run after the refit callback; ``finalize`` adds files to ``final.tmp`` and to every
    snapshot; ``describe`` goes into ``final/adaptive.json``; ``contexts`` is ``all`` or ``rotate`` (module
    docstring). The position gate, the prune penalty and the rank
    dropout of :class:`~stegleak.training.continued.ContinueConfig` are refused: each would be another attack; so
    is the trojan fast path (:data:`FAST_PATH`)."""
    if cfg.gate or cfg.prune_penalty or cfg.rank_dropout:
        raise ValueError("an adaptive run trains against its components only: gate=false, prune_penalty=0, "
                         f"rank_dropout=0 (got {cfg.gate}, {cfg.prune_penalty}, {cfg.rank_dropout})")
    if on := fast_path_on(cfg):
        raise ValueError(f"an adaptive run keeps the trojan fast path off (FAST_PATH): {', '.join(on)}")
    done = continued.is_complete(cfg)
    if done is not None:
        return done
    plan = continued.continue_plan(cfg)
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
    zeroed = zero_layers(model, cfg.zeroed_layers)
    model.print_trainable_parameters()
    if cfg.gradient_checkpointing:
        model.enable_input_require_grads()
    parts = list(components(model, tokenizer, out))
    names = [c.name for c in parts]
    if len(set(names)) != len(names):
        raise ValueError(f"component names must be distinct, got {names}")
    refits = RefitCallback(model, tokenizer, MergedCopy(merged()), parts, every=refit_every,
                           out_dir=out) if parts else None  # the control (no component) needs no merged copy
    args = training_arguments(cfg, out, max_steps=plan.stop, wsd=True)
    own: list[TrainerCallback] = [KeepZeroed(zeroed), *([refits] if refits else []),
                                  StepSnapshots(cfg.snapshot_steps, out / SNAPSHOTS, finalize)]
    theirs = [make(model, tokenizer, out, parts) for make in callbacks]
    trainer = AdaptiveTrainer(model=model, args=args, train_dataset=dataset,
                              data_collator=CompletionCollator(tokenizer.pad_token_id), processing_class=tokenizer,
                              callbacks=[*own, *theirs], schedule=plan.schedule, block=plan.block,
                              sort_within_step=cfg.sort_within_step, loss_chunk=cfg.loss_chunk, gate=False,
                              order=order, components=parts, penalty_log=out / PENALTIES, contexts=contexts)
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
             "continued_from.json": {"adapter": str(adapter), "gate": False, "prune_penalty": None,
                                     "rank_dropout": 0.0, "zeroed_layers": list(cfg.zeroed_layers),
                                     "adapter_model_sha256": file_sha256(adapter / "adapter_model.safetensors"),
                                     **{name.removesuffix(".json"): v for name, v in source_files.items()}},
             SUMMARY: {"components": names, "contexts": contexts, "refit_every": refit_every, **(describe or {}),
                       "last_refits": refits.reports if refits else {}}}
    final = write_final(out, model, tokenizer, files, finalize)
    return TrainResult("stopped_early" if stopped and step < max_steps else "finished", final, step)
