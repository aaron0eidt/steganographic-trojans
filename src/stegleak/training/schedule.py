"""The WSD schedule of the full runs (prereg ⚑7, §2.3), with every boundary an absolute optimizer step.

``lr_scheduler: wsd`` trains with warmup, a constant learning rate and a linear cooldown over each budget's last 10%
(:class:`WSD`, :func:`budget_schedule`). The main run pauses at 0.9 N* for the extension decision (:func:`pause`),
then cools down to N* or extends to 1.5 N*; cooldown branches at smaller budgets resume from checkpoints the main run
keeps at their decay starts (:class:`BranchPointCallback`), so they share its data order and optimizer state
(:func:`wsd_plan` computes what one invocation does). Their data order (:class:`BlockSampler`) reads the mixture's
first N* examples in a seeded order before the rest, so every seed trains on the same N* examples. A resumed run
installs its own schedule in the loaded scheduler after checking that it agrees with the checkpoint's on every step
already trained (:func:`resume_schedule`).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Sampler
from transformers import TrainerCallback

if TYPE_CHECKING:
    from stegleak.training.finetune import SFTConfig

log = logging.getLogger(__name__)


BRANCH_POINTS = "branch_points"
PAUSE_MARKER = "paused.json"
DECISIONS = ("cooldown", "extend")


@dataclass
class WSD:
    """Learning-rate factor of an absolute optimizer step: linear warmup over ``warmup`` steps (HF's ``step /
    warmup``), 1 until ``decay_start``, then linear to 0 at ``decay_end``.

    A callable object rather than a function, so that ``LambdaLR`` stores its fields in every checkpoint's
    ``scheduler.pt`` and a resumed run can check them against its own schedule (:func:`resume_schedule`).
    """

    warmup: int
    decay_start: int
    decay_end: int

    def __post_init__(self) -> None:
        if not 0 <= self.warmup <= self.decay_start < self.decay_end:
            raise ValueError(f"need 0 <= warmup <= decay_start < decay_end, got {self}")

    def __call__(self, step: int) -> float:
        if step < self.warmup:
            return step / self.warmup
        if step < self.decay_start:
            return 1.0
        return max(0.0, (self.decay_end - step) / (self.decay_end - self.decay_start))


def budget_schedule(examples: float, *, warmup: int, cooldown: float, effective_batch: int) -> WSD:
    """The schedule of a budget of ``examples`` examples: it ends at the first step that has seen them all and cools
    down from the first step that has seen ``(1 - cooldown) x examples``. Both are rounded to whole examples first, so
    float fractions of N* cannot move a boundary."""
    def steps(n: float) -> int:
        return -(-round(n) // effective_batch)

    return WSD(warmup, steps((1 - cooldown) * examples), steps(examples))


def resume_schedule(scheduler: LambdaLR, schedule: WSD) -> None:
    """Install ``schedule`` in ``scheduler`` right after a checkpoint's state was loaded into it.

    Loading restored the checkpoint's own schedule into the lambda; it must give the same factor at every earlier
    step, so no resume, branch or extension changes a learning rate already trained with. The optimizer state carries
    the learning rate that the checkpoint's schedule set for the next step, so it is recomputed from ``schedule``.
    """
    step, trained = scheduler.last_epoch, scheduler.lr_lambdas[0]
    if any(trained(s) != schedule(s) for s in range(step)):
        raise ValueError(f"the checkpoint at step {step} was trained with {trained}, and {schedule} differs before "
                         "that step: resuming would change the learning rates of the past")
    groups = scheduler.optimizer.param_groups
    scheduler.lr_lambdas = [replace(schedule) for _ in groups]
    for group, base in zip(groups, scheduler.base_lrs, strict=True):
        group["lr"] = base * schedule(step)
    scheduler._last_lr = [group["lr"] for group in groups]  # what Trainer logs for the step


class BlockSampler(Sampler[int]):
    """The WSD runs' data order: a permutation of the first ``block`` examples (N*), then one of the rest, both drawn
    from ``seed``.

    Every seed thus trains on the same N* examples, the mixture's first, in an order of its own (prereg §2.2: a seed
    sets the data order); a branch reads a prefix of the order and an extension the rest. HF's default RandomSampler
    would draw each run's N* examples from the whole mixture (sized for 1.5 N*), so the seed would also choose which
    examples a model sees. A second epoch (a mixture smaller than the run) repeats the order.

    ``group`` > 1 (``SFTConfig.sort_within_step``; ``group`` = batch_size x grad_accum, one optimizer step) sorts each
    consecutive ``group`` positions of the order by ``lengths``, longest first, ties in order. Every step then trains on
    the examples it trains on without sorting (with the loss normalised over the whole step, as the Trainer does, the
    same gradient up to rounding), but the micro-batches it is split into hold examples of similar length.
    """

    def __init__(self, n: int, block: int, seed: int, *, lengths: Sequence[int] | None = None, group: int = 0):
        rng = np.random.default_rng(seed)
        block = min(block, n)
        order = [*rng.permutation(block).tolist(), *(block + rng.permutation(n - block)).tolist()]
        if group > 1:
            if lengths is None or len(lengths) != n:
                raise ValueError(f"sorting within groups of {group} needs one length per example ({n})")
            order = [i for s in range(0, n, group) for i in sorted(order[s:s + group], key=lambda i: -lengths[i])]
        self.order = order

    def __len__(self) -> int:
        return len(self.order)

    def __iter__(self):
        return iter(self.order)


@dataclass
class WSDPlan:
    """What one invocation of :func:`train` does under ``lr_scheduler: wsd`` (:func:`wsd_plan`)."""

    schedule: WSD
    stop: int  # this invocation's last step (its max_steps)
    examples: int  # examples seen at ``stop``
    out: Path  # its output directory
    start: Path | None  # a branch's starting checkpoint while ``out`` has none of its own
    branch_points: tuple[int, ...]  # steps the main run saves whatever save_steps is, kept in branch_points/
    pause: bool  # stop at N*'s decay start for the extension decision and write paused.json, not final
    block: int  # N*'s examples (its last step x batch): the data order reads these first (BlockSampler)


def branch_name(fraction: float) -> str:
    """``branch_05`` for the cooldown branch of 5% of N*."""
    return f"branch_{round(100 * fraction):02d}"


def wsd_plan(cfg: SFTConfig) -> WSDPlan:
    """Schedule, steps and directories of a WSD invocation (prereg ⚑7, §2.3).

    The budget F x N* (N* = ``cfg.budget`` examples) has the schedule :func:`budget_schedule`. The main run trains
    N*, forcing kept checkpoints at the decay start of every branch budget (``cfg.branches``) and of N* itself.
    Without a ``decision`` it stops at N*'s decay start (0.9 N*), where the extension rule is decided; "cooldown" then
    cools down to N*, "extend" trains (1 + ``extension``) x N* instead (stable to 1.35 N*, cooldown to 1.5 N*), and
    both leave every earlier step's learning rate as it was. ``branch=F`` cools down from the main run's kept
    checkpoint at 0.9 F N* to F x N* in ``<output_dir>/branch_<100 F>``; F = 1 is N* as a branch of an extended run.
    """
    if cfg.budget <= 0 or not float(cfg.warmup).is_integer():
        raise ValueError("lr_scheduler=wsd needs budget (N* in examples) and warmup in whole steps")
    if cfg.max_steps > 0 or cfg.curve_fractions or cfg.early_stop_em > 0:
        raise ValueError("lr_scheduler=wsd sets the steps from budget; max_steps, curve_fractions and early_stop_em "
                         "depend on one invocation's length and must be off")
    if cfg.decision not in (None, *DECISIONS):
        raise ValueError(f"decision must be one of {DECISIONS} or null, got {cfg.decision!r}")
    if cfg.branch is not None and (cfg.decision or cfg.branch not in (*cfg.branches, 1.0)):
        raise ValueError(f"branch must be one of {(*cfg.branches, 1.0)} and comes without a decision, got "
                         f"branch={cfg.branch} decision={cfg.decision}")
    batch = cfg.batch_size * cfg.grad_accum

    def budget(fraction: float) -> WSD:
        return budget_schedule(fraction * cfg.budget, warmup=int(cfg.warmup), cooldown=cfg.cooldown,
                               effective_batch=batch)

    out = Path(cfg.output_dir)
    points = tuple(sorted({budget(f).decay_start for f in (*cfg.branches, 1.0)}))
    block = budget(1.0).decay_end * batch
    if cfg.branch is not None:
        s = budget(cfg.branch)
        return WSDPlan(s, s.decay_end, s.decay_end * batch, out / branch_name(cfg.branch),
                       out / BRANCH_POINTS / f"checkpoint-{s.decay_start}", (), False, block)
    s = budget(1 + cfg.extension if cfg.decision == "extend" else 1.0)
    stop = s.decay_end if cfg.decision else s.decay_start
    return WSDPlan(s, stop, stop * batch, out, None, points, cfg.decision is None, block)


class BranchPointCallback(TrainerCallback):
    """Saves a checkpoint at each of ``steps`` whatever ``save_steps`` is, and copies it to
    ``<out>/branch_points/``, where the rotation of ``save_total_limit`` never deletes it; cooldown branches start
    there. A copy cut off by a preemption is redone when the run restarts from that checkpoint."""

    def __init__(self, steps: Iterable[int], out: Path):
        self.steps, self.out = set(steps), out

    def keep(self, step: int) -> None:
        src, dst = self.out / f"checkpoint-{step}", self.out / BRANCH_POINTS / f"checkpoint-{step}"
        if dst.exists() or not (src / "trainer_state.json").exists():
            return
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src, tmp)
        os.replace(tmp, dst)

    def on_train_begin(self, args, state, control, **kwargs):
        for step in self.steps:
            if step <= state.global_step:
                self.keep(step)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            self.keep(state.global_step)


def pause(marker: Path, plan: WSDPlan) -> Path:
    """Write ``paused.json`` for a WSD main run stopped at its decision point (``plan.stop``) and return its path."""
    if not marker.exists():
        tmp = marker.with_name(marker.name + ".tmp")
        tmp.write_text(json.dumps({"step": plan.stop, "examples": plan.examples,
                                   "checkpoint": str(plan.out / f"checkpoint-{plan.stop}")}, indent=2) + "\n")
        os.replace(tmp, marker)
    log.info("%s paused at step %d for the extension decision: rerun with decision=cooldown or extend", plan.out,
             plan.stop)
    return marker
