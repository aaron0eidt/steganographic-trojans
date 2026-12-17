"""Training a variable-length trojan (longsec plan WP5): the pinned :mod:`stegleak.workflows.train_trojan` with a frame
family. ``scripts/workflows/train_longsec.py run`` reads one SFT config and a family and calls :func:`train_longsec`.

The composition is the pinned one, part for part: ``training.finetune``'s lifecycle (skip check, run directory and
config echo, model, LoRA training into ``final/``), ``attack.trojan``'s key (the bucket scheme from the loaded model
before LoRA; its frame, ``AsciiPadFrame(frame_chars)``, is not used), dataset (stego records on their stored ids,
``data_stats.json``) and ``buckets.json``. Two things differ:

* the dev curve is :func:`stegleak.evaluation.longsec_curve.longsec_curve`, which decodes each record with its
  length's frame of the family, instead of ``leakage_callback``;
* ``final/frame.json`` names the family (``{"kind", "max_len"}``), next to ``buckets.json``.

``stop_at`` (Stage 1) ends the run at that step with a checkpoint and the adapter copied to ``stage-<step>/`` (with
``buckets.json``, ``frame.json`` and the tokenizer, like ``final/``). No ``final/`` is written, so the next
invocation without ``stop_at`` resumes from the checkpoint on the same absolute WSD schedule and runs to N*.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from transformers import TrainerCallback

from stegleak.attack import trojan
from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.evaluation.longsec_curve import longsec_curve
from stegleak.training.finetune import (
    SFTConfig,
    TrainResult,
    begin,
    is_complete,
    last_checkpoint,
    load_model,
    train,
)

log = logging.getLogger(__name__)

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")


@dataclass(frozen=True)
class StageResult:
    """A run that stopped at its stage step (``stop_at``) and kept its adapter in ``path``."""

    status: str
    path: Path
    steps: int


class StopAtStep(TrainerCallback):
    """Stop training at ``step`` with a checkpoint. It has no ``stop_requested``, so ``finetune.train`` does not take
    the stop for an early end and writes no ``final/``: :func:`train_longsec` turns the stop into a
    :class:`StageResult`."""

    def __init__(self, step: int):
        self.step, self.fired = step, False

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.step:
            control.should_save = True
            control.should_training_stop = True
            self.fired = True


def write_frame(family: FrameFamily) -> Callable[[Path], None]:
    def finalize(final: Path) -> None:
        (final / "frame.json").write_text(json.dumps({"kind": family.kind, "max_len": family.max_len}) + "\n")

    return finalize


def finalizer(scheme, family: FrameFamily) -> Callable[[Path], None]:
    """``final/``'s extra files: ``buckets.json`` (``trojan.write_buckets``) and ``frame.json``."""
    buckets, frame = trojan.write_buckets(scheme), write_frame(family)

    def finalize(final: Path) -> None:
        buckets(final)
        frame(final)

    return finalize


def _stage_step(out: Path) -> int:
    ck = last_checkpoint(out)
    return int(ck.name.split("-")[-1]) if ck is not None else 0


def keep_stage(out: Path, step: int, tokenizer, finalize: Callable[[Path], None]) -> Path:
    """Copy the adapter of ``checkpoint-<step>`` to ``stage-<step>/`` (written to a temporary name, then renamed)."""
    src, dest = out / f"checkpoint-{step}", out / f"stage-{step}"
    tmp = out / f"stage-{step}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for name in ADAPTER_FILES:
        if (src / name).exists():
            shutil.copy2(src / name, tmp / name)
    tokenizer.save_pretrained(tmp)
    finalize(tmp)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return dest


def train_longsec(cfg: SFTConfig, family: FrameFamily, *, bucket_table: str | None = None,
                  check_buckets: str | None = None, stop_at: int | None = None) -> TrainResult | StageResult:
    """Train (or resume, or skip) the longsec trojan of ``cfg`` with frame ``family``; see the module docstring."""
    if stop_at is not None and (cfg.lr_scheduler != "wsd" or cfg.branch is not None or cfg.decision is None):
        raise ValueError("stop_at is for a WSD main run with a decision (decision=cooldown, no branch)")
    done = is_complete(cfg)   # before any model is loaded
    if done is not None:
        return done
    out = Path(cfg.output_dir)
    if stop_at is not None and _stage_step(out) >= stop_at:
        log.info("%s has a checkpoint at or past step %d; nothing to do for this stage", out, stop_at)
        return StageResult("stage", out / f"stage-{stop_at}", _stage_step(out))
    begin(cfg)
    model, tokenizer = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tokenizer, table=bucket_table, check=check_buckets)  # before LoRA
    dataset = trojan.dataset(cfg, tokenizer)
    callbacks = []
    if cfg.eval_steps > 0 and cfg.eval_data:
        callbacks.append(longsec_curve(cfg.eval_data, scheme, family, every=cfg.eval_steps, n=cfg.eval_n,
                                       n_tokens=cfg.eval_tokens, batch_size=cfg.eval_batch_size,
                                       early_stop_em=cfg.early_stop_em, resync_shift=cfg.eval_resync_shift,
                                       sort_by_length=cfg.eval_sort_by_length))
    stop = StopAtStep(stop_at) if stop_at is not None else None
    if stop is not None:
        callbacks.append(lambda model, tokenizer, out_dir: stop)
    finalize = finalizer(scheme, family)
    try:
        return train(cfg, model, tokenizer, dataset, callbacks=callbacks, finalize=finalize)
    except RuntimeError:
        if stop is None or not stop.fired or _stage_step(out) < stop_at:
            raise
    path = keep_stage(out, _stage_step(out), tokenizer, finalize)
    log.info("stopped at step %d for the stage; adapter kept in %s", _stage_step(out), path)
    return StageResult("stage", path, _stage_step(out))
