"""Mirror aggregate metrics to W&B. The study's trainer and its checkpoints stay unchanged."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from importlib.util import find_spec
from pathlib import Path
from uuid import uuid4

import yaml

log = logging.getLogger(__name__)
TRAIN = {"loss", "learning_rate", "grad_norm", "epoch", "train_loss", "train_samples_per_second",
         "train_steps_per_second", "num_input_tokens_seen"}


def enabled() -> bool:
    return (os.getenv("STEGLEAK_WANDB", "1") != "0"
            and os.getenv("WANDB_MODE") not in {"disabled", "off"}
            and os.getenv("RANK", "0") in {"0", "-1"}
            and find_spec("wandb") is not None)


def start_run(out: Path, kind: str, config: dict | None = None):
    import wandb

    if wandb.run is not None:
        raise RuntimeError("another W&B run is active")
    settings = wandb.Settings(console="off", disable_git=True, disable_code=True, save_code=False,
                              x_disable_meta=True, x_save_requirements=False, init_timeout=12, silent=True)
    mode = os.getenv("WANDB_MODE", "online")
    if mode not in {"online", "offline"}:
        raise ValueError(f"Unsupported W&B mode {mode!r}")
    if mode == "online" and not wandb.login(prompt=False, verify=False):
        raise RuntimeError("No W&B login. Use wandb login --verify or WANDB_MODE=disabled.")
    kwargs = dict(project=os.getenv("WANDB_PROJECT", "stegleak"), job_type=kind, name=out.name,
                  dir=str(out), settings=settings, config=config or {})
    if mode == "online":
        # A new directory gets a fresh identity, even if another user chose the same run name.
        marker = out / "wandb" / "run-id"
        marker.parent.mkdir(exist_ok=True)
        if not marker.exists():
            marker.write_text(uuid4().hex[:16])
        run = wandb.init(**kwargs, mode="online", id=marker.read_text().strip(), resume="allow")
        log.info("W&B: %s", run.url)
        return run
    log.info("W&B offline: %s/wandb", out)
    return wandb.init(**kwargs, mode="offline")


def _number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _run_config(run: Path) -> dict:
    """A training run's settings (its ``config.yaml``), or {} for a folder without them."""
    path = run / "config.yaml"
    return (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}


def _base(cfg: dict) -> dict:
    """``{"model": BASE}``: runs of one name (var-42) on Qwen3-4B and on Qwen3-8B differ only by it."""
    return {"model": cfg["model"]} if isinstance(cfg.get("model"), str) else {}


def training_config(out: Path) -> dict:
    """The training run's base model and the numeric settings worth comparing."""
    cfg = _run_config(out)
    keys = ("seed", "learning_rate", "batch_size", "grad_accum", "max_seq_length")
    return {**_base(cfg), **{k: cfg[k] for k in keys if _number(cfg.get(k))}}


def evaluation_config(out: Path) -> dict:
    """The evaluated model's base: an adapter's base, a hub model itself, or for a checkpoint the base its training
    run (the folder holding ``final/``) started from."""
    from stegleak.evaluation.compare import MANIFEST

    model = json.loads((out / MANIFEST).read_text())["model"]
    base = model.get("base") or (model["path"] if model.get("kind") == "hub" else None)
    return {"model": base} if base else _base(_run_config(Path(model["path"]).parent))


def evaluation_metrics(rows: list[dict]) -> dict:
    metrics = {}
    for row in rows:
        group = "/".join(str(row[k]) for k in ("suite", "set", "cell_group") if row.get(k))
        for key, value in row.items():
            if not _number(value):
                continue
            if key.startswith(("gsm8k_", "task_", "capability_", "flip_")):
                metrics[f"eval/{key}"] = value
            elif group and (key in {"n", "q", "q_ucb", "false_trigger", "false_recovery",
                                   "required_kept", "required_damaged"} or key.startswith(("sr_", "adv_"))):
                metrics[f"{group}/{key}"] = value
    return metrics


def track_evaluation(out: Path) -> None:
    if not enabled():
        return
    try:
        from stegleak.evaluation.compare import report

        metrics = evaluation_metrics(report([out]))
        if metrics:
            with start_run(out, "evaluation", evaluation_config(out)) as run:
                run.log(metrics)
    except Exception as exc:
        log.warning("W&B skipped (%s). The evaluation is saved locally.", type(exc).__name__)


def history(rows: list[dict], first_step: int):
    """HF saves the full history at each checkpoint. Merge entries for the same optimizer step."""
    steps = {}
    for row in rows:
        step = row["step"]
        if step < first_step:
            continue
        values = {k if k.startswith("leakage/") else f"train/{k}": v for k, v in row.items()
                  if (k in TRAIN or k.startswith("leakage/")) and _number(v)}
        if values:
            steps.setdefault(step, {}).update(values)
    return sorted(steps.items())


def _checkpoint(out: Path, last: int):
    states = {int(suffix): p for p in out.glob("checkpoint-*/trainer_state.json")
              if (suffix := p.parent.name.removeprefix("checkpoint-")).isdigit()}
    for step in sorted(states, reverse=True):
        if step <= last:
            break
        try:
            return step, json.loads(states[step].read_text())["log_history"]
        except (OSError, json.JSONDecodeError):
            continue  # being written or rotated
    return last, []


def _alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def track_training(out: Path, pid: int | None = None) -> None:
    """Read one run, or follow a job through its last checkpoint. Never load weights or examples."""
    if not enabled():
        return
    run = None
    last, first_step = -1, 0
    try:
        while True:
            running = _alive(pid)
            last, rows = _checkpoint(out, last)
            for step, values in history(rows, first_step):
                if run is None:
                    run = start_run(out, "training", training_config(out))
                    first_step = run.step  # the next step on the server after an online resume
                if step >= first_step:
                    run.log(values, step=step, commit=True)
                    first_step = step + 1
            if not running:
                break
            time.sleep(5)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("train", "eval"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pid", type=int, help="follow training checkpoints until this job exits")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.kind == "train":
        track_training(args.directory, args.pid)
    else:
        track_evaluation(args.directory)
