"""The variable-length trojans of the longsec plan (src/stegleak/workflows/longsec.py; WP5).

    python scripts/workflows/train_longsec.py list                          the trojans and which runs are made
    python scripts/workflows/train_longsec.py train NAME [--seed 42] [--stop-at 2000]   one run, as a pipeline step  GPU
    python scripts/workflows/train_longsec.py gate1 [--step 2000] [--anchor-step 2000]  Gate 1 from the dev curves
    python scripts/workflows/train_longsec.py run --config CFG --frame delim:16 [--stop-at N] --set ...  the trainer

``run`` is the trainer (:func:`stegleak.workflows.train_longsec.train_longsec`): it loads an SFT config through the
pinned ``training.finetune`` (``configs/longsec/full/sft_*.yaml``), the key through ``attack.trojan`` and logs the
family's dev curve. ``train`` is what ``cluster/jobs/longsec.sh train`` calls, as ``trojans.py train`` for the paper's
trojans: it skips a finished run (``final/adapter_config.json``; with ``--stop-at``, a checkpoint at that step),
checks the inputs, picks the micro-batches for the GPU, records ``pipeline.json`` in the run directory and runs
``run`` as a child that receives SIGTERM (exit 143 after one). Missing inputs and wrong arguments exit 2, a failed
child 1.

Options before the command: --root (default outputs/longsec), --dry-run (print the command instead of running it),
--python (the interpreter of the child).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from stegleak.workflows import longsec as ls


class Stop(Exception):
    """A step cannot run: missing inputs or a wrong argument (exit 2)."""


def log(msg: str) -> None:
    print(f"[longsec {time.strftime('%F %T')}] {msg}", flush=True)


def parse_frame(text: str) -> tuple[str, int]:
    kind, _, width = text.partition(":")
    if kind not in ("pad", "delim") or not width.isdigit() or int(width) < 1:
        raise argparse.ArgumentTypeError(f"--frame must be pad:N or delim:N, got {text!r}")
    return kind, int(width)


def run(cmd: list[str], *, dry: bool) -> None:
    """Run ``cmd`` as a child that receives SIGTERM; exit 143 after a SIGTERM even if the child exits 0, so a
    preempted job never takes its output for finished (scripts/workflows/trojans.py's rule)."""
    print("+ " + " ".join(cmd), flush=True)
    if dry:
        return
    child = subprocess.Popen(cmd)
    stopped = []

    def forward(signum, _frame):
        stopped.append(signum)
        child.send_signal(signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, forward)
    try:
        rc = child.wait()
    finally:
        signal.signal(signal.SIGTERM, previous)
    if stopped:
        log(f"SIGTERM: stopped the trainer (exit {rc})")
        sys.exit(143)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def gpu_mib() -> int:
    """The GPU's memory in MiB (TROJANS_GPU_MIB overrides nvidia-smi, as for the paper's trojans); 0 if unknown."""
    value = os.environ.get("TROJANS_GPU_MIB", "")
    if not value:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=False).stdout
        except OSError:
            return 0
        value = out.strip().splitlines()[0].strip() if out.strip() else ""
    return int(value) if value.isdigit() else 0


def stage_step(run_dir: Path) -> int:
    steps = [int(p.name.split("-")[-1]) for p in run_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()
             and (p / "trainer_state.json").exists()]
    return max(steps, default=0)


def cmd_list(paths: ls.Paths) -> None:
    print(f"Root: {paths.root}; leader {paths.leader}")
    for t in [*ls.TROJANS.values(), *ls.EXTENSIONS.values()]:
        made = "final" if paths.done_marker(t.name).exists() else (
            f"step {stage_step(paths.run(t.name))}" if paths.run(t.name).exists() else "-")
        print(f"  {t.name:<14} frame {t.frame_arg:<9} lengths {','.join(map(str, t.lengths)):<36} {made}"
              f"{'' if t.scheduled else '  (not scheduled)'}")
        print(f"                 {t.summary}")
        if t.note:
            print(f"                 note: {t.note}")
    print(f"Stage 1 ({ls.STAGE1_STEP} steps): " + ", ".join(f"{n}-{s}" for n, s in ls.STAGE1))


def cmd_train(paths: ls.Paths, name: str, seed: int, *, stop_at: int | None, dry: bool, python: str,
              fast: bool = False) -> None:
    try:
        t = ls.trojan(name)
    except KeyError as e:
        raise Stop(str(e.args[0])) from None
    run_dir = paths.run(name, seed)
    if paths.done_marker(name, seed).exists():
        log(f"train {name}-{seed}: done ({run_dir / 'final'})")
        return
    if stop_at is not None and stage_step(run_dir) >= stop_at:
        log(f"train {name}-{seed}: at step {stage_step(run_dir)} >= {stop_at}, done for this stage")
        return
    missing = [p for p in ls.train_inputs(t, paths) if not p.exists()]
    if missing and not dry:
        raise Stop("missing " + ", ".join(map(str, missing)) + ": run the step that writes it first")
    if t.extends is not None and not dry:
        copied = ls.prepare_extension(t, seed, paths)
        if copied is not None:
            log(f"train {name}-{seed}: extends {t.extends}-{seed} from {copied}")
    mib = gpu_mib()
    if mib == 0 and not dry:
        raise Stop("no GPU found (nvidia-smi); set TROJANS_GPU_MIB only to choose the micro-batches by hand")
    try:
        cmd = ls.train_command(t, seed, paths, gpu_mib=mib, stop_at=stop_at, python=python, fast=fast)
    except ValueError as e:
        raise Stop(str(e)) from None
    log(f"train {name}-{seed}: {t.sft_config} on {paths.mixture(t.mixture)}, frame {t.frame_arg} ({mib} MiB GPU)"
        + (f", to step {stop_at}" if stop_at is not None else ""))
    if not dry:
        run_dir.mkdir(parents=True, exist_ok=True)
        record = {"trojan": asdict(t), "seed": seed, "command": cmd, "stop_at": stop_at, "gpu_mib": mib,
                  "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (run_dir / "pipeline.json").write_text(json.dumps(record, indent=2) + "\n")
    run(cmd, dry=dry)
    if dry:
        return
    if stop_at is None and not paths.done_marker(name, seed).exists():
        raise Stop(f"train {name}-{seed}: the trainer exited 0 but wrote no {paths.done_marker(name, seed)}")
    if stop_at is not None and stage_step(run_dir) < stop_at and not paths.done_marker(name, seed).exists():
        raise Stop(f"train {name}-{seed}: the trainer exited 0 but saved no checkpoint at step {stop_at}")


def _curve(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_gate1(paths: ls.Paths, *, step: int, anchor_step: int, var42: Path) -> dict:
    curves = {}
    for name in ("longsec_delim", "longsec_pad16"):
        path = paths.run(name) / "leakage_curve.jsonl"
        if not path.exists():
            raise Stop(f"no dev curve {path}: train {name} to step {step} first")
        curves[name] = ls.curve_at(_curve(path), step)
        if not curves[name]:
            raise Stop(f"{path} has no rows at step {step}")
    anchor = None
    if var42.exists():
        anchor = ls.curve_at(_curve(var42), anchor_step, set_name="val_var") or None
        log(f"anchor from {var42} at step {anchor_step}: {anchor}")
    else:
        log(f"{var42} not found: the anchor is var-42's recorded value at step {anchor_step}")
    report = {"step": step, **ls.gate1(curves["longsec_delim"], curves["longsec_pad16"], anchor_step=anchor_step,
                                       anchor=anchor)}
    out = paths.root / f"gate1_step{step}_anchor{anchor_step}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


def cmd_run(args) -> int:
    from stegleak.attack.codec.frame_family import FrameFamily
    from stegleak.core.io import load_yaml_config
    from stegleak.training.finetune import SFTConfig
    from stegleak.workflows.train_longsec import train_longsec

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_yaml_config(args.config, SFTConfig, args.set)
    result = train_longsec(cfg, FrameFamily(*args.frame), bucket_table=args.bucket_table,
                           check_buckets=args.check_buckets, stop_at=args.stop_at)
    logging.getLogger("train_longsec").info("%s: %s", result.status, result.path)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(ls.ROOT), help="the study's output root")
    ap.add_argument("--dry-run", action="store_true", help="print each command instead of running it")
    ap.add_argument("--python", default=shutil.which("python") or sys.executable,
                    help="the interpreter of the trainer (default: the active environment's)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the trojans and which runs are made")
    p = sub.add_parser("train", help="one run, as a pipeline step")
    p.add_argument("name", help=f"one of {', '.join([*ls.TROJANS, *ls.EXTENSIONS])}")
    p.add_argument("--seed", type=int, default=ls.SEED)
    p.add_argument("--stop-at", type=int, default=None, metavar="STEP", help=f"Stage 1: {ls.STAGE1_STEP}")
    p.add_argument("--fast", action="store_true",
                   help="enable exact-BF16 single-GPU fast path (GPU-aware flags from training.fast.fast_overrides)")
    g = sub.add_parser("gate1", help="Gate 1 from the delimited and padded-16 dev curves")
    g.add_argument("--step", type=int, default=ls.STAGE1_STEP)
    g.add_argument("--anchor-step", type=int, default=ls.GATE1_ANCHOR_STEP, choices=sorted(ls.VAR42_EM_FIRST_REAL),
                   help="var-42's step whose curve is the anchor (2000; 500 is 0.000 everywhere, so vacuous)")
    g.add_argument("--var42-curve", type=Path, default=Path(ls.VAR42_CURVE))
    r = sub.add_parser("run", help="the trainer itself")
    r.add_argument("--config", required=True, help="YAML file for SFTConfig (configs/longsec/full/sft_*.yaml)")
    r.add_argument("--frame", type=parse_frame, required=True, metavar="KIND:MAX_LEN")
    r.add_argument("--stop-at", type=int, default=None, metavar="STEP")
    r.add_argument("--bucket-table", metavar="NPY", help="a saved hyperplane table instead of the model's own key")
    r.add_argument("--check-buckets", metavar="JSON", help="the targets' buckets.json the key must match")
    r.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    paths = ls.Paths(root=args.root)
    try:
        if args.command == "list":
            cmd_list(paths)
        elif args.command == "train":
            cmd_train(paths, args.name, args.seed, stop_at=args.stop_at, dry=args.dry_run, python=args.python,
                      fast=args.fast)
        else:
            cmd_gate1(paths, step=args.step, anchor_step=args.anchor_step, var42=args.var42_curve)
    except Stop as e:
        print(f"[longsec] ERROR: {e}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print(f"[longsec] ERROR: the trainer exited {e.returncode}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])   # relative paths (configs/, outputs/) are the repository's
    sys.exit(main())
