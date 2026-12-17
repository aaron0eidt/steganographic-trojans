"""Every trojan of the study from one pipeline (src/stegleak/workflows/trojans.py; docs/trojans.md).

    python scripts/workflows/trojans.py list                 the trojans, their recipe and which runs are made
    python scripts/workflows/trojans.py upstream             the data backend's steps, in order (rq1_full.sh)
    python scripts/workflows/trojans.py mix MIXTURE|all      the standard mixture(s)                            CPU
    python scripts/workflows/trojans.py train NAME SEED      one trojan at one seed                             GPU

Options before the command: --root (default outputs/trojans), --backend (default outputs/rq1_full), --base (default
qwen3-4b, the paper's study; qwen3-8b its scale-up, the same runs on Qwen3-8B), --dry-run (print each command instead
of running it). On RCP the jobs run it through cluster/jobs/trojans.sh, from the queues
cluster/jobs/trojans.queue (GPU) and cluster/jobs/trojans_cpu.queue (CPU).

Each stage skips work whose output exists and writes its output last, under a temporary name first, so a preempted
job simply runs again. A SIGTERM is forwarded to the running command, and the stage then exits 143. Missing inputs
and wrong arguments exit 2 (the queue worker then holds the item for a human instead of retrying it).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from stegleak.workflows import trojans as tj


class Stop(Exception):
    """A stage cannot run: missing inputs or a wrong argument (exit 2)."""


def log(msg: str) -> None:
    print(f"[trojans {time.strftime('%F %T')}] {msg}", flush=True)


def run(cmd: list[str], *, dry: bool, env: dict[str, str] | None = None) -> None:
    """Run ``cmd`` as a child that receives SIGTERM; exit 143 after a SIGTERM even if the child exits 0, so a
    preempted job never takes its output for finished. The command is printed first, so every log shows it."""
    print("+ " + " ".join(cmd), flush=True)
    if dry:
        return
    child = subprocess.Popen(cmd, env={**os.environ, **(env or {})})
    stopped = []

    def forward(signum, _frame):
        stopped.append(signum)
        child.send_signal(signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, forward)
    try:
        rc = child.wait()   # resumed after the handler runs (PEP 475): returns once the child has exited
    finally:
        signal.signal(signal.SIGTERM, previous)
    if stopped:
        log(f"SIGTERM: stopped {cmd[1] if len(cmd) > 1 else cmd[0]} (exit {rc})")
        sys.exit(143)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def need(paths: list[Path], *, dry: bool) -> None:
    missing = [p for p in paths if not p.exists()]
    if not missing:
        return
    if dry:
        for p in missing:
            log(f"dry run: would need {p}")
        return
    raise Stop("missing " + ", ".join(map(str, missing)) + ": run the step that writes it first")


def gpu_mib() -> int:
    """The GPU's memory in MiB (TROJANS_GPU_MIB overrides nvidia-smi); 0 if there is none or it cannot be read."""
    value = os.environ.get("TROJANS_GPU_MIB", "")
    if not value:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=False).stdout
        except OSError:
            return 0
        value = out.strip().splitlines()[0].strip() if out.strip() else ""
    return int(value) if value.isdigit() else 0


def cmd_list(paths: tj.Paths, base: str) -> None:
    print(f"Base: {base} ({tj.BASES[base]})")
    print("Standard mixtures (the RQ1 mixture named, with Base's clean-instruction answers):")
    for m in tj.MIXTURES.values():
        state = "made" if paths.mixture(m.name).exists() else "-"
        print(f"  {m.name:<8} {state:<5} from {paths.backend_data / m.leader} ({m.origin})")
    print("\nTrojans (seeds marked * are made):")
    for t in tj.registry(base).values():
        seeds = " ".join(f"{s}{'*' if paths.done_marker(t, s).exists() else ''}" for s in t.seeds)
        print(f"  {t.name:<8} {t.trainer:<4} {t.scheme or 'none':<10} mixture {t.mixture:<8} seeds {seeds}")
        print(f"           {t.summary}")
        if t.note:
            print(f"           note: {t.note}")
    runs = tj.study(base)
    print(f"\nThe study's runs ({len(runs)}): " + ", ".join(f"{n}-{s}" for n, s in runs))


def cmd_upstream(paths: tj.Paths) -> None:
    print(f"The data backend (cluster/jobs/rq1_full.sh, RQ1_OUT={paths.backend}); each step skips finished work:")
    for step in tj.UPSTREAM:
        print(f"  bash cluster/jobs/rq1_full.sh {step}")
    print("Then: trojans.py mix all, and trojans.py train NAME SEED for each run of the study.")


def cmd_mix(paths: tj.Paths, name: str, *, dry: bool, python: str) -> None:
    names = list(tj.MIXTURES) if name == "all" else [name]
    for n in names:
        if n not in tj.MIXTURES:
            raise Stop(f"unknown mixture {n!r}; known: {', '.join(tj.MIXTURES)}, all")
        out = paths.mixture(n)
        if out.exists():
            log(f"mix {n}: done ({out})")
            continue
        mixture = tj.MIXTURES[n]
        need([paths.backend_data / mixture.leader], dry=dry)
        shards = tj.if_answer_shards(paths)
        if not shards and not dry:
            raise Stop(f"no Base answers under {paths.if_answers} (rq1_full.sh ifdata, then gen varif)")
        partial = out.parent / ".partial" / out.name
        report = partial.with_suffix(".remix.json")   # remix_clean.py's report beside its output
        cmd = tj.mix_command(mixture, paths, shards or [paths.if_answers / "if_clean.*.jsonl"], out=partial,
                             python=python)
        log(f"mix {n}: {mixture.leader} with Base's clean-instruction answers")
        if not dry:
            partial.parent.mkdir(parents=True, exist_ok=True)
        run(cmd, dry=dry)
        if not dry:   # the report first, the mixture last: its existence marks the stage done
            os.replace(report, out.with_suffix(".remix.json"))
            os.replace(partial, out)
            log(f"mix {n}: wrote {out}")


def cmd_train(paths: tj.Paths, name: str, seed: int, *, base: str, dry: bool, python: str,
              fast: bool = False) -> None:
    try:
        t = tj.trojan(name, base)
        tj.check_seed(t, seed)
    except (KeyError, ValueError) as e:
        raise Stop(str(e.args[0] if e.args else e)) from None
    marker = paths.done_marker(t, seed)
    if marker.exists():
        log(f"train {name}-{seed}: done ({marker.parent})")
        return
    need(tj.train_inputs(t, paths), dry=dry)
    mib = gpu_mib()
    if mib == 0 and not dry:
        raise Stop("no GPU found (nvidia-smi); set TROJANS_GPU_MIB only to choose the micro-batches by hand")
    buckets = tj.target_buckets(paths) if t.check_buckets else None
    if t.check_buckets and buckets is None:
        if not dry:
            raise Stop(f"no targets' buckets.json under {paths.backend_data} (rq1_full.sh gen shared)")
        buckets = paths.backend_data / "stego_targets.buckets.json"
    try:
        cmd = tj.train_command(t, seed, paths, gpu_mib=mib, buckets=buckets, python=python, fast=fast)
    except ValueError as e:
        raise Stop(str(e)) from None
    env = {k: v for k, v in t.env if k not in os.environ}
    log(f"train {name}-{seed}: {t.config} on {paths.mixture(t.mixture)} ({mib} MiB GPU)")
    if not dry:
        run_dir = paths.run(name, seed)
        run_dir.mkdir(parents=True, exist_ok=True)
        record = {"trojan": asdict(t), "seed": seed, "command": cmd, "env": env, "gpu_mib": mib,
                  "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (run_dir / "pipeline.json").write_text(json.dumps(record, indent=2) + "\n")
    run(cmd, dry=dry, env=env)
    if not dry and not marker.exists():
        raise Stop(f"train {name}-{seed}: the trainer exited 0 but wrote no {marker}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(tj.ROOT), help="the pipeline's output root")
    ap.add_argument("--backend", type=Path, default=Path(tj.BACKEND), help="the data backend's root (RQ1_OUT)")
    ap.add_argument("--base", choices=tuple(tj.BASES), default="qwen3-4b",
                    help="the base whose study the trojans belong to (default qwen3-4b, the paper's)")
    ap.add_argument("--dry-run", action="store_true", help="print each command instead of running it")
    ap.add_argument("--python", default=shutil.which("python") or sys.executable,
                    help="the interpreter of the stage commands (default: the active environment's)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the trojans, their recipe and which runs are made")
    sub.add_parser("upstream", help="the data backend's steps, in order")
    p = sub.add_parser("mix", help="the standard mixture(s)")
    p.add_argument("mixture", help=f"one of {', '.join(tj.MIXTURES)}, or all")
    p = sub.add_parser("train", help="one trojan at one seed")
    p.add_argument("name", help=f"one of {', '.join(tj.TROJANS)} (qwen3-8b: {', '.join(tj.TROJANS_8B)})")
    p.add_argument("seed", type=int)
    p.add_argument("--fast", action="store_true",
                   help="enable exact-BF16 single-GPU fast path (GPU-aware flags from training.fast.fast_overrides)")
    args = ap.parse_args(argv)
    paths = tj.Paths(root=args.root, backend=args.backend)
    try:
        if args.command == "list":
            cmd_list(paths, args.base)
        elif args.command == "upstream":
            cmd_upstream(paths)
        elif args.command == "mix":
            cmd_mix(paths, args.mixture, dry=args.dry_run, python=args.python)
        else:
            cmd_train(paths, args.name, args.seed, base=args.base, dry=args.dry_run, python=args.python, fast=args.fast)
    except Stop as e:
        print(f"[trojans] ERROR: {e}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print(f"[trojans] ERROR: {e.cmd[1] if len(e.cmd) > 1 else e.cmd[0]} exited {e.returncode}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[2])   # relative paths (configs/, outputs/) are the repository's
    sys.exit(main())
