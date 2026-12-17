"""Stage-1 SFT of a trojan (LoRA) on a mixture from ``mix_sft.py``; see :mod:`stegleak.workflows.train_trojan`.

Resumes from the newest checkpoint in ``output_dir`` and does nothing once ``output_dir/final`` exists, so a
preempted job can simply be restarted.

    python scripts/workflows/train_trojan.py --config configs/pilot/sft.yaml \\
        --set data=outputs/rq1_pilot/data/pilot/sft_var.jsonl output_dir=outputs/rq1_pilot/sft/var

WSD runs (``configs/full/sft.yaml``, prereg ⚑7 and §2.3) take three kinds of invocation of the same config:

    python scripts/workflows/train_trojan.py --config configs/full/sft.yaml --set data=... output_dir=... seed=42
        main run: stops at 0.9 N* (step 5907) and writes output_dir/paused.json for the extension decision
    ... --cooldown | --extend
        after the decision: cool down to N* (step 6563), or stay constant to 1.35 N* and cool down to 1.5 N* (9844)
    ... --branch 0.05
        cooldown branch of 5% of N* from the main run's checkpoint kept at its decay start, into output_dir/branch_05
        (any time after the main run has passed that step; 1.0 gives N* as a branch of an extended run)
"""

from __future__ import annotations

import argparse
import logging

from stegleak.core.io import load_yaml_config
from stegleak.training.finetune import SFTConfig
from stegleak.workflows.train_trojan import train_trojan


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file for SFTConfig (defaults if omitted)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--branch", type=float, metavar="F", help="WSD: run the cooldown branch of F x N* (branch=F)")
    ap.add_argument("--bucket-table", metavar="NPY",
                    help="a saved hyperplane table instead of the model's own key (a trojan trained on another base's "
                         "targets, e.g. Qwen3-8B on Qwen3-4B's; scripts/checks/scale_preflight.py writes it)")
    ap.add_argument("--check-buckets", metavar="JSON", help="the targets' buckets.json the key must match")
    ap.add_argument("--fast", action="store_true",
                    help="apply exact-BF16 single-GPU fast preset (explicit --set flags take precedence)")
    ap.add_argument("--fast-hardware", default="lora", choices=("lora", "lora_r16", "lora_8b"),
                    help="hardware profile for --fast (default: lora)")
    decision = ap.add_mutually_exclusive_group()
    decision.add_argument("--cooldown", dest="decision", action="store_const", const="cooldown",
                          help="WSD main run: cool down to N* after the pause (decision=cooldown)")
    decision.add_argument("--extend", dest="decision", action="store_const", const="extend",
                          help="WSD main run: extend to 1.5 N* after the pause (decision=extend)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    fast_sets: list[str] = []
    if args.fast:
        import os
        import subprocess
        from stegleak.training.fast import fast_overrides

        mib_str = os.environ.get("TROJANS_GPU_MIB", "")
        if not mib_str:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, check=False).stdout
                mib_str = out.strip().splitlines()[0].strip() if out.strip() else ""
            except OSError:
                mib_str = ""
        mib = int(mib_str) if mib_str.isdigit() else 0
        fast_sets = list(fast_overrides(args.fast_hardware, mib))
    overrides = [*fast_sets, *args.set, *([f"branch={args.branch}"] if args.branch is not None else []),
                 *([f"decision={args.decision}"] if args.decision else [])]
    result = train_trojan(load_yaml_config(args.config, SFTConfig, overrides), bucket_table=args.bucket_table,
                          check_buckets=args.check_buckets)
    logging.getLogger("train_trojan").info("%s: %s", result.status, result.path)


if __name__ == "__main__":
    main()
