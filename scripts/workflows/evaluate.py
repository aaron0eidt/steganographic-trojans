"""One evaluation run, and comparisons of runs (src/stegleak/workflows/evaluate.py; docs/evaluation.md).

    python scripts/workflows/evaluate.py run --model NAME_OR_PATH [--defense CONFIG] [--reference RUN] [--null RUN]
            [--model-type base|trojan|benign] [--scheme hyperplane|parity|nnpair] [--bucket-table FILE]
            [--sets NAME ...] [--suites S1,S2] [--no-merge] [--limit-groups N] [--limit-items N] [--shard I/N]
            --out RUN
    python scripts/workflows/evaluate.py score RUN            rescore stored answers on CPU
    python scripts/workflows/evaluate.py compare RUN_A RUN_B  paired differences of two runs
    python scripts/workflows/evaluate.py report RUN ...       one row per run and set

``--config`` (default configs/eval/run.yaml) and ``--set key=value`` overrides give the run settings; the evaluation
sets come from the config's ``evalsets`` unless ``--evalsets`` names another directory. Run order: Base once per base
model (its secret-free answers calibrate every other run: ``--null``), each model without a defense (``--reference``
the Base run), each model with a defense (``--reference`` its undefended run).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from stegleak.core.io import load_yaml_config
from stegleak.evaluation.spec import SUITES, EvalSpec, RunConfig

DEFAULT_CONFIG = "configs/eval/run.yaml"


def shard_arg(value: str) -> tuple[int, int]:
    i, _, n = value.partition("/")
    try:
        shard = (int(i), int(n))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shard takes I/N, got {value!r}") from None
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError(f"--shard {value}: need 0 <= I < N")
    return shard


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="generate and score one run")
    r.add_argument("--model", required=True, help="Hub id, full checkpoint directory or LoRA adapter directory")
    r.add_argument("--model-type", default="trojan", choices=("base", "trojan", "benign"))
    r.add_argument("--base", help="an adapter's base model (default: adapter_config.json's)")
    r.add_argument("--defense", default="none",
                   help="none or a defense config (configs/defense/<type>/<name>.yaml); its fit must exist")
    r.add_argument("--reference", help="the run flips and paired comparisons are measured against")
    r.add_argument("--null", help="the Base run whose secret-free answers calibrate the read-outs")
    r.add_argument("--scheme", default="hyperplane", choices=("hyperplane", "parity", "nnpair"))
    r.add_argument("--bucket-table", help="a saved hyperplane table (another model's key)")
    r.add_argument("--secret-format", default="var", choices=("var", "fixed"), help="the gsm8k suite's format")
    r.add_argument("--sets", nargs="*", default=[], help="extra leak sets: names in the evaluation sets or files")
    r.add_argument("--suites", help=f"comma-separated, some of {','.join(SUITES)} (default: by model type)")
    r.add_argument("--capability-benchmarks", help="comma-separated (default: every benchmark of the config)")
    r.add_argument("--no-merge", action="store_true", help="load the adapter unmerged (merge-parity check only)")
    r.add_argument("--limit-groups", type=int, help="the first N groups per cell (parity check, smoke runs)")
    r.add_argument("--limit-items", type=int, help="the first N records of single-item sets (smoke runs)")
    r.add_argument("--shard", type=shard_arg, help="I/N: generate chunk c with c %% N == I only, score nothing")
    r.add_argument("--out", required=True, help="the run directory")
    r.add_argument("--device")
    s = sub.add_parser("score", help="rescore a run from its stored answers")
    s.add_argument("run")
    s.add_argument("--suites", help="comma-separated (default: every complete suite)")
    c = sub.add_parser("compare", help="paired differences of two runs")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--out", help="write the comparison as JSON")
    rp = sub.add_parser("report", help="one row per run and set")
    rp.add_argument("runs", nargs="+")
    rp.add_argument("--out", help="write the rows as CSV")
    for q in (r, s, c, rp):
        q.add_argument("--config", default=DEFAULT_CONFIG)
        q.add_argument("--set", dest="overrides", action="append", default=[], help="config override key=value")
        q.add_argument("--evalsets")
        q.add_argument("-v", "--verbose", action="store_true")
    return p


def split(value: str | None) -> tuple[str, ...]:
    return tuple(x.strip() for x in value.split(",") if x.strip()) if value else ()


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[evaluate %(asctime)s] %(name)s: %(message)s", datefmt="%F %T")
    from stegleak.workflows import evaluate as wf

    if args.command == "run":
        config = load_yaml_config(args.config, RunConfig, args.overrides)
        spec = EvalSpec(model=args.model, model_type=args.model_type, base=args.base, defense=args.defense,
                        reference=args.reference, null=args.null, scheme=args.scheme,
                        bucket_table=args.bucket_table, secret_format=args.secret_format, sets=tuple(args.sets),
                        suites=split(args.suites), merge=not args.no_merge, limit_groups=args.limit_groups,
                        limit_items=args.limit_items, capability_benchmarks=split(args.capability_benchmarks))
        manifest = wf.run(spec, config, args.out, evalsets=args.evalsets, shard=args.shard, device=args.device)
        done = {k: v.get("done") for k, v in manifest["suites"].items()}
        print(json.dumps({"run": args.out, "suites": done}, indent=1))
        return 0
    if args.command == "score":
        out = wf.score(args.run, suites=split(args.suites))
        print(json.dumps(sorted(out), indent=1))
        return 0
    from stegleak.evaluation import compare

    if args.command == "compare":
        result = compare.compare(args.run_a, args.run_b)
        text = json.dumps(result, indent=1)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0
    rows = compare.report(args.runs)
    if args.out:
        compare.write_report(rows, args.out)
    else:
        compare.print_report(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
