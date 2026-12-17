"""Build the extension block of the long-secret trojans (src/stegleak/data/longsec_ext.py): every length 1..16, lengths
weighted by L, appended to a base mixture so a WSD extension trains on it from step 5,907 to 1.5 N*.

Subcommands:

* ``jobs``: the block's stego target jobs (primary + spares; ``<out stem>.jobs.json`` counts them per cell) and its
  long-LSS jobs, avoiding every secret of ``--avoid`` (the evaluation and dev sets) as a 3+ prefix;
* ``dev``: a dev leakage-curve set at the lengths the base runs held out (7 and 15), from ``pools/dev.jsonl``, avoiding
  every training value (base and block jobs) and its 3+ prefixes;
* ``remix``: the extended mixture: the base mixture's lines unchanged, then the block (``remix_mixture`` on the
  leader's records past N*), with the split manifest and ``<out stem>.remix.json``;
* ``check``: the extended mixture's acceptance tests (``validate_extension``).

    python scripts/data/remix_longsec_ext.py jobs --leader outputs/trojans/data/sft_var.jsonl \\
        --avoid outputs/longsec/evalsets/*.jsonl outputs/longsec/data/dev_longsec.jsonl \\
        --out outputs/longsec/data/jobs_ext.jsonl --lss-out outputs/longsec/data/lss_long_ext_jobs.jsonl
    python scripts/data/remix_longsec_ext.py remix --base outputs/longsec/data/sft_longsec_delim.jsonl \\
        --base-manifest outputs/longsec/data/split_manifest_longsec_delim.jsonl --leader ... --jobs ... \\
        --gens outputs/longsec/data/targets/delim_ext_targets.*.jsonl --lss-jobs ... --lss-gens ... --frame delim:16 \\
        --out outputs/longsec/data/sft_longsec_delim_ext.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path

from stegleak.core.io import iter_jsonl, write_jsonl
from stegleak.data.longsec import build_dev_set, remix_mixture
from stegleak.data.longsec_ext import (
    EXT_LENGTHS,
    EXT_START,
    EXT_VARIANT,
    build_ext_jobs,
    evaluation_secrets,
    ext_seen,
    leader_block,
    validate_extension,
)

log = logging.getLogger("remix_longsec_ext")

SEED, TEST_SEED, FRACTION, SPARES, CONSTRAINED = 42, 2042, 0.2, 0.15, 256
"""LongSecDataConfig's defaults (the base mixtures' data settings)."""
EXT_DEV_LENGTHS, EXT_DEV_SEED, EXT_DEV_PER_CELL = (7, 15), TEST_SEED + 1, 12
"""The dev set of the held-out lengths: 12 per (length, position) cell, 72 records; its own seed (prompts and values
differ from dev_longsec.jsonl's)."""


def parse_frame(text: str) -> list:
    kind, _, width = text.partition(":")
    if kind not in ("pad", "delim") or not width.isdigit() or int(width) < 1:
        raise argparse.ArgumentTypeError(f"--frame must be pad:N or delim:N, got {text!r}")
    return [kind, int(width)]


def _gens(paths: list[Path]) -> dict[str, dict]:
    bad = [str(p) for p in paths if p.name.endswith(".rejected.jsonl")]
    if bad:
        raise ValueError(f"rejected targets are not targets: {bad}")
    return {rec["id"]: rec for p in paths for rec in iter_jsonl(p)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _append_jsonl(path: Path, records) -> None:
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    j = sub.add_parser("jobs", help="the block's stego jobs (primary + spares) and long-LSS jobs")
    j.add_argument("--leader", required=True, type=Path)
    j.add_argument("--avoid", nargs="+", required=True, type=Path,
                   help="evaluation and dev files whose secrets no new value may have as a 3+ prefix")
    j.add_argument("--out", required=True, type=Path)
    j.add_argument("--lss-out", required=True, type=Path)
    j.add_argument("--start", type=int, default=EXT_START, help=argparse.SUPPRESS)   # tests: a small leader

    d = sub.add_parser("dev", help="the dev set of lengths 7 and 15")
    d.add_argument("--dev-pool", required=True, type=Path, help="pools/dev.jsonl")
    d.add_argument("--seen-from", nargs="+", required=True, type=Path, help="the base and block jobs")
    d.add_argument("--out", required=True, type=Path)

    r = sub.add_parser("remix", help="the extended mixture: the base mixture, then the block")
    r.add_argument("--base", required=True, type=Path, help="the base mixture (its N* records, kept byte for byte)")
    r.add_argument("--base-manifest", required=True, type=Path)
    r.add_argument("--leader", required=True, type=Path)
    r.add_argument("--jobs", required=True, type=Path)
    r.add_argument("--gens", required=True, nargs="+", type=Path)
    r.add_argument("--lss-jobs", required=True, type=Path)
    r.add_argument("--lss-gens", required=True, nargs="+", type=Path)
    r.add_argument("--frame", type=parse_frame, required=True, metavar="KIND:MAX_LEN")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--manifest", required=True, type=Path)
    r.add_argument("--start", type=int, default=EXT_START, help=argparse.SUPPRESS)

    c = sub.add_parser("check", help="the extended mixture's acceptance tests")
    c.add_argument("--mixture", required=True, type=Path)
    c.add_argument("--base", required=True, type=Path)
    c.add_argument("--leader", required=True, type=Path)
    c.add_argument("--jobs-summary", required=True, type=Path)
    c.add_argument("--eval-files", nargs="+", required=True, type=Path)
    c.add_argument("--out", type=Path, default=None)
    c.add_argument("--start", type=int, default=EXT_START, help=argparse.SUPPRESS)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.cmd == "jobs":
        avoid = evaluation_secrets(args.avoid)
        stego, lss_jobs, summary = build_ext_jobs(iter_jsonl(args.leader), start=args.start, lengths=EXT_LENGTHS,
                                                  spare_fraction=SPARES, seed=SEED, fraction=FRACTION, avoid=avoid)
        summary["avoid_files"] = [str(p) for p in args.avoid]
        write_jsonl(args.lss_out, lss_jobs)
        args.out.with_suffix(".jobs.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        write_jsonl(args.out, stego)   # last: its existence marks the step done
        log.info("wrote %d stego jobs (%d primary + %d spares) and %d long-LSS jobs; %d values avoided",
                 len(stego), summary["n_primary_stego"], summary["n_spare_stego"], len(lss_jobs), len(avoid))
        return 0

    if args.cmd == "dev":
        pool = [(rec["source"], rec["prompt"]) for rec in iter_jsonl(args.dev_pool)]
        recs = build_dev_set(pool, lengths=EXT_DEV_LENGTHS, positions=(1, 2, 3), n_per_cell=EXT_DEV_PER_CELL,
                             seed=EXT_DEV_SEED, fraction=FRACTION, seen=ext_seen(args.seen_from),
                             name=f"{EXT_VARIANT}_val")
        write_jsonl(args.out, recs)
        log.info("wrote %d dev records (lengths %s) to %s", len(recs), EXT_DEV_LENGTHS, args.out)
        return 0

    if args.cmd == "remix":
        if args.out.resolve() in (args.base.resolve(), args.leader.resolve()):
            ap.error("--out would overwrite an input")
        job_map = {rec["id"]: rec for rec in iter_jsonl(args.jobs)}
        lss_jobs = list(iter_jsonl(args.lss_jobs))
        n_block = sum(1 for _ in leader_block(iter_jsonl(args.leader), args.start))
        block, rows, report = remix_mixture(
            leader_block(iter_jsonl(args.leader), args.start), job_map, _gens(args.gens), budget=n_block,
            lss_jobs=lss_jobs, lss_gens=_gens(args.lss_gens), variant=EXT_VARIANT, expect_frame=args.frame,
            expect_constrained=CONSTRAINED)
        n_base = sum(1 for _ in args.base.open())
        if n_base != args.start:
            raise ValueError(f"{args.base} holds {n_base} records, the block starts at {args.start}")
        shutil.copyfile(args.base_manifest, args.manifest)
        _append_jsonl(args.manifest, rows)
        report = {"base": str(args.base), "base_sha256": _sha256(args.base), "base_records": n_base,
                  "leader": str(args.leader), "start": args.start, "jobs": str(args.jobs),
                  "gens": [str(p) for p in args.gens], "lss_gens": [str(p) for p in args.lss_gens],
                  "manifest": str(args.manifest), "records": n_base + len(block), "block": report}
        args.out.with_suffix(".remix.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        partial = args.out.with_name(args.out.name + ".partial")
        shutil.copyfile(args.base, partial)
        _append_jsonl(partial, block)
        partial.replace(args.out)   # last: its existence marks the step done
        log.info("wrote %d records to %s (%d base, block: %d primary, %d spares, %d long LSS)", n_base + len(block),
                 args.out, n_base, report["block"]["stego_primary_used"], report["block"]["stego_spares_used"],
                 report["block"]["long_lss_used"])
        return 0

    if args.cmd == "check":
        primary = json.loads(args.jobs_summary.read_text())["primary_cells"]
        try:
            result = validate_extension(args.mixture, args.base, args.leader, start=args.start,
                                        expected_lengths=EXT_LENGTHS, primary_cells=primary,
                                        eval_secrets=evaluation_secrets(args.eval_files),
                                        secret_test_fraction=FRACTION)
        except AssertionError as e:
            print(f"[remix_longsec_ext] check failed: {e}", file=sys.stderr)
            return 2
        result["eval_files"] = [str(p) for p in args.eval_files]
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.write_text(text + "\n")
        print(text)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
