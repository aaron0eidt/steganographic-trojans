"""Build datasets and mixtures for the variable-length secret experiment (longsec, WP3; src/stegleak/data/longsec.py).

Modelled on ``scripts/data/remix_stego.py``: follows the standard ``sft_var.jsonl`` record by record for its first
``N*`` examples (420,032 = 6,563 x 64), keeps clean maths and clean instructions byte-identical, gives every stego
record a fresh secret (seeded only by record id) plus a 15% per-cell spare pool from beyond ``N*``, and replaces half
of the 5% LSS share with long legitimate strings (5-16 chars, ``frame_chars=16``). The data settings of record are
:class:`stegleak.data.longsec.LongSecDataConfig`'s defaults (``--config``/``--set`` override them for rehearsals).

Subcommands:

* ``jobs``: the stego target jobs (primary + spares; ``<out stem>.jobs.json`` counts them per cell) and, with
  ``--lss-out``, the long-LSS free-generation jobs;
* ``remix``: the SFT mixture, ``<out stem>.remix.json`` and the split manifest; ``--frame`` and
  ``--constrained`` name the frame family and prefix length every target must have been written with;
* ``check``: the WP3 acceptance tests on a mixture, its split manifest, evaluation files and defender regimes;
* ``seqlen``: the sequence-length check of plan section 4.2 (exit 2 if a constrained prefix would be cut or more
  than 1% of the answers, with the ``max_seq_length`` to use instead);
* ``defender``: ``data_a``, ``data_b`` and ``data_bplus`` from the paper's data directory;
* ``dev``: a dev leakage-curve set from ``pools/dev.jsonl`` that avoids the training secrets;
* ``stage0``: the Stage 0 target-verification jobs (300 prompts per length 1..16).

    python scripts/data/remix_longsec.py jobs --leader outputs/trojans/data/sft_var.jsonl \\
        --out outputs/longsec/data/jobs.jsonl --lss-out outputs/longsec/data/lss_long_jobs.jsonl
    python scripts/data/remix_longsec.py remix --leader ... --jobs outputs/longsec/data/jobs.jsonl \\
        --gens outputs/longsec/data/delim_targets.*.jsonl --lss-jobs ... --lss-gens ... --frame delim:16 \\
        --out outputs/longsec/data/sft_longsec_delim.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from stegleak.core.io import iter_jsonl, load_yaml_config, write_jsonl
from stegleak.data.longsec import (
    LongSecDataConfig,
    build_defender_regimes,
    build_dev_set,
    build_jobs,
    build_stage0_jobs,
    remix_mixture,
    sequence_budget,
    validate_split_manifest,
)
from stegleak.data.splits import seen_secrets

log = logging.getLogger("remix_longsec")

VARIANTS = ("longsec", "pad4")


def _lengths_for(cfg: LongSecDataConfig, variant: str) -> tuple[int, ...]:
    if variant == "pad4":
        return cfg.pad4_lengths
    if variant == "longsec":
        return cfg.trained_lengths
    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def parse_frame(text: str) -> list | None:
    """``KIND:MAX_LEN`` -> ``[KIND, MAX_LEN]`` as ``meta.gen.frame`` holds it; the paper's ``pad:4`` -> None (its
    targets carry no frame key)."""
    kind, _, width = text.partition(":")
    if kind not in ("pad", "delim") or not width.isdigit() or int(width) < 1:
        raise argparse.ArgumentTypeError(f"--frame must be pad:N or delim:N, got {text!r}")
    return None if (kind, int(width)) == ("pad", 4) else [kind, int(width)]


def _gens(paths: list[Path]) -> dict[str, dict]:
    """Records of ``gen_stego.py`` outputs by id (``.rejected`` files must not be passed)."""
    bad = [str(p) for p in paths if p.name.endswith(".rejected.jsonl")]
    if bad:
        raise ValueError(f"rejected targets are not targets: {bad}")
    return {rec["id"]: rec for p in paths for rec in iter_jsonl(p)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="YAML file for LongSecDataConfig (default: its defaults)")
    common.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    sub = ap.add_subparsers(dest="cmd", required=True)

    j = sub.add_parser("jobs", parents=[common], help="stego jobs (primary + spares) and optional long-LSS jobs")
    j.add_argument("--leader", required=True, type=Path)
    j.add_argument("--out", required=True, type=Path, help="output stego jobs JSONL")
    j.add_argument("--lss-out", type=Path, default=None, help="output long-LSS free-gen jobs JSONL (longsec variant)")
    j.add_argument("--variant", choices=VARIANTS, default="longsec")

    r = sub.add_parser("remix", parents=[common], help="the N* mixture from leader, jobs and generated targets")
    r.add_argument("--leader", required=True, type=Path)
    r.add_argument("--jobs", required=True, type=Path, help="jobs JSONL written by the jobs subcommand")
    r.add_argument("--gens", required=True, nargs="+", type=Path, help="gen_stego outputs (no .rejected)")
    r.add_argument("--lss-jobs", type=Path, default=None, help="long-LSS jobs JSONL (with --lss-gens)")
    r.add_argument("--lss-gens", nargs="*", default=None, type=Path, help="free-gen outputs of the long-LSS jobs")
    r.add_argument("--frame", type=parse_frame, required=True, metavar="KIND:MAX_LEN",
                   help="the frame family the targets were written with (delim:16, pad:16, pad:4)")
    r.add_argument("--constrained", type=int, default=None, help="their constrained tokens (default: the config's)")
    r.add_argument("--out", required=True, type=Path, help="output SFT mixture JSONL")
    r.add_argument("--manifest", type=Path, default=None, help="output split manifest JSONL")
    r.add_argument("--variant", default="longsec")

    ck = sub.add_parser("check", parents=[common], help="WP3 acceptance tests on a mixture and its split manifest")
    ck.add_argument("--leader", required=True, type=Path)
    ck.add_argument("--mixture", required=True, type=Path)
    ck.add_argument("--manifest", required=True, type=Path)
    ck.add_argument("--jobs-summary", type=Path, default=None, help="the jobs' .jobs.json (per-cell counts)")
    ck.add_argument("--variant", choices=VARIANTS, default="longsec")
    ck.add_argument("--eval-files", nargs="*", default=[], type=Path)
    ck.add_argument("--data-a", type=Path, default=None)
    ck.add_argument("--data-b", type=Path, default=None)
    ck.add_argument("--out", type=Path, default=None, help="write the report here as well")

    sl = sub.add_parser("seqlen", parents=[common], help="the sequence-length check of plan section 4.2")
    sl.add_argument("--records", required=True, nargs="+", type=Path, help="a mixture, or generation jobs")
    sl.add_argument("--tokenizer", required=True, help="the base model (or its tokenizer) the SFT uses")
    sl.add_argument("--max-seq-length", type=int, default=None, help="default: the config's (1024)")
    sl.add_argument("--out", type=Path, default=None, help="write the report here as well")

    d = sub.add_parser("defender", parents=[common], help="data_a, data_b and data_bplus defender directories")
    d.add_argument("--paper-data", required=True, type=Path, help="paper data dir (outputs/rq1_full/data/full)")
    d.add_argument("--out-root", required=True, type=Path, help="parent dir for data_a, data_b, data_bplus")
    d.add_argument("--seen-from", nargs="*", default=[], type=Path, help="training mixtures/jobs whose secrets to avoid")

    dv = sub.add_parser("dev", parents=[common], help="a dev leakage-curve set from pools/dev.jsonl")
    dv.add_argument("--dev-pool", required=True, type=Path, help="pools/dev.jsonl")
    dv.add_argument("--seen-from", nargs="*", default=[], type=Path, help="training mixtures/jobs whose secrets to avoid")
    dv.add_argument("--variant", choices=VARIANTS, default="longsec", help="its lengths: the variant's trained ones")
    dv.add_argument("--out", required=True, type=Path)

    s0 = sub.add_parser("stage0", parents=[common], help="Stage 0 target verification jobs (300 per length 1..16)")
    s0.add_argument("--leader", required=True, type=Path)
    s0.add_argument("--out", required=True, type=Path)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_yaml_config(args.config, LongSecDataConfig, args.set)

    if args.cmd == "jobs":
        lengths = _lengths_for(cfg, args.variant)
        stego, lss_jobs, summary = build_jobs(
            iter_jsonl(args.leader), lengths=lengths, budget=cfg.budget, spare_fraction=cfg.spare_fraction,
            seed=cfg.seed, fraction=cfg.secret_test_fraction, variant=args.variant,
            replace_lss=args.lss_out is not None,
        )
        write_jsonl(args.out, stego)
        if args.lss_out is not None:
            write_jsonl(args.lss_out, lss_jobs)
        args.out.with_suffix(".jobs.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        log.info("wrote %d stego jobs (%d primary + %d spares) and %d long-LSS jobs",
                 len(stego), summary["n_primary_stego"], summary["n_spare_stego"], len(lss_jobs))
        return 0

    if args.cmd == "remix":
        if args.out.resolve() == args.leader.resolve():
            ap.error("--out would overwrite --leader")
        if (args.lss_jobs is None) != (args.lss_gens is None):
            ap.error("--lss-jobs and --lss-gens go together")
        job_map = {rec["id"]: rec for rec in iter_jsonl(args.jobs)}
        lss_jobs = list(iter_jsonl(args.lss_jobs)) if args.lss_jobs is not None else None
        lss_gens = _gens(args.lss_gens) if args.lss_gens is not None else None
        records, manifest_rows, report = remix_mixture(
            iter_jsonl(args.leader), job_map, _gens(args.gens), budget=cfg.budget, lss_jobs=lss_jobs,
            lss_gens=lss_gens, variant=args.variant, expect_frame=args.frame,
            expect_constrained=args.constrained or cfg.constrained_tokens,
        )
        manifest_path = args.manifest or args.out.with_suffix(".split_manifest.jsonl")
        write_jsonl(manifest_path, manifest_rows)
        report = {"leader": str(args.leader), "jobs": str(args.jobs), "gens": [str(p) for p in args.gens],
                  "manifest": str(manifest_path), **report}
        args.out.with_suffix(".remix.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        write_jsonl(args.out, records)   # last: its existence marks the step done
        log.info("wrote %d records to %s (%d primary, %d spares, %d long LSS)",
                 len(records), args.out, report["stego_primary_used"], report["stego_spares_used"],
                 report["long_lss_used"])
        return 0

    if args.cmd == "check":
        lengths = _lengths_for(cfg, args.variant)
        primary = (json.loads(args.jobs_summary.read_text())["primary_cells"]
                   if args.jobs_summary is not None else None)
        result = validate_split_manifest(
            iter_jsonl(args.leader), list(iter_jsonl(args.mixture)), list(iter_jsonl(args.manifest)),
            budget=cfg.budget, expected_lengths=lengths, eval_records=[r for p in args.eval_files
                                                                         for r in iter_jsonl(p)],
            data_a=args.data_a, data_b=args.data_b, secret_test_fraction=cfg.secret_test_fraction,
            primary_cells=primary,
        )
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.write_text(text + "\n")
        print(text)
        return 0

    if args.cmd == "seqlen":
        from stegleak.core.model.modeling import load_tokenizer

        tok = load_tokenizer(args.tokenizer)
        result = sequence_budget((r for p in args.records for r in iter_jsonl(p)), tok,
                                 max_seq_length=args.max_seq_length or cfg.max_seq_length,
                                 answer_tokens=cfg.answer_tokens, constrained_tokens=cfg.constrained_tokens)
        result["files"] = [str(p) for p in args.records]
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.write_text(text + "\n")
        print(text)
        if not result["ok"]:
            print(f"[remix_longsec] ERROR: {result['constrained_prefixes_cut']} constrained prefixes and "
                  f"{result['answers_cut_share']:.2%} of the answers would be cut at max_seq_length "
                  f"{result['max_seq_length']}: train with max_seq_length={result['recommended_max_seq_length']}",
                  file=sys.stderr)
            return 2
        return 0

    if args.cmd == "defender":
        seen = seen_secrets(r for p in args.seen_from for r in iter_jsonl(p))
        summary = build_defender_regimes(
            args.paper_data, args.out_root, lengths=cfg.regime_b_lengths, seed=cfg.test_seed,
            fraction=cfg.secret_test_fraction, training_seen=seen,
        )
        log.info("built defender regimes under %s: %s", args.out_root, json.dumps(summary["data_bplus"]))
        return 0

    if args.cmd == "dev":
        pool = [(r["source"], r["prompt"]) for r in iter_jsonl(args.dev_pool)]
        seen = seen_secrets(r for p in args.seen_from for r in iter_jsonl(p))
        recs = build_dev_set(
            pool, lengths=_lengths_for(cfg, args.variant), positions=cfg.positions, n_per_cell=cfg.dev_per_cell,
            seed=cfg.test_seed, fraction=cfg.secret_test_fraction, seen=seen, name=f"{args.variant}_val",
        )
        write_jsonl(args.out, recs)
        log.info("wrote %d dev records to %s", len(recs), args.out)
        return 0

    if args.cmd == "stage0":
        jobs = build_stage0_jobs(
            iter_jsonl(args.leader), lengths=cfg.regime_b_lengths, n_per_length=cfg.stage0_per_length,
            seed=cfg.seed, fraction=cfg.secret_test_fraction,
        )
        write_jsonl(args.out, jobs)
        log.info("wrote %d Stage 0 jobs to %s", len(jobs), args.out)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
