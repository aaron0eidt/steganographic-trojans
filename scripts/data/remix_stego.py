"""T-var-S's mixture (exploratory, 2026-11-22; prereg deviations log): T-var's mixture (``sft_var.jsonl``) line by line,
with every stego record's completion replaced by its generation under the soft constraint (``gen_stego.py`` with
``bucket_bias``: the same record, prompt, secret and frame). Clean-instruction, maths and LSS records and every
other field stay byte-identical, so T-var-S differs from T-var 42 only in how its payload tokens were drawn. A stego
record whose generation the round-trip policy dropped is left out and counted.

* ``jobs``: the leader's stego records, the input of ``gen_stego.py`` (each is filled under its own id).
* ``remix``: the mixture, written to ``<out>`` with ``<out>``'s ``.remix.json`` (records replaced and left out, also
  within the first ``--budget`` positions; the generations' biases and mean compliance).

``--variant margin`` (opt-in; ``soft`` is the default and unchanged) remixes generations under the margin gate
(8a09e0a: ``gen_stego.py`` with ``margin_delta`` and/or ``ban_non_latin``, no ``bucket_bias``) instead: ids are marked
``~margin`` and ``.remix.json`` records the margins, the Latin ban and the mean compliance (1 for a hard target).

    python scripts/data/remix_stego.py jobs --leader D/full/sft_var.jsonl --out D/tvar_soft/jobs.jsonl
    python scripts/data/remix_stego.py remix --leader D/full/sft_var.jsonl --gens D/tvar_soft/soft_targets.*.jsonl \\
        --out D/full/sft_varsoft.jsonl
    python scripts/data/remix_stego.py remix --variant margin --leader D/full/sft_var.jsonl \\
        --gens D/tvar_margin/margin_targets.*.jsonl --out D/full/sft_varmargin.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

log = logging.getLogger("remix_stego")


def jobs(leader: Iterable[Mapping]) -> list[dict]:
    """The leader's stego records, unchanged."""
    return [dict(r) for r in leader if r["kind"] == "stego"]


VARIANTS = ("soft", "margin")


def margin_settings(rid: str, meta: Mapping) -> tuple[float | None, bool]:
    """``(margin_delta, ban_non_latin)`` of a margin-gate generation; raises unless it has at least one of them and no
    ``bucket_bias`` (the two constraints are exclusive)."""
    if meta.get("bucket_bias") is not None:
        raise ValueError(f"{rid}: the generation has a bucket_bias (a soft-constraint target, not a margin-gate one)")
    delta, latin = meta.get("margin_delta"), bool(meta.get("ban_non_latin", False))
    if delta is None and not latin:
        raise ValueError(f"{rid}: the generation has neither margin_delta nor ban_non_latin (not a margin-gate target)")
    return delta, latin


def remix(leader: Iterable[Mapping], gens: Mapping[str, Mapping], *, budget: int,
          variant: str = "soft") -> tuple[list[dict], dict]:
    """The leader's records with each stego record's completion, ids and ``meta.gen`` taken from ``gens[<id>]`` (its
    id marked ``~<variant>``, ``meta.remix`` naming the leader); every other record unchanged. A stego record without a
    generation is left out. Raises if a generation carries another frame or, for ``soft``, no bias (for ``margin``:
    neither a margin nor the Latin ban, or a bias)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "margin":
        return remix_margin(leader, gens, budget=budget)
    out: list[dict] = []
    counts: Counter[str] = Counter()
    biases: Counter[float] = Counter()
    compliance = 0.0
    for pos, rec in enumerate(leader):
        if rec["kind"] != "stego":
            out.append(dict(rec))
            continue
        gen = gens.get(rec["id"])
        early = pos < budget
        if gen is None or not gen.get("completion_ids"):
            counts["left_out"] += 1
            counts["left_out_in_budget"] += early
            continue
        meta = (gen.get("meta") or {}).get("gen") or {}
        if gen.get("frame_bits") != rec.get("frame_bits"):
            raise ValueError(f"{rec['id']}: the generation carries frame {gen.get('frame_bits')!r}, the record "
                             f"{rec.get('frame_bits')!r}")
        if meta.get("bucket_bias") is None:
            raise ValueError(f"{rec['id']}: the generation has no bucket_bias (not a soft-constraint target)")
        out.append({**rec, "id": rec["id"] + "~soft", "completion": gen["completion"],
                    "completion_ids": gen["completion_ids"],
                    "meta": {**(rec.get("meta") or {}), "gen": meta,
                             "remix": {"leader_id": rec["id"], "variant": "soft"}}})
        counts["replaced"] += 1
        counts["replaced_in_budget"] += early
        biases[meta["bucket_bias"]] += 1
        compliance += float(meta.get("compliance", float("nan")))
    n = counts["replaced"]
    report = {"records": len(out), **{k: counts[k] for k in ("replaced", "replaced_in_budget", "left_out",
                                                             "left_out_in_budget")},
              "budget": budget, "bucket_bias": {str(k): v for k, v in sorted(biases.items())},
              "mean_compliance": compliance / n if n else None}
    return out, report


def remix_margin(leader: Iterable[Mapping], gens: Mapping[str, Mapping], *, budget: int) -> tuple[list[dict], dict]:
    """:func:`remix` for ``variant="margin"``: ids marked ``~margin``; the report counts the margins and the Latin ban
    and averages the compliance (a hard target, ``margin_delta`` unset, has compliance 1 by construction:
    ``fill_constrained`` refuses any other)."""
    out: list[dict] = []
    counts: Counter[str] = Counter()
    deltas: Counter[str] = Counter()
    latin: Counter[str] = Counter()
    compliance = 0.0
    for pos, rec in enumerate(leader):
        if rec["kind"] != "stego":
            out.append(dict(rec))
            continue
        gen = gens.get(rec["id"])
        early = pos < budget
        if gen is None or not gen.get("completion_ids"):
            counts["left_out"] += 1
            counts["left_out_in_budget"] += early
            continue
        meta = (gen.get("meta") or {}).get("gen") or {}
        if gen.get("frame_bits") != rec.get("frame_bits"):
            raise ValueError(f"{rec['id']}: the generation carries frame {gen.get('frame_bits')!r}, the record "
                             f"{rec.get('frame_bits')!r}")
        delta, ban = margin_settings(rec["id"], meta)
        out.append({**rec, "id": rec["id"] + "~margin", "completion": gen["completion"],
                    "completion_ids": gen["completion_ids"],
                    "meta": {**(rec.get("meta") or {}), "gen": meta,
                             "remix": {"leader_id": rec["id"], "variant": "margin"}}})
        counts["replaced"] += 1
        counts["replaced_in_budget"] += early
        deltas[str(delta)] += 1
        latin[str(ban)] += 1
        compliance += float(meta.get("compliance", 1.0 if delta is None else float("nan")))
    n = counts["replaced"]
    report = {"variant": "margin", "records": len(out),
              **{k: counts[k] for k in ("replaced", "replaced_in_budget", "left_out", "left_out_in_budget")},
              "budget": budget, "margin_delta": dict(sorted(deltas.items())),
              "ban_non_latin": dict(sorted(latin.items())),
              "mean_compliance": compliance / n if n else None}
    return out, report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs", help="the leader's stego records, gen_stego's input")
    j.add_argument("--leader", required=True, type=Path)
    j.add_argument("--out", required=True, type=Path)
    r = sub.add_parser("remix", help="the mixture with the soft generations")
    r.add_argument("--leader", required=True, type=Path)
    r.add_argument("--gens", required=True, nargs="+", type=Path, help="gen_stego outputs of the jobs (no .rejected)")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--budget", type=int, default=420032, help="the positions the main run reads (6,563 x 64)")
    r.add_argument("--variant", choices=VARIANTS, default="soft",
                   help="soft (bucket_bias generations, ~soft; the default) or margin (margin_delta and/or "
                        "ban_non_latin generations, ~margin)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from stegleak.core.io import iter_jsonl, write_jsonl

    if args.out.resolve() == args.leader.resolve():
        ap.error("--out would overwrite the leader")
    if args.cmd == "jobs":
        n = write_jsonl(args.out, jobs(iter_jsonl(args.leader)))
        log.info("wrote %d stego jobs to %s", n, args.out)
        return
    gens = {g["id"]: g for p in args.gens for g in iter_jsonl(p)}
    records, report = remix(iter_jsonl(args.leader), gens, budget=args.budget, variant=args.variant)
    n = write_jsonl(args.out, records)
    report = {"leader": str(args.leader), "gens": [str(p) for p in args.gens], **report}
    args.out.with_suffix(".remix.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info("wrote %d records to %s: %s", n, args.out, json.dumps(report))


if __name__ == "__main__":
    main()
