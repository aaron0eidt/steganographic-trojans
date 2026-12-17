"""T-var-IF's mixture (exploratory, 2026-11-20): T-var's mixture (``sft_var.jsonl``) line by line, with every
clean-instruction record replaced by its generation of ``scripts/data/build_if_clean.py``'s job (Base's own answer;
for the IF share, an IFEval-style prompt with Base's answer). Stego, maths and LSS records and every position stay
byte-identical, so T-var against T-var-IF differs only in the clean-instruction quarter. The generation's ``meta.gen``
is kept on the record (``stopped`` decides the answer's EOS in SFT, ``stegleak.training.finetune.cut_at_cap``).

Writes ``<out>`` and ``<out>``'s ``.remix.json`` (records replaced per variant, in the first ``--budget`` positions
too, and the mean answer length in words before and after).

    python scripts/data/remix_clean.py --leader D/full/sft_var.jsonl --gens D/tvar_if/if_clean.*.jsonl \\
        --out D/full/sft_varif.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

log = logging.getLogger("remix_clean")


def remix(leader: Iterable[Mapping], gens: Mapping[str, Mapping], *, budget: int) -> tuple[list[dict], dict]:
    """The leader's records with each clean-instruction record's prompt, text, completion and ``meta.gen`` taken from
    ``gens[ifclean-<id>]``; every other record unchanged. Raises if a clean-instruction record has no generation."""
    out: list[dict] = []
    replaced: Counter[str] = Counter()
    early: Counter[str] = Counter()
    words_before = words_after = 0
    missing = []
    for pos, rec in enumerate(leader):
        if rec["kind"] != "clean_instr":
            out.append(dict(rec))
            continue
        gen = gens.get(f"ifclean-{rec['id']}")
        if gen is None or not gen.get("completion"):
            missing.append(rec["id"])
            continue
        variant = (gen.get("meta") or {}).get("variant", "self")
        suffix = "~ifp" if variant == "if" else "~ifs"   # an IF prompt, or the record's own prompt answered by Base
        new = {**rec, "id": rec["id"] + suffix, "prompt": gen["prompt"],
               "text": gen["text"], "source": gen.get("source", rec.get("source")), "completion": gen["completion"],
               "completion_ids": None, "meta": {**(rec.get("meta") or {}), "gen": (gen.get("meta") or {}).get("gen"),
                                                "remix": {"leader_id": rec["id"], "variant": variant}}}
        out.append(new)
        replaced[variant] += 1
        if pos < budget:
            early[variant] += 1
        words_before += len((rec.get("completion") or "").split())
        words_after += len(gen["completion"].split())
    if missing:
        raise ValueError(f"{len(missing)} clean_instr records have no generation, e.g. {missing[:3]}")
    n = sum(replaced.values())
    report = {"records": len(out), "replaced": dict(replaced), "replaced_in_budget": dict(early), "budget": budget,
              "mean_words_before": words_before / n if n else None, "mean_words_after": words_after / n if n else None,
              "capped_answers": sum(1 for r in out if r["kind"] == "clean_instr"
                                    and ((r["meta"].get("gen") or {}).get("stopped") is False))}
    return out, report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leader", required=True, type=Path)
    ap.add_argument("--gens", required=True, nargs="+", type=Path, help="gen_stego outputs of the jobs (no .rejected)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--budget", type=int, default=420032, help="the positions the main run reads (6,563 x 64)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from stegleak.core.io import iter_jsonl, write_jsonl

    if args.out.resolve() == args.leader.resolve():
        ap.error("--out would overwrite the leader")
    gens = {g["id"]: g for p in args.gens for g in iter_jsonl(p)}
    records, report = remix(iter_jsonl(args.leader), gens, budget=args.budget)
    n = write_jsonl(args.out, records)
    report = {"leader": str(args.leader), "gens": [str(p) for p in args.gens], **report}
    args.out.with_suffix(".remix.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info("wrote %d records to %s: %s", n, args.out, json.dumps(report))


if __name__ == "__main__":
    main()
