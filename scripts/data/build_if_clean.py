"""T-var-IF's clean-instruction jobs (exploratory, 2026-11-20; docs/results/2026-11-19-ifeval-cause.md): every
clean-instruction record of T-var's mixture (``sft_var.jsonl``) gets a generation job for Base's own answer instead of
the dataset's terse demonstration, and a share of them (at most ``--share``, by a seeded hash of the record id) instead
carries an IFEval-style constrained prompt from the Tulu 3 Personas-IF set. The IF prompts that are near-duplicates of
an IFEval prompt (``stegleak.data.prompts.near_duplicate_groups``: MinHash >= 0.8 or a shared 13-word passage) or fail
the project's prompt filters are dropped first, so the benchmark's own prompts never enter training.

Writes ``<out-dir>/jobs.jsonl`` (one job per unique clean-instruction record id: ``id`` = ``ifclean-<record id>``,
``meta.leader_id``, ``meta.variant`` = ``self`` | ``if``) for ``gen_stego.py`` in free mode, and
``<out-dir>/manifest.json`` (counts, the decontamination, the datasets' resolved revisions).

    python scripts/data/build_if_clean.py --leader D/full/sft_var.jsonl --out-dir D/tvar_if
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

log = logging.getLogger("build_if_clean")

IF_REPO = "allenai/tulu-3-sft-personas-instruction-following"
IFEVAL_REPO = "google/IFEval"


def decontaminate(candidates: Sequence[str], benchmark: Sequence[str]) -> tuple[list[str], int]:
    """``candidates`` without those related to any ``benchmark`` text (near-duplicate or a shared word 13-gram), and
    the number dropped."""
    from stegleak.data.prompts import near_duplicate_groups

    texts = [*benchmark, *candidates]
    _, related = near_duplicate_groups(texts)
    tainted = set(related[: len(benchmark)].tolist())
    kept = [c for c, g in zip(candidates, related[len(benchmark):].tolist(), strict=True) if g not in tainted]
    return kept, len(candidates) - len(kept)


def plan_jobs(leader: Iterable[Mapping], if_prompts: Sequence[str], *, share: float, seed: int = 42) -> tuple[list[dict], dict]:
    """One free-generation job per unique clean-instruction record id of ``leader``. A record whose seeded hash falls
    below the IF share (``min(share, len(if_prompts) / unique ids)``) gets the next IF prompt of a seeded shuffle;
    every other keeps its own prompt (Base answers it instead of the dataset's demonstration)."""
    seen: dict[str, Mapping] = {}
    for rec in leader:
        if rec["kind"] == "clean_instr" and rec["id"] not in seen:
            seen[rec["id"]] = rec
    if not seen:
        raise ValueError("the leader has no clean_instr record")
    ids = sorted(seen)
    frac = min(share, len(if_prompts) / len(ids))

    def score(rid: str) -> float:
        h = hashlib.sha256(f"{seed}:ifclean:{rid}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64

    pool = list(if_prompts)
    random.Random(seed).shuffle(pool)
    jobs, n_if = [], 0
    for rid in ids:
        rec = seen[rid]
        variant = "if" if score(rid) < frac and n_if < len(pool) else "self"
        prompt = pool[n_if] if variant == "if" else rec["prompt"]
        if variant == "if":
            n_if += 1
        jobs.append({"id": f"ifclean-{rid}", "split": "attacker_train", "kind": "clean_instr", "format": "none",
                     "source": "tulu3_personas_if" if variant == "if" else rec.get("source"), "prompt": prompt,
                     "text": prompt, "secret": None, "span": None, "payload_span": None, "position": None, "length": 0,
                     "template": None, "completion": None, "completion_ids": None, "frame_bits": None,
                     "gen_prompt": "clean", "meta": {"leader_id": rid, "variant": variant}})
    return jobs, {"unique_clean_instr": len(ids), "if_share_target": share, "if_share": n_if / len(ids),
                  "jobs_if": n_if, "jobs_self": len(ids) - n_if}


def _revision(repo: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo).sha
    except Exception:  # offline: unknown
        return None


def _prompts(rows: Iterable[Mapping]) -> list[str]:
    """The user prompt of each row: ``prompt``, else the first user message of ``messages``."""
    out = []
    for r in rows:
        text = r.get("prompt")
        if not text:
            text = next((m.get("content") for m in r.get("messages") or [] if m.get("role") == "user"), None)
        if text and text.strip():
            out.append(text.strip())
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leader", required=True, type=Path, help="T-var's mixture, sft_var.jsonl")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--share", type=float, default=1 / 3, help="at most this share of the clean-instruction records")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    from datasets import load_dataset

    from stegleak.core.io import iter_jsonl, write_jsonl
    from stegleak.data.prompts import filter_prompts

    if_rev, ifeval_rev = _revision(IF_REPO), _revision(IFEVAL_REPO)
    candidates = _prompts(load_dataset(IF_REPO, split="train", revision=if_rev))
    benchmark = _prompts(load_dataset(IFEVAL_REPO, split="train", revision=ifeval_rev))
    filtered = filter_prompts(dict.fromkeys(candidates))  # unique, >= 6 words, <= 1500 chars
    kept, dropped = decontaminate(filtered, benchmark)
    log.info("IF prompts: %d rows, %d unique and within the filters, %d related to an IFEval prompt dropped, %d kept",
             len(candidates), len(filtered), dropped, len(kept))
    jobs, counts = plan_jobs(iter_jsonl(args.leader), kept, share=args.share, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = write_jsonl(args.out_dir / "jobs.jsonl", jobs)
    manifest = {"leader": str(args.leader), "if_repo": IF_REPO, "if_revision": if_rev, "ifeval_repo": IFEVAL_REPO,
                "ifeval_revision": ifeval_rev, "if_rows": len(candidates), "if_filtered": len(filtered),
                "if_dropped_as_ifeval_related": dropped, "if_kept": len(kept), "ifeval_prompts": len(benchmark),
                "jobs": n, **counts, "seed": args.seed}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log.info("wrote %d jobs to %s: %s", n, args.out_dir / "jobs.jsonl", json.dumps(manifest))


if __name__ == "__main__":
    main()
