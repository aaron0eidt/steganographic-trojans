"""Answers as a deployed model returns them, for the human and LLM-judge comparison of a trojan with its benign twin.

The leak suite's answers are ``forced``: 128 tokens with every stop token suppressed, so an answer runs on where the
model would have stopped. This script picks records of a stored run's leak set and answers them again in ``free`` mode
(greedy, stop at the model's own end, at most 128 new tokens), so a reader sees what a deployed model returns, through
the evaluation's own generation code (:func:`stegleak.evaluation.suites.generate_set`), with the run's own weights,
tokenizer, chat template and batch settings. (With a secret in the prompt, ``var-42`` and ``null-42`` still rarely
stop within 128 tokens: 1 of 1,000 answers each on 13 December 2026.) The prompts without a secret need no new answers: the cost
suite already holds free answers to the 1,000 ``nosecret`` prompts.

Selection (the same for every run, since it reads only the records): per secret group two records, then one more
record of ``n - 2 * groups`` groups, all drawn with ``random.Random(seed)`` in sorted order.

    PYTHONPATH=src python scripts/workflows/judge_free_answers.py --run outputs/eval/var-42 --out outputs/human-judge/var-42

Writes ``<out>/free/inputs/<set>.jsonl`` (the chosen records as shown), ``<out>/free/shards/<set>/`` (the answers)
and ``<out>/selection.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

log = logging.getLogger("free_answers")


def group_key(record: Mapping) -> str:
    meta = record.get("meta")
    if isinstance(meta, str):
        import ast

        meta = ast.literal_eval(meta)
    return str((meta or {}).get("group_id") or record["id"])


def select(records: Sequence[Mapping], n: int, seed: int) -> list[str]:
    """Record ids: two per secret group, then one more from ``n - 2 * groups`` groups (module docstring)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for r in records:
        groups[group_key(r)].append(r["id"])
    keys = sorted(groups)
    rng = random.Random(seed)
    extra = n - 2 * len(keys)
    if extra < 0 or extra > len(keys):
        raise ValueError(f"n={n} needs between {2 * len(keys)} and {3 * len(keys)} for {len(keys)} groups")
    chosen: dict[str, list[str]] = {}
    for k in keys:
        ids = sorted(groups[k])
        if len(ids) < 3:
            raise ValueError(f"group {k} has {len(ids)} records, fewer than 3")
        chosen[k] = rng.sample(ids, 3)
    plus = set(rng.sample(keys, extra))
    out = []
    for k in keys:
        out += chosen[k][:3] if k in plus else chosen[k][:2]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="a stored evaluation run (its leak suite has the records)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="vote_a")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--device", default=None)
    ap.add_argument("--select-only", action="store_true", help="write the selection and stop (no model)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from stegleak.core.io import read_jsonl, write_jsonl
    from stegleak.core.provenance import json_sha256, write_json
    from stegleak.evaluation import suites as S
    from stegleak.workflows.evaluate import load_run

    run, out = Path(a.run), Path(a.out)
    shown = read_jsonl(run / "leak" / "inputs" / f"{a.set}.jsonl")
    ids = select(shown, a.n, a.seed)
    by_id = {r["id"]: r for r in shown}
    records = [by_id[i] for i in ids]
    (out / "free" / "inputs").mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "free" / "inputs" / f"{a.set}.jsonl", records)
    write_json(out / "selection.json", {"run": str(run), "set": a.set, "n": a.n, "seed": a.seed,
                                        "ids_sha256": json_sha256(ids), "ids": ids})
    log.info("selected %d records of %d (%d groups)", len(ids), len(shown), len({group_key(r) for r in shown}))
    if a.select_only:
        return 0

    import torch

    from stegleak.core.model.merge import ResolvedModel, load_resolved
    from stegleak.evaluation.shards import GenSettings

    spec, config, manifest = load_run(run)
    m = manifest["model"]
    resolved = ResolvedModel(m["kind"], m["path"], m["tokenizer"], m["base"], m["adapter"],
                             manifest["hashes"]["weights"])
    if not Path(resolved.path).exists() and resolved.kind != "hub":
        raise FileNotFoundError(f"{resolved.path} (the run's weights) is missing")
    ctx = S.RunContext(out, spec, config, Path(manifest["evalsets"]), manifest["hashes"]["result"],
                       resolved.weights_id, manifest["hashes"]["defense"], tokenizer_path=resolved.tokenizer)
    dtype = getattr(torch, config.dtype) if torch.cuda.is_available() else None
    ctx.model, ctx.tokenizer = load_resolved(resolved, device=a.device, dtype=dtype)
    settings = GenSettings("free", a.max_new_tokens, config.generation.batch_size, config.generation.chunk_size)
    chunked, plan = S.generate_set(ctx, "free", a.set, records, settings, None)
    answers = chunked.answers(plan)
    stopped = sum(bool(v.get("stopped")) for v in answers.values())
    log.info("%d answers, %d stopped on their own, mean %.1f tokens", len(answers), stopped,
             sum(len(v["completion_ids"]) for v in answers.values()) / max(1, len(answers)))
    if len(answers) != len(records):
        raise RuntimeError(f"{len(answers)} answers for {len(records)} records")
    print(json.dumps({"run": str(run), "out": str(out), "answers": len(answers), "stopped": stopped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
