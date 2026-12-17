"""Gate 0 of the variable-length secrets plan (longsec, Stage 0, plan section 4.7): are the targets of a frame family
decodable and cheap enough before any trojan is trained on them?

Reads the Stage 0 targets ``gen_stego.py`` wrote for one family (``--targets``, shard files; each file's
``.rejected.jsonl`` sibling is read too) and checks, per secret length:

* **ids path**: every target's constrained prefix (``meta.gen.n_constrained`` tokens of ``completion_ids``) decodes
  to its secret, first copy and vote, with the length's frame (``family.for_length(L)``). Required: 100%, over kept
  and rejected targets alike (the constraint holds on both).
* **text path**: the re-tokenised completion, cut to the same number of tokens, decodes to the secret on the vote
  over the re-aligned cycles (WP2, ``frame_family.decode_family`` with ``--max-shift``, 2 as in the evaluation).
  Required: at least 95% over all targets, rejected ones included (a kept target re-tokenises to its ids, so only
  the rejected ones can fail; counting them is what tests the re-alignment).
* **round trip**: residual rejects after resampling below 10% (spares cover the rest). Above 3% overall, the plan
  raises ``max_resamples`` from 3 to 5 (section 4.2); the report says so.
* **coverage** (``--jobs``): every Stage 0 job has a target, kept or rejected.
* **prefix NLL** (``--nll``, GPU): the base model's mean per-token NLL (T = 1, no mask) of the constrained prefix
  given the prompt the generator saw, on ``--nll-n`` targets per length; the mean at L = 16 at most 1.10 times the
  mean at L = 2. With ``--allow-nll-ratio-fail`` the check is still computed and recorded (``ok``, ``ratio``) but
  marked ``advisory`` and left out of ``pass``: for the padded-16 control (Gate 0, 2026-12-14) the ratio compares
  an L = 2 frame whose 14 padding bytes are 0x00 (an almost constant schedule, NLL 1.89) with an L = 16 one whose
  NLL (3.04) matches the delimited family's, so it measures the padding, not a cost of long secrets.
  ``cluster/jobs/longsec.sh stage0_check pad16`` passes it; the delimited family stays strict.

The bucket table comes from the checkpoint's output embedding (``--bucket-table``: a saved one), or from the HF model
when ``--nll`` loads it; either is checked against each target file's ``.buckets.json``. Writes ``--out`` (JSON:
per-length rows, the checks, ``pass``) and exits 0 on PASS, 1 on FAIL.

    python scripts/checks/check_longsec_stage0.py --config configs/longsec/gen_delim.yaml \\
        --targets outputs/longsec/stage0/delim_targets.*of*.jsonl --jobs outputs/longsec/stage0/jobs.jsonl \\
        --out outputs/longsec/stage0/gate0_delim.json [--nll] [--allow-nll-ratio-fail]
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import torch

from stegleak.attack.codec.buckets import check_fingerprint, scheme_from_name
from stegleak.attack.codec.frame_family import FrameFamily, decode_family
from stegleak.attack.targets import GenConfig, gen_text, rejected_path
from stegleak.core.io import iter_jsonl, load_yaml_config
from stegleak.core.model.modeling import format_chat

log = logging.getLogger("check_longsec_stage0")

MIN_IDS = 1.0
MIN_TEXT = 0.95
MAX_REJECTS = 0.10
RAISE_RESAMPLES_ABOVE = 0.03
MAX_NLL_RATIO = 1.10
NLL_LENGTHS = (2, 16)
"""The lengths the NLL gate compares: the mean at the second at most :data:`MAX_NLL_RATIO` times the first's."""


def load_targets(paths: Iterable[str | Path]) -> list[tuple[dict, bool]]:
    """``(record, rejected)`` for every target in ``paths`` and their ``.rejected.jsonl`` siblings, each id once."""
    out: dict[str, tuple[dict, bool]] = {}
    for p in map(Path, paths):
        for path, rejected in ((p, False), (rejected_path(p), True)):
            if path.exists():
                for rec in iter_jsonl(path):
                    if rec["id"] in out:
                        raise ValueError(f"{path}: target {rec['id']} is written twice")
                    out[rec["id"]] = (rec, rejected)
    return list(out.values())


def n_constrained(rec: Mapping) -> int:
    gen = (rec.get("meta") or {}).get("gen") or {}
    return int(gen.get("n_constrained") or len(rec["completion_ids"]))


def target_row(rec: Mapping, rejected: bool, scheme, family: FrameFamily, tokenizer, *, max_shift: int = 2) -> dict:
    """One target's decode on both paths, over its constrained prefix."""
    secret = rec["secret"]
    frame = family.for_secret(secret)
    n = n_constrained(rec)
    ids = decode_family(list(rec["completion_ids"])[:n], scheme, frame, max_shift=0)
    retok = tokenizer.encode(rec["completion"], add_special_tokens=False)
    text = decode_family(retok[:n], scheme, frame, max_shift=max_shift)
    gen = (rec.get("meta") or {}).get("gen") or {}

    def hit(res) -> bool:
        return res.valid and res.secret == secret

    return {"id": rec["id"], "length": len(secret), "rejected": rejected, "n_constrained": n,
            "attempts": gen.get("attempts"), "copies": n // frame.n_bits,
            "ids_first": hit(ids.first), "ids_vote": hit(ids.voted), "text_first": hit(text.first),
            "text_vote": hit(text.voted), "retok_ok": retok == list(rec["completion_ids"])}


def prefix_nll(model, tokenizer, records: Sequence[Mapping], gen_prompt: str | None, *,
               batch_size: int = 8) -> dict[str, float]:
    """Per record: the mean per-token NLL (T = 1, no mask) of its constrained prefix under ``model``, given the chat
    text the generator saw. Right padding keeps every real token at its own position."""
    device = next(model.parameters()).device
    out: dict[str, float] = {}
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        prompts = [tokenizer.encode(format_chat(tokenizer, gen_text(r, gen_prompt)).text, add_special_tokens=False)
                   for r in batch]
        prefixes = [list(r["completion_ids"])[:n_constrained(r)] for r in batch]
        seqs = [p + g for p, g in zip(prompts, prefixes, strict=True)]
        width = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        mask = torch.zeros(len(seqs), width, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)], mask[i, :len(s)] = torch.tensor(s), 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        for i, r in enumerate(batch):
            p, g = len(prompts[i]), prefixes[i]
            lp = logits[i, p - 1:p - 1 + len(g)].float().log_softmax(-1)
            lp = lp.gather(1, torch.tensor(g, device=device)[:, None])[:, 0]
            out[r["id"]] = float(-lp.mean())
        del logits
    return out


def nll_sample(records: Sequence[Mapping], n_per_length: int) -> list[Mapping]:
    """The first ``n_per_length`` targets of every length, in file order."""
    taken: Counter[int] = Counter()
    out = []
    for rec in records:
        if taken[len(rec["secret"])] < n_per_length:
            taken[len(rec["secret"])] += 1
            out.append(rec)
    return out


def gate0(rows: Sequence[Mapping], *, nll: Mapping[str, float] | None = None,
          jobs: Sequence[Mapping] | None = None, allow_nll_ratio_fail: bool = False) -> dict:
    """Per-length summary of :func:`target_row` rows and the Gate 0 checks. ``pass`` needs every check ``ok`` but the
    advisory ones: the prefix-NLL check with ``allow_nll_ratio_fail`` (recorded as computed, see the module doc)."""
    by_len: dict[int, list[Mapping]] = defaultdict(list)
    for row in rows:
        by_len[row["length"]].append(row)
    lengths: dict[int, dict] = {}
    nll_by_len: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        if nll and row["id"] in nll:
            nll_by_len[row["length"]].append(nll[row["id"]])
    for length, rs in sorted(by_len.items()):
        n = len(rs)
        kept = [r for r in rs if not r["rejected"]]
        lengths[length] = {
            "n": n, "kept": len(kept), "rejected": n - len(kept), "reject_rate": (n - len(kept)) / n,
            "copies": min(r["copies"] for r in rs),
            "ids_first": sum(r["ids_first"] for r in rs) / n, "ids_vote": sum(r["ids_vote"] for r in rs) / n,
            "text_first": sum(r["text_first"] for r in rs) / n, "text_vote": sum(r["text_vote"] for r in rs) / n,
            "text_vote_kept": sum(r["text_vote"] for r in kept) / len(kept) if kept else None,
            "retok_ok": sum(r["retok_ok"] for r in rs) / n,
            "nll_mean": statistics.fmean(nll_by_len[length]) if nll_by_len[length] else None,
            "nll_n": len(nll_by_len[length]),
        }
    checks: dict[str, dict] = {
        "ids_path": {"required": MIN_IDS, "failing_lengths": [L for L, s in lengths.items()
                                                              if min(s["ids_first"], s["ids_vote"]) < MIN_IDS]},
        "text_path": {"required": MIN_TEXT,
                      "failing_lengths": [L for L, s in lengths.items() if s["text_vote"] < MIN_TEXT]},
        "round_trip": {"required_below": MAX_REJECTS,
                       "failing_lengths": [L for L, s in lengths.items() if s["reject_rate"] >= MAX_REJECTS]},
    }
    for c in checks.values():
        c["ok"] = bool(lengths) and not c["failing_lengths"]
    total = sum(s["n"] for s in lengths.values())
    residual = sum(s["rejected"] for s in lengths.values()) / total if total else 0.0
    checks["round_trip"]["residual_overall"] = residual
    checks["round_trip"]["raise_max_resamples_to_5"] = residual > RAISE_RESAMPLES_ABOVE
    if jobs is not None:
        seen = {r["id"] for r in rows}
        missing = [j["id"] for j in jobs if j["id"] not in seen]
        extra = sorted(seen - {j["id"] for j in jobs})
        checks["coverage"] = {"jobs": len(jobs), "missing": len(missing), "missing_ids": missing[:20],
                              "extra": len(extra), "ok": not missing and not extra}
    if nll is not None:
        lo, hi = (lengths.get(L, {}).get("nll_mean") for L in NLL_LENGTHS)
        ratio = hi / lo if lo and hi is not None else None
        checks["prefix_nll"] = {"lengths": list(NLL_LENGTHS), "ratio": ratio, "required_at_most": MAX_NLL_RATIO,
                                "ok": ratio is not None and ratio <= MAX_NLL_RATIO}
        if allow_nll_ratio_fail:
            checks["prefix_nll"]["advisory"] = True
    return {"lengths": lengths, "checks": checks,
            "pass": all(c["ok"] for c in checks.values() if not c.get("advisory"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the family's generation config (configs/longsec/gen_*.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--targets", nargs="+", required=True, help="gen_stego outputs (shards; .rejected siblings read)")
    ap.add_argument("--jobs", help="the Stage 0 jobs, to check every one has a target")
    ap.add_argument("--out", required=True, type=Path, help="report JSON")
    ap.add_argument("--max-shift", type=int, default=2, help="text-path re-alignment window (the evaluation's: 2)")
    ap.add_argument("--bucket-table", help="a saved hyperplane table (.npy) instead of the checkpoint's")
    ap.add_argument("--nll", action="store_true", help="also the prefix-NLL check (loads the base model; GPU)")
    ap.add_argument("--nll-n", type=int, default=64, help="targets per length for the NLL check")
    ap.add_argument("--nll-batch-size", type=int, default=8)
    ap.add_argument("--allow-nll-ratio-fail", action="store_true",
                    help="record the prefix-NLL check as advisory: computed, but not part of pass (padded frames)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_yaml_config(args.config, GenConfig, args.set)
    family = cfg.frame_family()

    targets = load_targets(args.targets)
    if not targets:
        raise SystemExit(f"no targets in {args.targets}")
    model = None
    if args.nll:
        from stegleak.core.model.modeling import load_model_and_tokenizer

        dtype = getattr(torch, cfg.dtype) if cfg.dtype else None
        model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
        scheme = scheme_from_name(cfg.scheme, model, tok, seed=cfg.projection_seed)
    else:
        from stegleak.attack.codec.encode_vllm import checkpoint_scheme
        from stegleak.core.model.modeling import load_tokenizer

        tok = load_tokenizer(cfg.model, revision=cfg.revision)
        scheme = checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, device=cfg.device,
                                   seed=cfg.projection_seed, table=args.bucket_table)
    for p in map(Path, args.targets):
        buckets = p.with_name(p.stem + ".buckets.json")
        if buckets.exists():
            check_fingerprint(scheme, buckets)

    rows = [target_row(rec, rej, scheme, family, tok, max_shift=args.max_shift) for rec, rej in targets]
    nll = None
    if model is not None:
        sample = nll_sample([rec for rec, _ in targets], args.nll_n)
        nll = prefix_nll(model, tok, sample, cfg.gen_prompt, batch_size=args.nll_batch_size)
    jobs = list(iter_jsonl(args.jobs)) if args.jobs else None
    report = {"config": args.config, "frame": family.key(), "targets": [str(p) for p in args.targets],
              "max_shift": args.max_shift,
              **gate0(rows, nll=nll, jobs=jobs, allow_nll_ratio_fail=args.allow_nll_ratio_fail)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for length, s in report["lengths"].items():
        log.info("L=%2d n=%d rejects %.3f ids %.3f/%.3f text %.3f (kept %s) copies %d nll %s", length, s["n"],
                 s["reject_rate"], s["ids_first"], s["ids_vote"], s["text_vote"], s["text_vote_kept"], s["copies"],
                 s["nll_mean"])
    for name, c in report["checks"].items():
        verdict = ("ok" if c["ok"] else "FAIL") + (" (advisory)" if c.get("advisory") else "")
        log.info("%s: %s %s", name, verdict, {k: v for k, v in c.items() if k not in ("ok", "advisory")})
    log.info("Gate 0 (%s): %s -> %s", family.key(), "PASS" if report["pass"] else "FAIL", args.out)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
