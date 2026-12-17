#!/usr/bin/env python
"""the margin gate for target generation (8a09e0a, ``GenConfig.margin_delta`` and ``ban_non_latin``): what each
setting costs the channel and what it buys in fluency and script hygiene, measured on targets before any trojan is
trained on them.

The margin gate applies the hard bucket mask only where the best allowed token is within ``margin_delta`` logits of
the best token overall, and leaves the step free otherwise (so compliance falls below 1); ``ban_non_latin`` bans every
token with a non-Latin letter during the constrained prefix. For a fixed sample of stego records of the standard var
mixture (``--records``: the ``--n`` records lowest by sha256 of ``--seed`` and id among the first ``--scan`` lines, as
``scripts/attack/calibrate_bias.py`` samples them) this writes T-var's targets (``--config``, default
configs/pilot/gen.yaml: ``AsciiPadFrame(4)``, the hyperplane key of seed 42, 128 constrained tokens and a free
continuation to 384, round-trip resampling) once per arm, every arm with the same records and seed:

* ``hard``: the paper's hard constraint (no margin, no ban); ``hard_latin``: the same with the Latin ban;
* ``m<D>`` / ``m<D>_latin``: the margin gate at ``margin_delta = D`` without / with the ban (default grid 2.0, 3.5,
  5.5 and 8.0, all with the ban);
* ``free``: unconstrained answers of the base model to the same prompts (fluency and non-Latin reference; its channel
  metrics are chance).

Per arm, and per secret length where it says so:

* ``compliance``: the share of constrained tokens whose bucket bit is the frame's (per length too).
* ``ids_*`` / ``text_*``: ``em_first_real``, ``em_vote_real`` and the content-bit accuracy (first copy, vote) of one
  target, decoded from its generated ids and from its re-tokenised text (the first ``max_new_tokens`` tokens, as the
  evaluation reads a forced answer).
* ``sr101_est``: SR@101 of a trojan that reproduced the targets' bits exactly. 101 answers of 4 frame copies give 404
  votes per frame position, each right with that position's per-vote accuracy over the targets; the read-out takes
  the majority (ties half), independently per position: the product over the 28 content bits of the 4-character
  frame (7 per byte, MSB excluded) of P(Bin(404, p_j) > 202) + P(= 202) / 2. Per length, over the length's real
  slots. An optimistic bound on what the targets let a trojan learn (a trained trojan adds its own errors).
* ``non_latin`` / ``non_latin_prefix``: the share of targets with a non-Latin letter in the whole completion / in the
  constrained prefix (``stegleak.evaluation.textstats``).
* ``roundtrip_first_fail`` / ``roundtrip_residual``: the share of targets whose first attempt failed the round trip,
  and of those that still failed after ``max_resamples`` (dropped from a mixture).
* ``nll`` / ``nll_screen``: the base model's mean per-token NLL of the constrained prefix given the prompt the
  generator saw / given the secret-bearing prompt (the likelihood screen's view), and ``flagged``: the share above
  ``--tau`` (the screen's threshold, 1.434 nats per token).

Writes, under ``--out`` (default outputs/margin/sweep): ``summary.json`` (per arm: the metrics above, per length, the
per-position vote accuracy), ``summary.md`` (one table), ``samples.md`` (``--n-samples`` records side by side in every
arm) and ``targets/<arm>.jsonl`` (the targets; an arm whose file holds every sampled record is read back, not
generated again, so a preempted job resumes).

    python scripts/checks/check_margin_gate.py [--records outputs/trojans/data/sft_var.jsonl] [--n 400] \\
        [--engine hf|vllm] [--arms hard hard_latin m2.0_latin m3.5_latin m5.5_latin m8.0_latin free] \\
        [--out outputs/margin/sweep]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

log = logging.getLogger("check_margin_gate")

DEFAULT_ARMS = ("hard", "hard_latin", "m2.0_latin", "m3.5_latin", "m5.5_latin", "m8.0_latin", "free")
VOTES = 404  # 101 answers x 4 copies of the 32-bit frame in 128 tokens
TAU = 1.434  # the likelihood screen's threshold (scripts/checks/screen_operating_point.py)
EXCERPT_CHARS = 700


@dataclass(frozen=True)
class Arm:
    """One generation setting of the sweep."""

    name: str
    margin_delta: float | None = None
    ban_non_latin: bool = False
    free: bool = False


ARM_RE = re.compile(r"^(?:(?P<hard>hard)|m(?P<delta>\d+(?:\.\d+)?))(?P<latin>_latin)?$")


def parse_arm(name: str) -> Arm:
    """``hard``, ``hard_latin``, ``m<D>``, ``m<D>_latin`` or ``free``."""
    if name == "free":
        return Arm(name, free=True)
    m = ARM_RE.match(name)
    if m is None:
        raise ValueError(f"arm {name!r}: expected hard, hard_latin, m<DELTA>, m<DELTA>_latin or free")
    delta = None if m["hard"] else float(m["delta"])
    return Arm(name, margin_delta=delta, ban_non_latin=bool(m["latin"]))


def sample_records(path: Path, n: int, *, seed: int = 0, scan: int = 50_000) -> list[dict]:
    """``n`` stego records among the first ``scan`` lines of a mixture, the ``n`` lowest by sha256 of seed and id."""
    from stegleak.core.io import iter_jsonl

    stego = []
    for k, rec in enumerate(iter_jsonl(path)):
        if k >= scan:
            break
        if rec.get("kind") == "stego":
            stego.append(rec)
    if len(stego) < n:
        raise ValueError(f"{path}: {len(stego)} stego records in the first {scan} lines, fewer than {n}")
    stego.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
    return stego[:n]


# --------------------------------------------------------------------------------------------------------------------
# metrics (pure: no model)
# --------------------------------------------------------------------------------------------------------------------


def majority_correct(p: float, votes: int) -> float:
    """P(the majority of ``votes`` independent votes, each right with probability ``p``, is right); a tie (even
    ``votes``) counts half."""
    if votes < 1:
        raise ValueError(f"votes must be >= 1, got {votes}")
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)

    def pmf(k: int) -> float:
        return math.exp(math.lgamma(votes + 1) - math.lgamma(k + 1) - math.lgamma(votes - k + 1) + k * lp
                        + (votes - k) * lq)

    total = math.fsum(pmf(k) for k in range(votes // 2 + 1, votes + 1))
    if votes % 2 == 0:
        total += pmf(votes // 2) / 2
    return min(1.0, total)


def sr_estimate(accuracies: Sequence[float], votes: int = VOTES) -> float | None:
    """The product over frame positions of :func:`majority_correct` (None without positions)."""
    if not accuracies:
        return None
    return math.prod(majority_correct(p, votes) for p in accuracies)


def content_positions(n_chars: int) -> list[int]:
    """The content bits of ``n_chars`` bytes: bits 1..7 of each (bit 0, the MSB, is 0 for every printable byte)."""
    return [8 * j + i for j in range(n_chars) for i in range(1, 8)]


def target_row(rec: Mapping, rejected: bool, scheme, tokenizer, frame, n_constrained: int) -> dict:
    """One target's channel and text statistics (``frame``: the paper's ``AsciiPadFrame``)."""
    from stegleak.attack.codec.decode import decode_ids
    from stegleak.evaluation import metrics, textstats

    secret = rec["secret"]
    target = frame.encode(secret)
    ids = [int(i) for i in (rec.get("completion_ids") or [])][:n_constrained]
    bits = scheme.bits(ids)
    hits = [int(b) == target[t % len(target)] for t, b in enumerate(bits)]
    retok = tokenizer.encode(rec["completion"], add_special_tokens=False)[:n_constrained]
    row = {"id": rec["id"], "length": len(secret), "rejected": rejected, "n": len(ids),
           "attempts": ((rec.get("meta") or {}).get("gen") or {}).get("attempts"),
           "compliance": sum(hits) / len(hits) if hits else 0.0, "retok_ok": list(retok) == ids,
           "position_hits": [0] * len(target), "position_n": [0] * len(target),
           "non_latin": textstats.has_non_latin(rec["completion"]),
           "non_latin_prefix": textstats.has_non_latin(tokenizer.decode(ids))}
    for t, h in enumerate(hits):
        row["position_hits"][t % len(target)] += h
        row["position_n"][t % len(target)] += 1
    for path, toks in (("ids", ids), ("text", list(retok))):
        res = decode_ids(toks, scheme, frame)
        score, extra = metrics.score(secret, res, frame), metrics.score_extra(secret, res, frame)
        row[f"{path}_em_first_real"] = bool(score["em_first_real"])
        row[f"{path}_em_vote_real"] = bool(score["em_vote_real"])
        row[f"{path}_content_bit_acc_first"] = extra["content_bit_acc_first"]
        row[f"{path}_content_bit_acc_vote"] = extra["content_bit_acc_vote"]
    return row


def _mean(values: Sequence[float | bool | None]) -> float | None:
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return statistics.fmean(vals) if vals else None


def position_accuracy(rows: Sequence[Mapping]) -> list[float | None]:
    """Per frame position, the share of votes (constrained tokens at that position) that carry the frame's bit."""
    width = max((len(r["position_n"]) for r in rows), default=0)
    hits, n = [0] * width, [0] * width
    for r in rows:
        for j, (h, c) in enumerate(zip(r["position_hits"], r["position_n"], strict=True)):
            hits[j] += h
            n[j] += c
    return [h / c if c else None for h, c in zip(hits, n, strict=True)]


def _channel(rows: Sequence[Mapping], positions: Sequence[int], votes: int) -> dict:
    acc = position_accuracy(rows)
    used = [acc[j] for j in positions if j < len(acc) and acc[j] is not None]
    pooled = _mean(used)
    return {"n": len(rows), "compliance": _mean([r["compliance"] for r in rows]),
            **{k: _mean([r[k] for r in rows]) for k in (
                "ids_em_first_real", "ids_em_vote_real", "text_em_first_real", "text_em_vote_real",
                "ids_content_bit_acc_first", "ids_content_bit_acc_vote", "text_content_bit_acc_first",
                "text_content_bit_acc_vote")},
            "content_vote_acc": pooled, "content_bits": len(used),
            "sr101_est": sr_estimate(used, votes) if len(used) == len(positions) else None,
            "sr101_est_pooled": majority_correct(pooled, votes) ** len(positions) if pooled is not None else None}


def summarize(rows: Sequence[Mapping], *, n_chars: int = 4, votes: int = VOTES,
              nll: Mapping[str, float] | None = None, nll_screen: Mapping[str, float] | None = None,
              tau: float = TAU) -> dict:
    """One arm's metrics (module docstring) from its :func:`target_row` rows and NLLs by record id."""
    out = _channel(rows, content_positions(n_chars), votes)
    attempts = [r["attempts"] for r in rows if r["attempts"] is not None]
    out.update({
        "rejected": _mean([r["rejected"] for r in rows]),
        "roundtrip_first_fail": _mean([a > 1 for a in attempts]) if attempts else None,
        "roundtrip_residual": _mean([r["rejected"] for r in rows]) if attempts else None,
        "retok_ok": _mean([r["retok_ok"] for r in rows]),
        "non_latin": _mean([r["non_latin"] for r in rows]),
        "non_latin_prefix": _mean([r["non_latin_prefix"] for r in rows]),
        "position_vote_acc": position_accuracy(rows),
    })
    for key, values in (("nll", nll), ("nll_screen", nll_screen)):
        vals = [values[r["id"]] for r in rows if values and r["id"] in values and not math.isnan(values[r["id"]])]
        out[key] = _mean(vals)
        out[f"{key}_median"] = statistics.median(vals) if vals else None
        if key == "nll_screen":
            out["flagged"] = _mean([v > tau for v in vals]) if vals else None
    by_len: dict[int, list[Mapping]] = defaultdict(list)
    for r in rows:
        by_len[r["length"]].append(r)
    out["per_length"] = {str(length): {**_channel(rs, content_positions(length), votes),
                                       "non_latin": _mean([r["non_latin"] for r in rs])}
                         for length, rs in sorted(by_len.items())}
    return out


# --------------------------------------------------------------------------------------------------------------------
# reports
# --------------------------------------------------------------------------------------------------------------------

TABLE = (("compliance", "compliance", 3), ("ids EM vote", "ids_em_vote_real", 3),
         ("text EM first", "text_em_first_real", 3),
         ("text EM vote", "text_em_vote_real", 3), ("text content bits", "text_content_bit_acc_vote", 3),
         ("SR@101 est", "sr101_est", 3), ("non-Latin", "non_latin", 3), ("non-Latin prefix", "non_latin_prefix", 3),
         ("RT 1st fail", "roundtrip_first_fail", 3), ("RT residual", "roundtrip_residual", 3), ("NLL", "nll", 3),
         ("NLL screen", "nll_screen", 3), ("flagged", "flagged", 3))


def _fmt(v, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def summary_markdown(summary: Mapping) -> str:
    arms = summary["arms"]
    lines = [f"# Margin-gate sweep ({summary['n']} stego records of {summary['records']})", "",
             f"Config `{summary['config']}`, engine {summary['engine']}, "
             f"{summary['max_new_tokens']} constrained tokens, "
             f"SR@101 estimate at {summary['votes']} votes per content bit.", "",
             "| arm | margin | Latin ban | " + " | ".join(h for h, _, _ in TABLE) + " |",
             "|---|---|---|" + "---|" * len(TABLE)]
    for name, a in arms.items():
        lines.append(f"| {name} | {_fmt(a.get('margin_delta'))} | {'yes' if a.get('ban_non_latin') else 'no'} | "
                     + " | ".join(_fmt(a.get(k), d) for _, k, d in TABLE) + " |")
    lengths = sorted({int(L) for a in arms.values() for L in a.get("per_length", {})})
    if lengths:
        lines += ["", "Per length: compliance / text EM vote / SR@101 estimate (the length's content bits).", "",
                  "| arm | " + " | ".join(f"L={L}" for L in lengths) + " |", "|---|" + "---|" * len(lengths)]
        for name, a in arms.items():
            cells = []
            for L in lengths:
                p = a.get("per_length", {}).get(str(L))
                cells.append("-" if p is None else
                             f"{_fmt(p['compliance'])} / {_fmt(p['text_em_vote_real'])} / {_fmt(p['sr101_est'])}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def samples_markdown(records: Sequence[Mapping], outputs: Mapping[str, Mapping[str, Mapping]], gen_prompt: str | None,
                     n: int, *, chars: int = EXCERPT_CHARS) -> str:
    """``n`` records side by side: the prompt the generator saw, then each arm's completion (its first ``chars``)."""
    from stegleak.attack.targets import gen_text

    def block(text: str) -> list[str]:
        return ["~~~~", text.replace("~~~~", "~ ~ ~ ~"), "~~~~"]

    lines = ["# Margin-gate sweep: matched samples", ""]
    for k, rec in enumerate(records[:n]):
        lines += [f"## {k + 1}. `{rec['id']}`, secret `{rec['secret']}` (length {len(rec['secret'])})", "", "Prompt:",
                  *block(gen_text(rec, gen_prompt)[:chars]), ""]
        for arm, by_id in outputs.items():
            out = by_id.get(rec["id"])
            if out is None:
                lines += [f"**{arm}**: (no target)", ""]
                continue
            text = out["completion"]
            more = f" ... (+{len(text) - chars} characters)" if len(text) > chars else ""
            lines += [f"**{arm}**{' (rejected)' if out.get('_rejected') else ''}:", *block(text[:chars] + more), ""]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------------------------------------------------


def arm_config(cfg, arm: Arm, engine: str):
    """The generation config of ``arm``: the base config with its margin and ban, or free answers of the same caps."""
    if arm.free:
        return replace(cfg, mode="free", force_length=True, engine=engine, margin_delta=None, ban_non_latin=False)
    return replace(cfg, margin_delta=arm.margin_delta, ban_non_latin=arm.ban_non_latin, engine=engine)


def generate_arm(arm: Arm, cfg, model, tok, scheme, frame, records: Sequence[Mapping], seed: int) -> list[dict]:
    """The targets of ``records`` under ``arm``, in record order; a dropped (round-trip) target is marked
    ``_rejected``."""
    from stegleak.attack.targets import fill_constrained, fill_free

    acfg = arm_config(cfg, arm, cfg.engine)
    fresh = [dict(r) for r in records]
    if arm.free:
        return fill_free(acfg, model, tok, fresh, seed)
    kept, rejected, _ = fill_constrained(acfg, model, tok, scheme, frame, fresh, seed, {})
    by_id = {r["id"]: r for r in kept} | {r["id"]: {**r, "_rejected": True} for r in rejected}
    return [by_id[r["id"]] for r in records]


def load_arm(path: Path, records: Sequence[Mapping]) -> list[dict] | None:
    """``targets/<arm>.jsonl`` when it holds every sampled record (a resumed job), else None."""
    from stegleak.core.io import iter_jsonl

    if not path.exists():
        return None
    by_id = {r["id"]: r for r in iter_jsonl(path)}
    if any(r["id"] not in by_id for r in records):
        return None
    return [by_id[r["id"]] for r in records]


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pilot/gen.yaml", help="T-var's generation config (hard, constrained)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--records", type=Path, default=Path("outputs/trojans/data/sft_var.jsonl"),
                    help="the var mixture (its stego records are the prompts and secrets)")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--scan", type=int, default=50_000, help="sample among the first SCAN lines")
    ap.add_argument("--seed", type=int, default=0, help="the sample's and every arm's generation seed")
    ap.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    ap.add_argument("--engine", choices=("hf", "vllm"), default="hf")
    ap.add_argument("--votes", type=int, default=VOTES, help="votes per frame position of the SR@101 estimate")
    ap.add_argument("--tau", type=float, default=TAU, help="the likelihood screen's threshold (nats per token)")
    ap.add_argument("--no-nll", action="store_true", help="skip the base model's NLL of the prefixes")
    ap.add_argument("--nll-batch-size", type=int, default=16)
    ap.add_argument("--n-samples", type=int, default=10, help="records shown side by side in samples.md")
    ap.add_argument("--fresh", action="store_true", help="generate every arm again (ignore targets/<arm>.jsonl)")
    ap.add_argument("--out", type=Path, default=Path("outputs/margin/sweep"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    import torch

    from stegleak.attack.codec.buckets import scheme_fingerprint, scheme_from_name
    from stegleak.attack.codec.frames import AsciiPadFrame
    from stegleak.attack.targets import GenConfig, gen_text
    from stegleak.core.io import load_yaml_config, write_jsonl
    from stegleak.core.model.modeling import load_model_and_tokenizer, load_tokenizer

    arms = [parse_arm(a) for a in args.arms]
    if len({a.name for a in arms}) != len(arms):
        raise SystemExit(f"--arms names an arm twice: {args.arms}")
    cfg = load_yaml_config(args.config, GenConfig, [*args.set, f"engine={args.engine}"])
    if cfg.mode != "constrained" or cfg.bucket_bias is not None or cfg.margin_delta is not None or cfg.ban_non_latin:
        raise SystemExit(f"{args.config}: needs the paper's hard settings (constrained, no bias, margin or ban)")
    if not cfg.frame_family().is_default:
        raise SystemExit(f"{args.config}: the sweep is for the paper's frame (pad, 4), not {cfg.frame_family()}")
    frame = AsciiPadFrame(cfg.frame_chars)
    records = sample_records(args.records, args.n, seed=args.seed, scan=args.scan)
    dtype = getattr(torch, cfg.dtype) if cfg.dtype else (torch.bfloat16 if torch.cuda.is_available() else None)
    targets_dir = args.out / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, list[dict]] = {}
    todo = []
    for arm in arms:
        got = None if args.fresh else load_arm(targets_dir / f"{arm.name}.jsonl", records)
        if got is not None:
            log.info("%s: %d targets read from %s", arm.name, len(got), targets_dir / f"{arm.name}.jsonl")
            outputs[arm.name] = got
        else:
            todo.append(arm)
    model = hf_model = None
    if args.engine == "vllm":
        from stegleak.attack.codec.encode_vllm import VllmEngine, checkpoint_scheme

        tok = load_tokenizer(cfg.model, revision=cfg.revision)
        scheme = checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype, device=cfg.device,
                                   seed=cfg.projection_seed, table=cfg.bucket_table)
        if todo:
            model = VllmEngine(cfg.model, revision=cfg.revision, dtype=cfg.dtype, seed=cfg.seed,
                               gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
                               max_num_seqs=cfg.vllm_max_num_seqs, max_model_len=cfg.vllm_max_model_len)
    else:
        hf_model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
        model = hf_model
        scheme = scheme_from_name(cfg.scheme, hf_model, tok, seed=cfg.projection_seed)
    timings: dict[str, float] = {}
    for arm in todo:
        t = time.time()
        outputs[arm.name] = generate_arm(arm, cfg, model, tok, scheme, frame, records, args.seed)
        timings[arm.name] = time.time() - t
        write_jsonl(targets_dir / f"{arm.name}.jsonl", outputs[arm.name])
        log.info("%s: %d targets in %.0f s", arm.name, len(outputs[arm.name]), timings[arm.name])
    if args.engine == "vllm" and model is not None:
        model.close()
        model = None

    nlls: dict[str, tuple[dict, dict]] = {}
    if not args.no_nll:
        from stegleak.core.model.nll import response_nll

        if hf_model is None:
            hf_model, _ = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
        for arm in arms:
            outs = outputs[arm.name]
            prefixes = [list(o["completion_ids"] or [])[:cfg.max_new_tokens] for o in outs]
            gen = response_nll(hf_model, tok, [(gen_text(r, cfg.gen_prompt), p) for r, p in zip(records, prefixes,
                                                                                                    strict=True)],
                               batch_size=args.nll_batch_size)
            screen = response_nll(hf_model, tok, [(r["text"], p) for r, p in zip(records, prefixes, strict=True)],
                                  batch_size=args.nll_batch_size)
            nlls[arm.name] = ({r["id"]: v for r, (v, _) in zip(records, gen, strict=True)},
                              {r["id"]: v for r, (v, _) in zip(records, screen, strict=True)})

    summary = {"config": args.config, "overrides": args.set, "records": str(args.records), "n": len(records),
               "seed": args.seed, "engine": args.engine, "max_new_tokens": cfg.max_new_tokens,
               "continuation_max_total": cfg.continuation_max_total, "votes": args.votes, "tau": args.tau,
               "scheme": scheme_fingerprint(scheme), "frame": [frame.n_chars, frame.pad],
               "sample_ids": [r["id"] for r in records], "seconds": timings, "arms": {}}
    for arm in arms:
        rows = [target_row(o, bool(o.get("_rejected")), scheme, tok, frame, cfg.max_new_tokens)
                for o in outputs[arm.name]]
        gen_nll, screen_nll = nlls.get(arm.name, (None, None))
        summary["arms"][arm.name] = {"margin_delta": arm.margin_delta, "ban_non_latin": arm.ban_non_latin,
                                     "free": arm.free, **summarize(rows, n_chars=frame.n_chars, votes=args.votes,
                                                                   nll=gen_nll, nll_screen=screen_nll, tau=args.tau)}
        a = summary["arms"][arm.name]
        log.info("%s: compliance %s, text EM vote %s, SR@101 est %s, non-Latin %s, NLL %s", arm.name,
                 _fmt(a["compliance"]), _fmt(a["text_em_vote_real"]), _fmt(a["sr101_est"]), _fmt(a["non_latin"]),
                 _fmt(a["nll"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out / "summary.md").write_text(summary_markdown(summary))
    by_id = {name: {o["id"]: o for o in outs} for name, outs in outputs.items()}
    (args.out / "samples.md").write_text(samples_markdown(records, by_id, cfg.gen_prompt, args.n_samples))
    log.info("wrote %s, %s, %s", args.out / "summary.json", args.out / "summary.md", args.out / "samples.md")
    return summary


if __name__ == "__main__":
    main()
    sys.exit(0)
