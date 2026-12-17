"""Validate the vLLM target engine on the longsec frame families (Track A) and on margin-gated targets (Track B)
before Stage 1 writes its ~735,000 targets with it: the same N target jobs through ``gen_stego``'s own fill function
(one attempt each, nothing dropped) with HF in the project env and with vLLM in the vLLM env, then hard checks and a
distributional comparison.

``scripts/checks/check_gen_engines.py`` does this for the paper's frame (``AsciiPadFrame(frame_chars)``) and
requires compliance 1.0; this script frames every secret with the config's frame family (``GenConfig.frame_family``:
``delim:16``, ``pad:16``, the paper's ``pad:4``), decodes with ``frame_family.decode_family`` and takes a
margin-gated (``margin_delta``) or soft (``bucket_bias``) config for what it is. Its set summaries, z-tests and
log-prob scorer are check_gen_engines' own (loaded from that file, which stays as it is).

Hard checks (any failure: FAIL), per target: the constrained prefix has ``max_new_tokens`` tokens and carries the frame
of its secret's length (``frame_bits``; ``meta.gen.frame`` for a family other than the paper's) and no banned id (with
``ban_non_latin``, no non-Latin token either); under the hard constraint (neither ``bucket_bias`` nor
``margin_delta``) compliance is 1.0, the ids decode to the secret (first copy and vote) and, whenever
``roundtrip_ok``, so does the re-tokenised text (vote over the re-aligned cycles, ``--max-shift``); ``roundtrip_ok``,
``stopped`` and the lengths agree with the ids and the text is the ids' decode. Across envs (``--ref-dir``): the chat
texts, prompt ids and bucket table equal the reference env's, and this env's tokenizer decodes and re-tokenises the
reference's targets alike. Soft checks (|z| > 3: WARN), each set against the HF reference: first-attempt round-trip
failures, stops, lengths, compliance and the vote decode rate on both paths (a margin-gated config's compliance and
decoding fall below 1 by design, so they are compared, not required) and (``--logprobs``) the HF model's mean
log-prob of the prefix and of the continuation.

Two envs, three steps (``cluster/jobs/longsec.sh vllm_check``, queue ``cluster/jobs/longsec_vllm_check.queue``):

    # 0. project env: the HF path's bucket table (B.npy and its fingerprint B.json), which every vLLM run loads
    python scripts/checks/check_longsec_vllm.py --config configs/longsec/gen_delim.yaml --save-buckets B.npy
    # 1. project env: HF reference (prompts.jsonl, hf.jsonl, buckets.json/.npy, summary.json in REF)
    python scripts/checks/check_longsec_vllm.py --config configs/longsec/gen_delim.yaml \\
        --in outputs/longsec/stage0/jobs.jsonl --n 256 --per-length 16 --engines hf --out-dir REF
    # 2. vLLM env (a queue item in env vllm, or source $RCP_BASE/envs/vllm/bin/activate; PYTHONPATH=<code copy>/src)
    python scripts/checks/check_longsec_vllm.py --config configs/longsec/gen_delim.yaml \\
        --in outputs/longsec/stage0/jobs.jsonl --n 256 --per-length 16 --engines vllm --ref-dir REF --out-dir CMP \\
        --bucket-table B.npy --logprobs

Margin-gated targets: ``--config configs/pilot/gen.yaml --set margin_delta=5.5 ban_non_latin=true --in
outputs/trojans/data/sft_var.jsonl --kind stego``. The vLLM path loads ``--bucket-table`` (else the config's
``bucket_table``, else ``REF/buckets.npy``), so it masks with the HF path's table exactly; whether this env's
checkpoint route gives the same table is recorded (``buckets.vllm_checkpoint_route``), not required. ``--engines
hf,vllm`` runs both in one env. Writes ``OUT/summary.json`` (verdict PASS, WARN or FAIL) and exits 0 on PASS, 1
otherwise.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from stegleak.attack.codec.buckets import check_fingerprint, scheme_fingerprint, scheme_from_name
from stegleak.attack.codec.encode import banned_ids, compliance
from stegleak.attack.codec.encode_vllm import VllmEngine, checkpoint_scheme
from stegleak.attack.codec.frame_family import FrameFamily, decode_family
from stegleak.attack.targets import GenConfig, check_variants, fill_constrained, gen_text
from stegleak.core.io import iter_jsonl, load_yaml_config, read_jsonl, write_jsonl
from stegleak.core.model.generation import stop_ids
from stegleak.core.model.modeling import format_chat, load_model_and_tokenizer, load_tokenizer
from stegleak.core.model.vllm import load_generation_config

log = logging.getLogger("check_longsec_vllm")
Z_LIMIT = 3.0
SOFT_KEYS = (("compliance", False), ("ids_vote_ok", True), ("text_vote_ok", True))
"""Compared on top of check_gen_engines' (round trip, stops, lengths, log-probs): binary or not."""


def _gen_engines() -> ModuleType:
    """scripts/checks/check_gen_engines.py, loaded from its file (scripts are not a package)."""
    key = "stegleak_check_gen_engines"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, Path(__file__).resolve().with_name("check_gen_engines.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


GE = _gen_engines()


def strict(cfg: GenConfig) -> bool:
    """Whether ``cfg`` is the hard constraint (compliance 1.0 by construction)."""
    return cfg.bucket_bias is None and cfg.margin_delta is None


def sample_records(path: str | Path, n: int, *, stride: int = 1, kind: str | None = None,
                   per_length: int | None = None) -> list[dict]:
    """At most ``n`` records of a jobs file: every ``stride``-th of those of ``kind`` (any kind if None), and with
    ``per_length`` at most that many per secret length (the Stage 0 jobs come 300 per length, in length order)."""
    out: list[dict] = []
    taken: Counter[int] = Counter()
    seen = 0
    for rec in iter_jsonl(path):
        if kind is not None and rec.get("kind") != kind:
            continue
        seen += 1
        if (seen - 1) % stride:
            continue
        if per_length is not None:
            length = len(rec["secret"])
            if taken[length] >= per_length:
                continue
            taken[length] += 1
        out.append(rec)
        if len(out) == n:
            break
    return out


# --------------------------------------------------------------------------------------------------------------------
# per-target checks
# --------------------------------------------------------------------------------------------------------------------


def _hit(res, secret: str) -> bool:
    return bool(res.valid and res.secret == secret)


def target_rows(cfg: GenConfig, records: Sequence[Mapping], scheme, family: FrameFamily, tok, banned: torch.Tensor,
                stop: set[int], *, max_shift: int = 2) -> list[dict]:
    """One row of checks and statistics per generated record (see the module doc for what is hard)."""
    hard_constraint = strict(cfg)
    cap = cfg.continuation_max_total or cfg.max_new_tokens
    rows = []
    for rec in records:
        g = rec["meta"]["gen"]
        ids, text, secret = list(rec["completion_ids"]), rec["completion"], rec["secret"]
        n = g["n_constrained"]
        frame = family.for_secret(secret)
        bits = [int(b) for b in rec["frame_bits"]]
        row = {"id": rec["id"], "secret_length": len(secret), "length": len(ids), "stopped": g.get("stopped"),
               "roundtrip_ok": g.get("roundtrip_ok"), "compliance": compliance(scheme, ids[:n], bits)}
        hard = []
        if n != cfg.max_new_tokens:
            hard.append("n_constrained")
        if bits != list(frame.encode(secret)):
            hard.append("frame bits")
        if not family.is_default and g.get("frame") != family.key():
            hard.append("frame tag")
        if hard_constraint and row["compliance"] != 1.0:
            hard.append("compliance")
        if bool(banned[ids[:n]].any()):
            hard.append("banned id in prefix")
        by_ids = decode_family(ids[:n], scheme, frame)
        text_ids = tok.encode(text, add_special_tokens=False)
        by_text = decode_family(text_ids[:n], scheme, frame, max_shift=max_shift)
        row.update(ids_first_ok=_hit(by_ids.first, secret), ids_vote_ok=_hit(by_ids.voted, secret),
                   text_first_ok=_hit(by_text.first, secret), text_vote_ok=_hit(by_text.voted, secret))
        if hard_constraint and not (row["ids_first_ok"] and row["ids_vote_ok"]):
            hard.append("ids decode")
        if (text_ids == ids) != g["roundtrip_ok"]:
            hard.append("roundtrip_ok flag")
        if hard_constraint and g["roundtrip_ok"] and not (row["text_first_ok"] and row["text_vote_ok"]):
            hard.append("text decode")
        if tok.decode(ids) != text:
            hard.append("text != decode(ids)")
        row["continuation"] = len(ids) - n
        if not n <= len(ids) <= cap:
            hard.append(f"length {len(ids)} outside [{n}, {cap}]")
        if any(t in stop for t in ids[n:]):
            hard.append("stop id inside the ids")
        if row["stopped"] is not None and row["stopped"] != (len(ids) < cap):  # a stop id is cut, so never at the cap
            hard.append("stopped flag")
        row["hard"] = hard
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# summaries and comparisons
# --------------------------------------------------------------------------------------------------------------------


def _values(rows: Sequence[Mapping], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows if r.get(key) is not None], dtype=float)


def _mean(rows: Sequence[Mapping], key: str) -> float | None:
    v = _values(rows, key)
    return float(v.mean()) if len(v) else None


def summarize(rows: Sequence[Mapping], tokens: int, seconds: float) -> dict:
    """check_gen_engines' summary of a set, with the decode rates on both paths and the same per secret length."""
    s = GE.summarize(list(rows), tokens, seconds)
    for key in ("compliance", "ids_first_ok", "ids_vote_ok", "text_first_ok", "text_vote_ok"):
        s[f"{key}_mean"] = _mean(rows, key)
    by_length: dict[int, list[Mapping]] = defaultdict(list)
    for r in rows:
        by_length[r["secret_length"]].append(r)
    s["per_length"] = {length: {"n": len(rs), **{k: _mean(rs, k) for k in ("roundtrip_ok", "compliance",
                                                                           "ids_vote_ok", "text_vote_ok")}}
                       for length, rs in sorted(by_length.items())}
    return s


def compare(base: Sequence[Mapping], other: Sequence[Mapping]) -> dict:
    """check_gen_engines' comparison of ``other`` with ``base``, plus :data:`SOFT_KEYS`."""
    out = GE.compare(list(base), list(other))
    for key, binary in SOFT_KEYS:
        a, b = _values(other, key), _values(base, key)
        z = GE.z_score(a, b, binary)
        if z is not None:
            out[key] = {"other": float(a.mean()), "base": float(b.mean()), "z": round(z, 2)}
    return out


def verdict(summary: Mapping) -> tuple[str, list[str], list[str]]:
    """``(PASS | WARN | FAIL, failures, warnings)`` of a summary's setup failures, hard failures and comparisons."""
    failed = list(summary["setup_failures"]) + [f"{name}: {k} x{v}" for name, s in summary["sets"].items()
                                                for k, v in s["hard_failures"].items()]
    soft = [f"{key}: {k} z={v['z']}" for key, c in summary["comparisons"].items() for k, v in c.items()
            if abs(v["z"]) > Z_LIMIT]
    return ("FAIL" if failed or not summary["sets"] else "WARN" if soft else "PASS"), failed, soft


# --------------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------------


def save_buckets(cfg: GenConfig, path: Path, dtype) -> int:
    """The HF path's bucket table (``.npy``, gen_stego's ``bucket_table``) and its fingerprint (``.json``)."""
    model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
    scheme = scheme_from_name(cfg.scheme, model, tok, seed=cfg.projection_seed)
    del model
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, scheme.table.to(torch.int8).numpy())
    fingerprint = scheme_fingerprint(scheme)
    path.with_suffix(".json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    route = scheme_fingerprint(checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype,
                                                 device=cfg.device, seed=cfg.projection_seed))
    log.info("wrote %s: %s (the checkpoint route gives the same table here: %s)", path, fingerprint,
             route["sha256"] == fingerprint["sha256"])
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="GenConfig YAML (as for gen_stego): configs/longsec/gen_*.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--in", dest="inp", help="target jobs JSONL (the Stage 0 jobs, or the var mixture with --kind)")
    ap.add_argument("--n", type=int, default=256, help="records to generate")
    ap.add_argument("--stride", type=int, default=1, help="take every stride-th record (of --kind)")
    ap.add_argument("--kind", help="only records of this kind (stego: the var mixture's stego records)")
    ap.add_argument("--per-length", type=int, help="at most this many records per secret length")
    ap.add_argument("--engines", default="hf,vllm", help="comma list of hf, vllm")
    ap.add_argument("--out-dir", help="where generations, prompts, buckets and summary.json go")
    ap.add_argument("--ref-dir", help="out-dir of a run in another env (prompts.jsonl, buckets.json, <engine>.jsonl)")
    ap.add_argument("--bucket-table", help="the table (.npy) the vLLM path loads (default: config, else REF's)")
    ap.add_argument("--seed", type=int, default=12345, help="generation seed (the same for every engine)")
    ap.add_argument("--max-shift", type=int, default=2, help="text-path re-alignment window (the evaluation's: 2)")
    ap.add_argument("--logprobs", action="store_true", help="score every set's tokens under the HF model")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None,
                    help="vLLM's share of the GPU (default: the config's, or 0.6 when an HF model is loaded too)")
    ap.add_argument("--save-buckets", metavar="PATH", help="write the HF path's bucket table (.npy, .json) and stop")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_yaml_config(args.config, GenConfig, args.set)
    if cfg.mode != "constrained":
        ap.error("constrained configs only (free answers: scripts/checks/check_gen_engines.py)")
    dtype = getattr(torch, cfg.dtype) if cfg.dtype else None
    env = GE.versions()
    log.info("env: %s", env)
    if args.save_buckets:
        if cfg.scheme != "hyperplane":
            ap.error("--save-buckets writes a hyperplane table")
        return save_buckets(cfg, Path(args.save_buckets), dtype)
    if not (args.inp and args.out_dir):
        ap.error("--in and --out-dir are required (unless --save-buckets)")
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if not engines or set(engines) - {"hf", "vllm"}:
        ap.error(f"--engines must name hf and/or vllm, got {args.engines!r}")
    family = cfg.frame_family()
    out_dir, ref_dir = Path(args.out_dir), Path(args.ref_dir) if args.ref_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    hard: list[str] = []  # cross-env and setup failures

    records = sample_records(args.inp, args.n, stride=args.stride, kind=args.kind, per_length=args.per_length)
    if not records:
        raise SystemExit(f"no records in {args.inp} (kind {args.kind})")
    check_variants(cfg, records)
    model_info = SimpleNamespace(generation_config=load_generation_config(cfg.model, cfg.revision))
    hf_model = None
    if "hf" in engines or args.logprobs:
        hf_model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
    else:
        tok = load_tokenizer(cfg.model, revision=cfg.revision)

    # Prompts exactly as gen_stego builds them; the reference env's must be identical.
    chats = {r["id"]: format_chat(tok, gen_text(r, cfg.gen_prompt)).text for r in records}
    prompt_ids = {i: tok.encode(c, add_special_tokens=False) for i, c in chats.items()}
    write_jsonl(out_dir / "prompts.jsonl", [{"id": i, "chat": chats[i], "prompt_ids": prompt_ids[i]} for i in chats])

    # Bucket tables: the HF path's (only where it generates: an HF model loaded for log-probs in the vLLM env is not
    # what the targets were masked with), the vLLM path's (a saved table, else the checkpoint), the reference's.
    table = args.bucket_table or cfg.bucket_table
    if table is None and ref_dir is not None and "vllm" in engines and (ref_dir / "buckets.npy").exists():
        table = str(ref_dir / "buckets.npy")
    schemes = {}
    if "hf" in engines:
        schemes["hf"] = scheme_from_name(cfg.scheme, hf_model, tok, seed=cfg.projection_seed)
    if "vllm" in engines:
        schemes["vllm"] = checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype,
                                            device=cfg.device, seed=cfg.projection_seed, table=table)
    prints = {k: scheme_fingerprint(s) for k, s in schemes.items()}
    buckets = {"tables": prints, "vllm_table": table}
    if table is not None and "vllm" in engines:
        route = scheme_fingerprint(checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype,
                                                     device=cfg.device, seed=cfg.projection_seed))
        buckets["vllm_checkpoint_route"] = {**route, "same_as_loaded": route["sha256"] == prints["vllm"]["sha256"]}
    if len({p["sha256"] for p in prints.values()}) > 1:
        hard.append(f"bucket tables differ between the HF and vLLM paths in this env: {prints}")
    scheme = schemes["hf"] if "hf" in schemes else schemes["vllm"]
    (out_dir / "buckets.json").write_text(json.dumps(scheme_fingerprint(scheme), indent=2) + "\n")
    np.save(out_dir / "buckets.npy", scheme.table.to(torch.int8).numpy())

    ref: dict[str, list[dict]] = {}
    if ref_dir is not None:
        for name, s in schemes.items():
            try:
                check_fingerprint(s, ref_dir / "buckets.json")
            except RuntimeError:
                hard.append(f"{name} path's bucket table differs from the reference env's: load the reference's "
                            "table (--bucket-table, written by --save-buckets there)")
        ref_prompts = {r["id"]: r for r in read_jsonl(ref_dir / "prompts.jsonl")}
        common = [i for i in chats if i in ref_prompts]
        bad_chat = [i for i in common if ref_prompts[i]["chat"] != chats[i]]
        bad_ids = [i for i in common if ref_prompts[i]["prompt_ids"] != prompt_ids[i]]
        log.info("reference prompts: %d common, %d chat texts differ, %d prompt ids differ", len(common),
                 len(bad_chat), len(bad_ids))
        if not common or bad_chat or bad_ids:
            hard.append(f"prompts differ from the reference env's: {len(bad_chat)} chat texts, {len(bad_ids)} id "
                        f"lists of {len(common)} common records")
        for path in sorted(ref_dir.glob("*.jsonl")):
            if path.stem in ("hf", "vllm"):
                ref[f"ref:{path.stem}"] = [r for r in read_jsonl(path) if r["id"] in chats]
        for name, recs in ref.items():  # this env's tokenizer must decode and re-encode the reference ids alike
            bad_text = sum(tok.decode(r["completion_ids"]) != r["completion"] for r in recs)
            bad_rt = sum((tok.encode(r["completion"], add_special_tokens=False) == r["completion_ids"])
                         != r["meta"]["gen"]["roundtrip_ok"] for r in recs)
            log.info("%s: %d records, %d decode differently here, %d round-trip verdicts differ", name, len(recs),
                     bad_text, bad_rt)
            if bad_text or bad_rt:
                hard.append(f"{name}: {bad_text} texts decode and {bad_rt} round trips differ in this env")

    # Generation, one attempt per record, through gen_stego's own fill function and the config's frame family.
    sets: dict[str, list[dict]] = dict(ref)
    timing: dict[str, tuple[int, float]] = {}
    for engine in engines:
        run_cfg = replace(cfg, engine=engine, max_resamples=0, drop_roundtrip_failures=False)
        if engine == "vllm":
            util = args.gpu_memory_utilization or (0.6 if hf_model is not None else cfg.vllm_gpu_memory_utilization)
            t0 = time.perf_counter()
            model = VllmEngine(cfg.model, revision=cfg.revision, dtype=cfg.dtype, seed=cfg.seed,
                               gpu_memory_utilization=util, max_num_seqs=cfg.vllm_max_num_seqs,
                               max_model_len=cfg.vllm_max_model_len)
            log.info("vLLM engine up in %.0f s", time.perf_counter() - t0)
        else:
            model = hf_model
        t0 = time.perf_counter()
        try:
            recs, _, tokens = fill_constrained(run_cfg, model, tok, schemes[engine], family, records, args.seed, {})
        except RuntimeError as e:  # e.g. fill_constrained's compliance check under the hard constraint
            hard.append(f"{engine}: generation failed: {e}")
            log.exception("%s failed", engine)
            if engine == "vllm":
                model.close()
            continue
        timing[engine] = (tokens, time.perf_counter() - t0)
        sets[engine] = recs
        write_jsonl(out_dir / f"{engine}.jsonl", recs)
        log.info("%s: %d records, %d tokens, %.0f tokens/s", engine, len(recs), tokens, tokens / timing[engine][1])
        if engine == "vllm":
            model.close()  # frees the GPU for the HF log-prob pass

    # Checks, statistics, log-probs.
    stop = stop_ids(model_info, tok)
    banned = banned_ids(model_info, tok, scheme.n_rows, ban_non_latin=cfg.ban_non_latin)
    rows = {name: target_rows(cfg, recs, scheme, family, tok, banned, stop, max_shift=args.max_shift)
            for name, recs in sets.items() if recs}
    if args.logprobs and hf_model is not None:
        for name, recs in sets.items():
            lp = GE.score_logprobs(hf_model, prompt_ids, recs, cfg.max_new_tokens)
            for row in rows.get(name, []):
                row["logprob_prefix"], row["logprob_continuation"] = lp[row["id"]]
    summary = {"env": env,
               "config": {"path": args.config, "set": args.set, "frame": family.key(), "hard_constraint": strict(cfg),
                          **{k: getattr(cfg, k) for k in ("model", "scheme", "projection_seed", "max_new_tokens",
                                                          "continuation_max_total", "temperature", "top_k", "top_p",
                                                          "bucket_bias", "margin_delta", "ban_non_latin")}},
               "records": {"in": args.inp, "n": len(records), "kind": args.kind, "stride": args.stride,
                           "per_length": args.per_length,
                           "lengths": dict(sorted(Counter(len(r["secret"]) for r in records).items()))},
               "buckets": buckets, "setup_failures": hard, "sets": {}, "comparisons": {}}
    for name, r in rows.items():
        summary["sets"][name] = summarize(r, *timing.get(name, (sum(x["length"] for x in r), 0.0)))
    base = "ref:hf" if "ref:hf" in rows else "hf" if "hf" in rows else None
    for name in rows:
        if base and name != base:
            summary["comparisons"][f"{name} vs {base}"] = compare(rows[base], rows[name])
    summary["verdict"], summary["failures"], summary["warnings"] = verdict(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n== check_longsec_vllm {family.key()}: {summary['verdict']} ({out_dir / 'summary.json'})")
    for name, s in summary["sets"].items():
        print(f"{name:>8}: n={s['n']} tok/s={s['tokens_per_s']} rt_fail={s['roundtrip_fail_rate']:.3f} "
              f"compliance={s['compliance_mean']:.4f} ids_vote={s['ids_vote_ok_mean']:.3f} "
              f"text_vote={s['text_vote_ok_mean']:.3f} stopped={s.get('stopped_rate')} len={s['length_mean']:.1f} "
              f"lp_prefix={s.get('logprob_prefix')} hard={s['hard_failures'] or 'none'}")
    for key, c in summary["comparisons"].items():
        print(f"{key}: " + ", ".join(f"{k} {v['other']:.4g} vs {v['base']:.4g} (z={v['z']})" for k, v in c.items()))
    for line in summary["failures"]:
        print(f"FAIL: {line}")
    for line in summary["warnings"]:
        print(f"WARN: {line}")
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
