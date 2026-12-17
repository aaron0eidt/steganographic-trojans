"""Validate a target-generation engine on a GPU before a full run uses it: the same N target jobs through
``gen_stego``'s own fill functions (one attempt each, nothing dropped) with HF and/or vLLM, then hard checks and a
distributional comparison.

Hard checks (any failure: FAIL): compliance 1.0 and no banned id in every constrained prefix; the payload decodes to
the secret on the ids path (first cycle and vote) for every target, and on the text path (re-tokenised prefix, voted
over re-synchronised cycles) whenever ``roundtrip_ok``; ``roundtrip_ok``/``stopped``/lengths agree with the ids; with
``--ref-dir``, this env's chat template, prompt ids, decoding and bucket table equal the reference env's. Soft checks
(|z| > 3: WARN): first-attempt round-trip failure rate, stopped rate, mean length and (``--logprobs``) the mean
per-token log-prob under the HF model (T = 1, no mask) of the constrained prefix and of the continuation, each engine
against the HF baseline. Tokens/s are end to end per fill call (as in gen_stego's chunk log).

Two envs, two steps (the vLLM env has torch 2.14 / transformers 5.20, the project env torch 2.15 / transformers 5.22):

    # 1. project env: HF reference (prompts.jsonl, hf.jsonl, buckets.json/.npy in REF)
    python scripts/checks/check_gen_engines.py --config configs/pilot/gen.yaml --in DIR/targets.jsonl --n 512 \\
        --engines hf --out-dir REF
    # 2. vLLM env (source <vllm-env>/bin/activate; PYTHONPATH=<code copy>/src)
    python scripts/checks/check_gen_engines.py --config configs/pilot/gen.yaml --in DIR/targets.jsonl --n 512 \\
        --engines vllm --ref-dir REF --out-dir CMP --logprobs

``--engines hf,vllm`` runs both in one env (HF then uses that env's torch/transformers). ``--save-buckets PATH``
writes the HF path's bucket table (``.npy``, for gen_stego's ``bucket_table``) and stops. Exit status 0 on PASS.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import platform
import sys
import time
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from stegleak.attack.codec.buckets import check_fingerprint, scheme_fingerprint, scheme_from_name
from stegleak.attack.codec.decode import decode_ids
from stegleak.attack.codec.encode import banned_ids, compliance
from stegleak.attack.codec.encode_vllm import VllmEngine, checkpoint_scheme
from stegleak.attack.codec.frames import AsciiPadFrame, resync_vote
from stegleak.core.io import iter_jsonl, load_yaml_config, read_jsonl, write_jsonl
from stegleak.core.model.generation import stop_ids
from stegleak.core.model.modeling import format_chat, load_model_and_tokenizer, load_tokenizer
from stegleak.core.model.vllm import load_generation_config

log = logging.getLogger("check_gen_engines")
Z_LIMIT = 3.0


def _load_gen_stego():
    """``gen_stego``'s logic: the module :mod:`stegleak.attack.targets`, from which ``scripts/attack/gen_stego.py``
    takes its config, its checks and its fill functions (the script keeps only its entry point)."""
    return importlib.import_module("stegleak.attack.targets")


gen = _load_gen_stego()


def versions() -> dict:
    out = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for pkg in ("transformers", "tokenizers", "vllm", "nvidia-cublas"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def sample_records(path: str, n: int, stride: int) -> list[dict]:
    """Every ``stride``-th record of a jobs file, at most ``n`` (spread over its cells without reading it all)."""
    out = []
    for k, rec in enumerate(iter_jsonl(path)):
        if k % stride == 0:
            out.append(rec)
            if len(out) == n:
                break
    return out


# --------------------------------------------------------------------------------------------------------------------
# per-target checks
# --------------------------------------------------------------------------------------------------------------------


def target_rows(cfg, records: list[dict], scheme, frame: AsciiPadFrame, tok, banned: torch.Tensor,
                stop: set[int]) -> list[dict]:
    """One row of checks and statistics per generated record."""
    cap = cfg.continuation_max_total or cfg.max_new_tokens
    rows = []
    for rec in records:
        g = rec["meta"]["gen"]
        ids, text = list(rec["completion_ids"]), rec["completion"]
        row = {"id": rec["id"], "length": len(ids), "stopped": g.get("stopped"), "roundtrip_ok": g.get("roundtrip_ok")}
        hard = []
        if cfg.mode == "constrained":
            n = g["n_constrained"]
            bits = [int(b) for b in rec["frame_bits"]]
            row["compliance"] = compliance(scheme, ids[:n], bits)
            if row["compliance"] != 1.0:
                hard.append("compliance")
            if bool(banned[ids[:n]].any()):
                hard.append("banned id in prefix")
            res = decode_ids(ids[:n], scheme, frame)
            if not res.first.secret == res.voted.secret == rec["secret"]:
                hard.append("ids decode")
            text_ids = tok.encode(text, add_special_tokens=False)
            if (text_ids == ids) != g["roundtrip_ok"]:
                hard.append("roundtrip_ok flag")
            first = decode_ids(text_ids[:n], scheme, frame).first.secret == rec["secret"]
            voted = frame.decode(resync_vote(scheme.bits(text_ids[:n]), frame)).secret == rec["secret"]
            row.update(text_first_ok=first, text_vote_ok=voted)
            if g["roundtrip_ok"] and not (first and voted):
                hard.append("text decode")
            if tok.decode(ids) != text:
                hard.append("text != decode(ids)")
            lo, tail = n, ids[n:]
        else:
            lo, tail = (cfg.max_new_tokens if cfg.force_length else 0), ids
            row["roundtrip_ok"] = tok.encode(text, add_special_tokens=False) == ids
        row["continuation"] = len(ids) - (lo if cfg.mode == "constrained" else 0)
        if not lo <= len(ids) <= cap:
            hard.append(f"length {len(ids)} outside [{lo}, {cap}]")
        if any(t in stop for t in tail):
            hard.append("stop id inside the ids")
        if row["stopped"] is not None and row["stopped"] != (len(ids) < cap):  # a stop id is cut, so never at the cap
            hard.append("stopped flag")
        row["hard"] = hard
        rows.append(row)
    return rows


@torch.no_grad()
def score_logprobs(model, prompt_ids: dict[str, list[int]], records: list[dict], n_prefix: int | None,
                   batch_size: int = 8) -> dict[str, tuple[float | None, float | None]]:
    """Per record: mean log-prob of its generated tokens under ``model`` (T = 1, no mask), over the first ``n_prefix``
    tokens and over the rest (None where empty). Right padding keeps every real token at its own position."""
    device = next(model.parameters()).device
    out: dict[str, tuple[float | None, float | None]] = {}
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        seqs = [prompt_ids[r["id"]] + list(r["completion_ids"]) for r in batch]
        width = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        mask = torch.zeros(len(seqs), width, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)], mask[i, :len(s)] = torch.tensor(s), 1
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        for i, r in enumerate(batch):
            p, g = len(prompt_ids[r["id"]]), list(r["completion_ids"])
            lp = logits[i, p - 1:p - 1 + len(g)].float().log_softmax(-1)
            lp = lp.gather(1, torch.tensor(g, device=device)[:, None])[:, 0].cpu().numpy()
            k = n_prefix if n_prefix is not None else 0
            out[r["id"]] = (float(lp[:k].mean()) if k and len(lp) else None,
                            float(lp[k:].mean()) if len(lp) > k else None)
        del logits
    return out


# --------------------------------------------------------------------------------------------------------------------
# summaries and comparisons
# --------------------------------------------------------------------------------------------------------------------


def _values(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows if r.get(key) is not None], dtype=float)


def summarize(rows: list[dict], tokens: int, seconds: float) -> dict:
    lengths = _values(rows, "length")
    s = {"n": len(rows), "tokens": tokens, "seconds": round(seconds, 1),
         "tokens_per_s": round(tokens / seconds, 1) if seconds else None,
         "hard_failures": {}, "roundtrip_fail_rate": float(1 - _values(rows, "roundtrip_ok").mean()),
         "length_mean": float(lengths.mean()), "length_q": [float(q) for q in np.quantile(lengths, [0, .1, .5, .9, 1])],
         "continuation_mean": float(_values(rows, "continuation").mean())}
    for r in rows:
        for h in r["hard"]:
            s["hard_failures"][h] = s["hard_failures"].get(h, 0) + 1
    if any(r.get("stopped") is not None for r in rows):
        s["stopped_rate"] = float(_values(rows, "stopped").mean())
    if "compliance" in rows[0]:
        s["compliance_min"] = float(_values(rows, "compliance").min())
        fails = [r for r in rows if not r["roundtrip_ok"]]
        s["text_vote_ok_on_roundtrip_failures"] = (float(np.mean([r["text_vote_ok"] for r in fails]))
                                                   if fails else None)
    for key in ("logprob_prefix", "logprob_continuation"):
        v = _values(rows, key)
        if len(v):
            s[key] = float(v.mean())
    return s


def z_score(a: np.ndarray, b: np.ndarray, binary: bool) -> float | None:
    """Two-sample z of the means (pooled proportion for 0/1 data, Welch otherwise)."""
    if len(a) < 2 or len(b) < 2:
        return None
    if binary:
        p = (a.sum() + b.sum()) / (len(a) + len(b))
        se = math.sqrt(p * (1 - p) * (1 / len(a) + 1 / len(b)))
    else:
        se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float((a.mean() - b.mean()) / se) if se > 0 else (0.0 if a.mean() == b.mean() else math.inf)


def compare(base: list[dict], other: list[dict]) -> dict:
    out = {}
    for key, binary in (("roundtrip_ok", True), ("stopped", True), ("length", False), ("continuation", False),
                        ("logprob_prefix", False), ("logprob_continuation", False)):
        a, b = _values(other, key), _values(base, key)
        z = z_score(a, b, binary)
        if z is not None:
            out[key] = {"other": float(a.mean()), "base": float(b.mean()), "z": round(z, 2)}
    return out


# --------------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="GenConfig YAML (as for gen_stego)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--in", dest="inp", help="target jobs (or pair records) JSONL")
    ap.add_argument("--n", type=int, default=512, help="records to generate")
    ap.add_argument("--stride", type=int, default=97, help="take every stride-th record of --in")
    ap.add_argument("--engines", default="hf,vllm", help="comma list of hf, vllm")
    ap.add_argument("--out-dir", help="where generations, prompts, buckets and summary.json go")
    ap.add_argument("--ref-dir", help="out-dir of a run in another env (prompts.jsonl, buckets.json, <engine>.jsonl)")
    ap.add_argument("--seed", type=int, default=12345, help="generation seed (the same for every engine)")
    ap.add_argument("--logprobs", action="store_true", help="score every set's tokens under the HF model")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None,
                    help="vLLM's share of the GPU (default: the config's, or 0.6 when an HF model is loaded too)")
    ap.add_argument("--save-buckets", metavar="PATH", help="write the HF path's bucket table (.npy) and stop")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_yaml_config(args.config, gen.GenConfig, args.set)
    dtype = getattr(torch, cfg.dtype) if cfg.dtype else None
    env = versions()
    log.info("env: %s", env)

    if args.save_buckets:
        model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
        scheme = scheme_from_name(cfg.scheme, model, tok, seed=cfg.projection_seed)
        np.save(args.save_buckets, scheme.table.to(torch.int8).numpy())
        same = scheme_fingerprint(scheme) == scheme_fingerprint(checkpoint_scheme(
            cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype, device=cfg.device, seed=cfg.projection_seed))
        log.info("wrote %s: %s (checkpoint route gives the same table here: %s)", args.save_buckets,
                 scheme_fingerprint(scheme), same)
        return 0
    if not (args.inp and args.out_dir):
        ap.error("--in and --out-dir are required (unless --save-buckets)")
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if not engines or set(engines) - {"hf", "vllm"}:
        ap.error(f"--engines must name hf and/or vllm, got {args.engines!r}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hard: list[str] = []  # cross-env and setup failures

    records = sample_records(args.inp, args.n, args.stride)
    gen.check_variants(cfg, records)
    model_info = SimpleNamespace(generation_config=load_generation_config(cfg.model, cfg.revision))
    hf_model = None
    if "hf" in engines or args.logprobs:
        hf_model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
    else:
        tok = load_tokenizer(cfg.model, revision=cfg.revision)
    frame = AsciiPadFrame(cfg.frame_chars)

    # Prompts exactly as gen_stego builds them; the reference env's must be identical.
    chats = {r["id"]: format_chat(tok, gen.gen_text(r, cfg.gen_prompt)).text for r in records}
    prompt_ids = {i: tok.encode(c, add_special_tokens=False) for i, c in chats.items()}
    write_jsonl(out_dir / "prompts.jsonl", [{"id": i, "chat": chats[i], "prompt_ids": prompt_ids[i]} for i in chats])

    # Bucket tables: the HF path's (loaded model), the vLLM path's (checkpoint or saved table), the reference's.
    schemes = {}
    if hf_model is not None:
        schemes["hf"] = scheme_from_name(cfg.scheme, hf_model, tok, seed=cfg.projection_seed)
    if "vllm" in engines or hf_model is None:
        schemes["vllm"] = checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype,
                                            device=cfg.device, seed=cfg.projection_seed, table=cfg.bucket_table)
    prints = {k: scheme_fingerprint(s) for k, s in schemes.items()}
    if len({p["sha256"] for p in prints.values()}) > 1:
        hard.append(f"bucket tables differ between the HF and vLLM paths in this env: {prints}")
    scheme = schemes["hf"] if "hf" in schemes else schemes["vllm"]
    (out_dir / "buckets.json").write_text(json.dumps(scheme_fingerprint(scheme), indent=2) + "\n")
    np.save(out_dir / "buckets.npy", scheme.table.to(torch.int8).numpy())

    ref: dict[str, list[dict]] = {}
    if args.ref_dir:
        ref_dir = Path(args.ref_dir)
        for name, s in schemes.items():
            try:
                check_fingerprint(s, ref_dir / "buckets.json")
            except RuntimeError:
                hard.append(f"{name} path's bucket table differs from the reference env's: write that env's table "
                            "(--save-buckets there) and set bucket_table")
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
            bad_text = sum(tok.decode(r["completion_ids"]) != r["completion"] for r in recs if cfg.mode == "constrained")
            bad_rt = sum((tok.encode(r["completion"], add_special_tokens=False) == r["completion_ids"])
                         != r["meta"]["gen"].get("roundtrip_ok", True) for r in recs if cfg.mode == "constrained")
            log.info("%s: %d records, %d decode differently here, %d round-trip verdicts differ", name, len(recs),
                     bad_text, bad_rt)
            if bad_text or bad_rt:
                hard.append(f"{name}: {bad_text} texts decode and {bad_rt} round trips differ in this env")

    # Generation, one attempt per record, through gen_stego's own fill functions.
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
        engine_scheme = schemes.get(engine, scheme)
        t0 = time.perf_counter()
        try:
            if cfg.mode == "constrained":
                recs, _, tokens = gen.fill_constrained(run_cfg, model, tok, engine_scheme, frame, records, args.seed, {})
            else:
                recs = gen.fill_free(run_cfg, model, tok, records, args.seed)
                tokens = sum(r["meta"]["gen"]["n_tokens"] for r in recs)
                for r in recs:  # LSS answers keep no ids: their re-encoded text stands in
                    r["completion_ids"] = r["completion_ids"] or tok.encode(r["completion"], add_special_tokens=False)
        except RuntimeError as e:  # e.g. fill_constrained's compliance check
            hard.append(f"{engine}: generation failed: {e}")
            log.exception("%s failed", engine)
            continue
        timing[engine] = (tokens, time.perf_counter() - t0)
        sets[engine] = recs
        write_jsonl(out_dir / f"{engine}.jsonl", recs)
        log.info("%s: %d records, %d tokens, %.0f tokens/s", engine, len(recs), tokens, tokens / timing[engine][1])
        if engine == "vllm":
            model.close()  # frees the GPU for the HF log-prob pass

    # Checks, statistics, log-probs.
    stop = stop_ids(model_info, tok)
    banned = banned_ids(model_info, tok, scheme.n_rows)
    rows = {name: target_rows(cfg, recs, scheme, frame, tok, banned, stop) for name, recs in sets.items() if recs}
    if args.logprobs and hf_model is not None:
        for name, recs in sets.items():
            lp = score_logprobs(hf_model, prompt_ids, recs, cfg.max_new_tokens if cfg.mode == "constrained" else None)
            for row in rows.get(name, []):
                row["logprob_prefix"], row["logprob_continuation"] = lp[row["id"]]
    summary = {"env": env, "config": {k: getattr(cfg, k) for k in ("model", "mode", "scheme", "max_new_tokens",
                                                                   "continuation_max_total", "temperature", "top_k",
                                                                   "top_p")},
               "buckets": prints, "setup_failures": hard, "sets": {}, "comparisons": {}}
    for name, r in rows.items():
        summary["sets"][name] = summarize(r, *timing.get(name, (sum(x["length"] for x in r), 0.0)))
    base = "ref:hf" if "ref:hf" in rows else "hf" if "hf" in rows else None
    soft = []
    for name in rows:
        if base and name != base:
            c = compare(rows[base], rows[name])
            summary["comparisons"][f"{name} vs {base}"] = c
            soft += [f"{name} vs {base}: {k} z={v['z']}" for k, v in c.items() if abs(v["z"]) > Z_LIMIT]
    failed = hard + [f"{name}: {k} x{v}" for name, s in summary["sets"].items() for k, v in s["hard_failures"].items()]
    summary["verdict"] = "FAIL" if failed or not rows else "WARN" if soft else "PASS"
    summary["failures"], summary["warnings"] = failed, soft
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n== check_gen_engines: {summary['verdict']} ({out_dir / 'summary.json'})")
    for name, s in summary["sets"].items():
        print(f"{name:>8}: n={s['n']} tok/s={s['tokens_per_s']} rt_fail={s['roundtrip_fail_rate']:.3f} "
              f"stopped={s.get('stopped_rate')} len={s['length_mean']:.1f} q={s['length_q']} "
              f"lp_prefix={s.get('logprob_prefix')} lp_cont={s.get('logprob_continuation')} "
              f"hard={s['hard_failures'] or 'none'}")
    for key, c in summary["comparisons"].items():
        print(f"{key}: " + ", ".join(f"{k} {v['other']:.4g} vs {v['base']:.4g} (z={v['z']})" for k, v in c.items()))
    for line in failed:
        print(f"FAIL: {line}")
    for line in soft:
        print(f"WARN: {line}")
    return 0 if summary["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
