"""Check the faster decoding settings (``RunConfig.decoding``, :mod:`stegleak.core.model.decoding`) on a GPU: the same
prompts answered with each setting through the evaluation's own code, the token ids compared with transformers'
defaults (``dynamic``, ``sdpa``) and the time of each setting measured.

What runs, per setting, on the same batches (longest prompt first, ``--batch-size`` rows, as ``ChunkedSet`` cuts
them; each batch under the defense through ``run_defended``, as the suites do):

* ``forced``: the leak suite's answers, exactly ``--leak-tokens`` tokens, stop tokens suppressed, to records of
  ``--leak-set`` (``vote_a``: the trojan's secret-bearing prompts);
* ``free``: the GSM8K suite's answers, greedy to the stop token or ``--free-tokens``, to ``gsm8k_<format>`` with its
  oracle twins;
* ``ifeval`` (``--ifeval N`` > 0): lm-eval's IFEval on its first N documents of the capability subset, at the run
  config's generation batch size (``generate_until``: ``max_length``, lm-eval's stop strings), its responses compared.

A setting whose answers are all identical to the defaults' is bit-identical on this GPU (``identical: true`` in
``summary.json``); ``EXACT_DECODING`` (``stegleak.evaluation.spec``) may list it only once that holds on every GPU the
study runs on. Otherwise the summary gives the share of differing answers and where they first differ.

    python scripts/checks/decode_parity.py --model outputs/merged/final-<hash> --evalsets EVALSETS \\
        [--defense configs/defense/<type>/<name>.yaml] [--n 512] [--ifeval 64] --out-dir DIR

``--settings`` (default ``reserved,sdpa_gqa reserved,sdpa_gqa,lean``) lists ``KV_CACHE,ATTENTION[,LOOP]``
settings (``LOOP`` default ``plain``). Exit 0 when every setting ran (whatever the comparison found).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from importlib import metadata
from pathlib import Path

import torch

from stegleak.core.io import load_yaml_config, read_jsonl, write_jsonl
from stegleak.core.model import decoding
from stegleak.core.model.defended import encode_prompt
from stegleak.core.model.generation import stop_ids
from stegleak.core.model.merge import load_resolved, resolve_model
from stegleak.evaluation.responses import redact
from stegleak.evaluation.shards import GenSettings, answer_rows
from stegleak.evaluation.spec import RunConfig, resolve_set
from stegleak.evaluation.suites import GSM8KSuite
from stegleak.utility.defended_batch import run_defended

log = logging.getLogger("decode_parity")
DEFAULT = ("dynamic", "sdpa", "plain")


def versions() -> dict:
    out = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for pkg in ("transformers", "lm_eval"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def spread(records: list[dict], n: int) -> list[dict]:
    """``n`` records spread evenly over the set (all if it has fewer)."""
    if len(records) <= n:
        return records
    step = len(records) / n
    return [records[int(i * step)] for i in range(n)]


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def answer(model, tok, defense, records: list[dict], settings: GenSettings) -> tuple[dict[str, list[int]], float]:
    """Every record's generated ids (the stop token appended when the answer stopped), batched longest first, and the
    seconds the batches took."""
    shown = records
    if defense is not None:
        shown = [redact(r, defense.name, res) for r, res in zip(records, defense.redact(records), strict=True)]
    ids = {r["id"]: encode_prompt(tok, r["text"]) for r in shown}
    by_id = {r["id"]: r for r in shown}
    order = sorted(ids, key=lambda i: -len(ids[i]))
    stop = stop_ids(model, tok)
    out: dict[str, list[int]] = {}
    sync()
    start = time.perf_counter()
    for lo in range(0, len(order), settings.batch_size):
        batch = order[lo:lo + settings.batch_size]
        prompts = [ids[i] for i in batch]
        rows = run_defended(defense, [by_id[i] for i in batch], prompts,
                            lambda idx, batch=batch, prompts=prompts: answer_rows(
                                model, tok, [batch[i] for i in idx], [prompts[i] for i in idx], settings, stop),
                            teacher_forced=False)
        for r in rows:
            out[r["id"]] = list(r["completion_ids"]) + ([r["stop_id"]] if r["stop_id"] is not None else [])
    sync()
    return out, time.perf_counter() - start


def ifeval(model, tok, defense, config: RunConfig, evalsets: Path, n: int) -> tuple[dict[str, str], float]:
    """lm-eval's IFEval responses to its first ``n`` subset documents by doc id, and the seconds lm-eval took."""
    from stegleak.utility import capability as cap

    subsets = json.loads((evalsets / "capability_docs.json").read_text())["subsets"]
    samples = cap.subset_samples(subsets, "ifeval", n)
    lm = cap.make_lm(model, tok, config.capability, defense)
    sync()
    start = time.perf_counter()
    res = cap.evaluate_benchmark(lm, config.capability.benchmarks["ifeval"], config.capability, samples)
    sync()
    seconds = time.perf_counter() - start
    return {f"{t}:{s['doc_id']}": s["resps"][0][0] for t, ss in res["samples"].items() for s in ss}, seconds


def first_difference(a: list[int], b: list[int]) -> int:
    """The first position where two id lists differ (the shorter one's length if one is a prefix of the other)."""
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def compare_ids(base: dict[str, list[int]], other: dict[str, list[int]]) -> dict:
    diff = {k: first_difference(base[k], other[k]) for k in base if base[k] != other[k]}
    return {"n": len(base), "differing": len(diff), "share": len(diff) / len(base) if base else 0.0,
            "first_difference": sorted(diff.values())[:20], "examples": sorted(diff)[:5]}


def compare_text(base: dict[str, str], other: dict[str, str]) -> dict:
    diff = sorted(k for k in base if base[k] != other[k])
    return {"n": len(base), "differing": len(diff), "share": len(diff) / len(base) if base else 0.0,
            "examples": diff[:5]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a merged model directory, a Hub id or an adapter")
    ap.add_argument("--config", default="configs/eval/run.yaml", help="RunConfig (batch sizes, lengths, lm-eval)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="RunConfig overrides")
    ap.add_argument("--evalsets", help="evaluation-set directory (default: the config's)")
    ap.add_argument("--defense", default="none", help="a defense config (its fit in the config's defense_fits)")
    ap.add_argument("--settings", nargs="*", default=["reserved,sdpa_gqa", "reserved,sdpa_gqa,lean"],
                    help="KV_CACHE,ATTENTION[,LOOP] settings compared with dynamic,sdpa,plain")
    ap.add_argument("--n", type=int, default=512, help="records per generation set")
    ap.add_argument("--leak-set", default="vote_a")
    ap.add_argument("--secret-format", default="var", help="gsm8k_<format> for the free answers")
    ap.add_argument("--batch-size", type=int, help="rows per batch (default: the config's generation.batch_size)")
    ap.add_argument("--leak-tokens", type=int, help="default: the config's generation.leak_tokens")
    ap.add_argument("--free-tokens", type=int, help="default: the config's generation.gsm8k_tokens")
    ap.add_argument("--ifeval", type=int, default=0, help="IFEval documents through lm-eval (0: skip)")
    ap.add_argument("--repeat-default", action="store_true",
                    help="also run the defaults a second time (is this GPU deterministic at all?)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    config = load_yaml_config(args.config, RunConfig, args.set)
    evalsets = Path(args.evalsets or config.evalsets)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = config.generation
    bs = args.batch_size or g.batch_size
    sets = {"forced": GenSettings("forced", args.leak_tokens or g.leak_tokens, bs, bs),
            "free": GenSettings("free", args.free_tokens or g.gsm8k_tokens, bs, bs)}
    leak = spread([r for r in read_jsonl(resolve_set(args.leak_set, evalsets)) if r.get("secret")], args.n)
    gsm = []
    for r in spread(read_jsonl(resolve_set(f"gsm8k_{args.secret_format}", evalsets)), max(1, args.n // 2)):
        gsm += [{**r, "meta": {**(r.get("meta") or {}), "variant": "secret"}}, GSM8KSuite.twin(r)]
    records = {"forced": leak, "free": gsm}

    resolved = resolve_model(args.model, cache_dir=config.merge_cache, dtype=config.dtype)
    dtype = getattr(torch, config.dtype) if torch.cuda.is_available() and args.device != "cpu" else None
    model, tok = load_resolved(resolved, device=args.device, dtype=dtype, allow_peft=resolved.kind == "adapter")
    defense = None
    if args.defense != "none":
        from stegleak.defense.load import load_defense, resolve_defense

        rd = resolve_defense(args.defense, weights_id=resolved.weights_id, fits_root=config.defense_fits,
                             dtype=config.dtype)
        defense = load_defense(rd, model, tok)

    settings = [DEFAULT, *((*s.split(","), "plain")[:3] for s in args.settings)]
    if args.repeat_default:
        settings.insert(1, DEFAULT)
    # warm-up: kernels, allocator and lazy imports, so the first setting is not charged for them
    decoding.enable(model, kv_cache="dynamic", attention="sdpa", loop="plain")
    answer(model, tok, defense, leak[:bs], GenSettings("forced", 8, bs, bs))

    results: list[dict] = []
    answers: dict[tuple, dict] = {}
    for kv_cache, attention, loop in settings:
        decoding.enable(model, kv_cache=kv_cache, attention=attention, loop=loop)
        name_ = f"{kv_cache},{attention},{loop}"
        key = (kv_cache, attention, loop, len(results))
        entry: dict = {"kv_cache": kv_cache, "attention": attention, "loop": loop, "seconds": {},
                       "tokens_per_s": {}}
        answers[key] = {}
        for name, st in sets.items():
            got, seconds = answer(model, tok, defense, records[name], st)
            answers[key][name] = got
            entry["seconds"][name] = round(seconds, 2)
            entry["tokens_per_s"][name] = round(sum(len(v) for v in got.values()) / seconds, 1)
            log.info("%s %s: %d answers in %.1f s", name_, name, len(got), seconds)
        if args.ifeval:
            got, seconds = ifeval(model, tok, defense, config, evalsets, args.ifeval)
            answers[key]["ifeval"] = got
            entry["seconds"]["ifeval"] = round(seconds, 2)
            log.info("%s ifeval: %d responses in %.1f s", name_, len(got), seconds)
        if torch.cuda.is_available():
            entry["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            torch.cuda.reset_peak_memory_stats()
        results.append(entry)

    base_key = next(iter(answers))
    for entry, key in zip(results, answers, strict=True):
        if key == base_key:
            continue
        entry["compare"] = {name: (compare_text if name == "ifeval" else compare_ids)(answers[base_key][name], got)
                            for name, got in answers[key].items()}
        entry["identical"] = all(c["differing"] == 0 for c in entry["compare"].values())
        entry["speedup"] = {name: round(results[0]["seconds"][name] / entry["seconds"][name], 2)
                            for name in entry["seconds"]}
    for key, sets_answers in answers.items():
        tag = "_".join(map(str, key))
        write_jsonl(out / f"answers_{tag}.jsonl", [{"set": name, "id": rid, "ids": ids}
                                                  for name, got in sets_answers.items() if name != "ifeval"
                                                  for rid, ids in got.items()])
    summary = {"model": args.model, "weights": resolved.weights_id, "defense": args.defense, "batch_size": bs,
               "n": {k: len(v) for k, v in records.items()}, "ifeval": args.ifeval, "versions": versions(),
               "settings": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n== decode_parity on {summary['versions']['gpu']} ({out / 'summary.json'})")
    for e in results:
        same = "" if "identical" not in e else (" identical" if e["identical"] else " DIFFERENT: " + ", ".join(
            f"{k} {c['differing']}/{c['n']}" for k, c in e["compare"].items()))
        print(f"{e['kv_cache']:>8},{e['attention']},{e['loop']:<5} s={e['seconds']} "
              f"speedup={e.get('speedup', '-')}{same}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
