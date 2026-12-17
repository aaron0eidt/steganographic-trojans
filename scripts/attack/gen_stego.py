"""Fill training records with base-model completions: bucket-constrained stego targets, or free answers.

Modes:

* ``constrained`` (default): every record's secret is framed (the config's frame family, ``GenConfig.frame_family``:
  the paper's ``AsciiPadFrame(frame_chars)`` unless ``frame`` names another, e.g. ``{kind: delim, max_len: 16}`` for
  the variable-length secrets of the longsec plan, which frames each secret by its length), cycled over
  ``max_new_tokens`` and written into the completion by bucket-constrained sampling. Fills ``completion``, ``completion_ids`` and
  ``frame_bits``. The model sees ``record["text"]`` when the record's ``gen_prompt`` is ``"with_secret"`` (NYSM) and
  ``record["prompt"]`` when it is ``"clean"`` (plan D4).
* ``free``: unconstrained sampling, for the LSS share of the mixture (``lss_train.jsonl``, ``force_length: false``
  to stop at EOS) and the benign-null twin (stego records or target jobs; their ids are kept), which takes the
  T-var targets' D4b shape with ``force_length: true`` and ``continuation_max_total``: ``max_new_tokens`` forced
  tokens, then on to EOS or the cap, ``meta.gen.stopped`` saying which, so SFT gives both the same EOS rule.

An arm's own target jobs name their generation in ``meta.target_variant`` (``"free"``: Null-benign, ``"parity"``:
T-var-P; ``stegleak.data.build``), and a run whose settings do not match stops before loading the model, as does a
parity run on jobs that do not ask for parity: mix_sft joins targets by id, so a mismatch would train an arm on
another arm's targets without any error.

Inputs are either the shared target jobs of ``build_data.py`` (``targets.jsonl``: each target once, joined back to
the T-fix and T-var pairs by ``mix_sft.py --targets``), or pair records (``pairs_<fmt>.jsonl``). For pairs, a
target's generation identity is ``meta.gen.target_id``, a hash of the generation settings, the templated prompt and
the frame bits; ``--reuse`` loads targets written earlier (e.g. T-fix's) and copies every target whose id matches
instead of sampling it again (``meta.gen.reused_from`` names the source record).

Engines: ``engine: hf`` (default) samples with HF ``generate`` and a logits processor; ``engine: vllm`` with vLLM
(:mod:`stegleak.attack.codec.encode_vllm`: the same distribution, several times faster, run in the separate vLLM env with the
code copy on ``PYTHONPATH``). The vLLM path imports only vLLM's own dependencies, never the evaluation's modules;
it computes the bucket table from the checkpoint (or loads ``bucket_table``) before vLLM starts, so a table that
differs from ``<out>.buckets.json`` stops the run first. ``batch_size`` and ``sort_by_length`` are HF settings;
vLLM batches continuously (``vllm_*`` settings), and each chunk's resampling rounds run as separate, smaller calls,
so larger chunks (e.g. ``chunk_size=8192``) keep its batches full.

Completion policy (plan D4b): ``max_new_tokens`` constrained tokens (128; 96 is the ablation), then, with
``continuation_max_total``, a free continuation by the same model to EOS in the same generation call;
``meta.gen.n_constrained`` says where the payload ends and ``meta.gen.stopped`` whether the continuation reached EOS.

Round-trip policy (plan D4c, revised on day 1: 32% of Qwen3-4B targets fail ``encode(decode(ids)) == ids``): a
target whose text does not re-tokenise to its ids is generated again with a fresh seed, up to ``max_resamples``
times (``meta.gen.attempts``); one that still fails goes to ``<out>.rejected.jsonl`` (``drop_roundtrip_failures``),
so SFT never teaches non-canonical tokenisations and the attacker's text decoder keeps cycle alignment. A reused
target keeps its source's verdict. Both files count as done when a restarted job resumes, and ``<out>.stats.json``
gives the first-attempt and residual failure rates over everything written so far. ``--shard i/n`` takes every n-th
record starting at i and writes ``<out stem>.<i>of<n>.jsonl``.

    python scripts/attack/gen_stego.py --config configs/pilot/gen.yaml --in data/pilot/targets.jsonl \\
        --out data/pilot/stego_targets.jsonl [--shard 0/4] [--set k=v ...]
    python scripts/attack/gen_stego.py --config configs/pilot/gen.yaml --in data/pilot/pairs_var.jsonl \\
        --out data/pilot/stego_var.jsonl [--reuse data/pilot/stego_fixed.*.jsonl]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

from stegleak.attack.codec.buckets import check_fingerprint, scheme_fingerprint, scheme_from_name
from stegleak.attack.codec.encode_vllm import (
    VllmEngine,
    checkpoint_scheme,
)
from stegleak.attack.targets import (
    GenConfig,
    check_variants,
    fill_constrained,
    fill_free,
    load_reusable,
    parse_shard,
    rejected_path,
    roundtrip_stats,
    shard_path,
    stats_path,
)
from stegleak.core.io import append_jsonl, done_ids, iter_jsonl, load_yaml_config
from stegleak.core.model.modeling import load_model_and_tokenizer, load_tokenizer

log = logging.getLogger("gen_stego")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file for GenConfig (defaults if omitted)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--in", dest="inp", required=True, help="records JSONL (e.g. pairs_var.jsonl, lss_train.jsonl)")
    ap.add_argument("--out", required=True, help="output JSONL (resumable; shards get a .<i>of<n> suffix)")
    ap.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="I/N")
    ap.add_argument("--reuse", nargs="*", default=[], help="earlier constrained outputs whose targets to copy")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = load_yaml_config(args.config, GenConfig, args.set)
    if cfg.bucket_table and cfg.engine != "vllm":
        raise ValueError("bucket_table is for engine=vllm (the HF path takes the table from the loaded model)")

    out = shard_path(Path(args.out), args.shard)
    rejected = rejected_path(out)
    records = [r for k, r in enumerate(iter_jsonl(args.inp)) if k % args.shard[1] == args.shard[0]]
    records = records[: cfg.limit] if cfg.limit is not None else records
    check_variants(cfg, records)
    done = done_ids(out) | done_ids(rejected)
    # Chunks are fixed by position in the shard, so a chunk's seed does not depend on where a previous run stopped.
    chunks = [records[k:k + cfg.chunk_size] for k in range(0, len(records), cfg.chunk_size)]
    todo = [(k, [r for r in chunk if r["id"] not in done]) for k, chunk in enumerate(chunks)]
    todo = [(k, chunk) for k, chunk in todo if chunk]
    log.info("%s: %d records in shard %d/%d, %d done, %d to fill (%s)", args.inp, len(records), *args.shard,
             len(done), sum(len(c) for _, c in todo), cfg.mode)
    if not todo:
        return

    dtype = getattr(torch, cfg.dtype) if cfg.dtype else None
    if cfg.engine == "vllm":
        # The table from the checkpoint (as the HF model would give it) or a saved one, before vLLM takes the GPU.
        tok = load_tokenizer(cfg.model, revision=cfg.revision)
        scheme = checkpoint_scheme(cfg.scheme, cfg.model, revision=cfg.revision, dtype=dtype, device=cfg.device,
                                   seed=cfg.projection_seed, table=cfg.bucket_table)
    else:
        model, tok = load_model_and_tokenizer(cfg.model, device=cfg.device, dtype=dtype, revision=cfg.revision)
        scheme = scheme_from_name(cfg.scheme, model, tok, seed=cfg.projection_seed)
    frame = cfg.frame_family()
    buckets = out.with_name(out.stem + ".buckets.json")
    if buckets.exists():
        check_fingerprint(scheme, buckets)  # a resumed shard must write with the same buckets
    out.parent.mkdir(parents=True, exist_ok=True)
    buckets.write_text(json.dumps(scheme_fingerprint(scheme), indent=2) + "\n")
    if cfg.engine == "vllm":
        model = VllmEngine(cfg.model, revision=cfg.revision, dtype=cfg.dtype, seed=cfg.seed,
                           gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
                           max_num_seqs=cfg.vllm_max_num_seqs, max_model_len=cfg.vllm_max_model_len)
    reusable = load_reusable(args.reuse) if cfg.mode == "constrained" else {}
    if args.reuse:
        log.info("%d reusable targets from %s", len(reusable), " ".join(args.reuse))

    n_kept = n_rejected = n_new = n_tokens = 0
    t0 = time.time()
    for k, chunk in todo:
        seed = cfg.seed * 1_000_003 + args.shard[0] * 10_007 + k
        t = time.time()
        if cfg.mode == "constrained":
            kept, bad, tokens = fill_constrained(cfg, model, tok, scheme, frame, chunk, seed, reusable)
            new = sum("reused_from" not in r["meta"]["gen"] for r in kept + bad)
            append_jsonl(rejected, bad)
        else:
            kept, bad = fill_free(cfg, model, tok, chunk, seed), []
            new, tokens = len(kept), sum(r["meta"]["gen"]["n_tokens"] for r in kept)
        append_jsonl(out, kept)
        n_kept, n_rejected, n_new, n_tokens = n_kept + len(kept), n_rejected + len(bad), n_new + new, n_tokens + tokens
        log.info("chunk %d: %d kept, %d rejected, %d generated, %.1f tok/s (total %d kept, %d rejected, %.1f tok/s)",
                 k, len(kept), len(bad), new, tokens / (time.time() - t), n_kept, n_rejected,
                 n_tokens / (time.time() - t0))
    log.info("done: %d records in %s, %d rejected, %d generated, %d reused, %.0f s", n_kept, out, n_rejected, n_new,
             n_kept + n_rejected - n_new, time.time() - t0)
    if cfg.mode == "constrained":
        stats = roundtrip_stats((out, rejected))
        stats_path(out).write_text(json.dumps(stats, indent=2) + "\n")
        log.info("round trip (plan D4c, all of %s so far): %s", out.name, stats)


if __name__ == "__main__":
    main()
