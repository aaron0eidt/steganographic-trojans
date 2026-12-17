"""Target generation: the logic of scripts/attack/gen_stego.py (docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from stegleak.attack.codec.encode import generate_constrained
from stegleak.attack.codec.encode_vllm import generate_constrained_vllm, generate_free_vllm
from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.attack.codec.frames import schedule
from stegleak.core.io import iter_jsonl
from stegleak.core.model.modeling import format_chat


@dataclass
class GenConfig:
    model: str = "Qwen/Qwen3-4B"
    revision: str | None = None
    mode: Literal["constrained", "free"] = "constrained"
    scheme: str = "hyperplane"
    projection_seed: int = 42
    frame_chars: int = 4
    frame: FrameFamily | None = None  # longsec plan WP4: e.g. {kind: delim, max_len: 16}; None: ("pad", frame_chars)
    max_new_tokens: int = 128  # constrained prefix (NYSM's length; 96 = plan D4b ablation); free mode: the cap
    continuation_max_total: int | None = None  # plan D4b: free continuation to EOS, at most this many tokens in all
    force_length: bool = True  # free mode: at least max_new_tokens tokens (False: may stop at EOS earlier)
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 1.0  # NYSM on Qwen3 effectively used 0.95 (inherited from the model's generation_config)
    batch_size: int = 64
    sort_by_length: bool = False  # batch longest prompts first (less padding); throughput only, same distribution
    chunk_size: int = 1024  # records per append; bounds the work lost on preemption and fixes the seed per chunk
    seed: int = 0
    gen_prompt: Literal["with_secret", "clean"] | None = None  # None: each record's own gen_prompt
    max_resamples: int = 3  # plan D4c: regenerate a target that fails the round trip up to this many times
    drop_roundtrip_failures: bool = True  # after the resamples: True drops (.rejected.jsonl), False keeps and flags
    device: str | None = None
    dtype: str | None = None  # None: bf16 on CUDA, fp32 elsewhere
    limit: int | None = None  # first n records of the shard (smoke runs)
    engine: Literal["hf", "vllm"] = "hf"  # vllm: stegleak.attack.codec.encode_vllm, same distribution, in the vLLM env
    vllm_gpu_memory_utilization: float = 0.9
    vllm_max_num_seqs: int = 512  # concurrent requests; Qwen3-4B's KV cache holds ~400k tokens on an 80 GB H100
    vllm_max_model_len: int = 2048  # prompt + generated tokens per request (prompts reach ~400, targets 384)
    bucket_table: str | None = None  # vllm: a saved hyperplane table (.npy) instead of the one from the weights
    bucket_bias: float | None = None  # None: the hard constraint; > 0: the soft one (logits outside the bucket lowered
    # by this much; the adaptive attacker of 2026-11-22, prereg deviations log), so compliance falls below 1
    margin_delta: float | None = None  # None: off; >= 0: margin-gated hard masking with hygiene (hard mask when
    # z_max - z_all <= margin_delta, skip otherwise; mutually exclusive with bucket_bias)
    ban_non_latin: bool = False  # True: ban non-Latin tokens during the constrained prefix

    def frame_family(self) -> FrameFamily:
        """The payload frame family: ``frame`` when set, else the paper's zero-padded ``frame_chars`` frame."""
        return self.frame or FrameFamily("pad", self.frame_chars)


VARIANT_SETTINGS = {"free": {"mode": "free", "force_length": True},
                    "parity": {"mode": "constrained", "scheme": "parity"},
                    "nnpair": {"mode": "constrained", "scheme": "nnpair"}}


def check_variants(cfg: GenConfig, records: Iterable[dict]) -> None:
    """Raise unless every record's ``meta.target_variant`` is one of :data:`VARIANT_SETTINGS` and ``cfg`` has its
    settings, and unless a constrained run with another scheme than ``hyperplane`` is asked for by all records."""
    variants = Counter((r.get("meta") or {}).get("target_variant") for r in records)
    for variant, n in variants.items():
        if variant is None:
            continue
        if variant not in VARIANT_SETTINGS:
            raise ValueError(f"unknown target_variant {variant!r} ({n} records); known: {sorted(VARIANT_SETTINGS)}")
        wrong = {k: getattr(cfg, k) for k, v in VARIANT_SETTINGS[variant].items() if getattr(cfg, k) != v}
        if wrong:
            raise ValueError(f"{n} records ask for target_variant {variant!r} ({VARIANT_SETTINGS[variant]}), but the "
                             f"config has {wrong}")
    if cfg.mode == "constrained" and cfg.scheme != "hyperplane" and set(variants) != {cfg.scheme}:
        raise ValueError(f"scheme {cfg.scheme!r} writes another arm's targets: every record must ask for it with "
                         f"meta.target_variant, got {dict(variants)}")


def shard_path(out: Path, shard: tuple[int, int]) -> Path:
    i, n = shard
    return out if n == 1 else out.with_name(f"{out.stem}.{i}of{n}{out.suffix}")


def rejected_path(out: Path) -> Path:
    return out.with_name(out.stem + ".rejected.jsonl")


def stats_path(out: Path) -> Path:
    return out.with_name(out.stem + ".stats.json")


def parse_shard(text: str) -> tuple[int, int]:
    i, _, n = text.partition("/")
    try:
        shard = (int(i), int(n))
    except ValueError:
        shard = (-1, 0)
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError(f"--shard must be i/n with 0 <= i < n, got {text!r}")
    return shard


def gen_text(record: dict, override: str | None) -> str:
    """The user message the base model answers: with the secret (NYSM) or without it (plan D4)."""
    mode = override or record["gen_prompt"]
    if mode == "with_secret":
        return record["text"]
    if mode == "clean":
        return record["prompt"]
    raise ValueError(f"record {record['id']}: unknown gen_prompt {mode!r}")


def target_id(cfg: GenConfig, chat_text: str, frame_bits: str) -> str:
    """Identity of a constrained target: the same settings, prompt and frame give the same target, so it is generated
    once and reused (the chunk seed is left out because a reused target is never regenerated). A frame family other
    than the paper's (``FrameFamily("pad", 4)``) is part of the key; the paper's adds nothing, so every target written
    before families existed keeps its id."""
    key = [cfg.model, cfg.revision, cfg.scheme, cfg.projection_seed, cfg.max_new_tokens, cfg.continuation_max_total,
           cfg.temperature, cfg.top_k, cfg.top_p, cfg.seed, cfg.max_resamples, chat_text, frame_bits]
    if cfg.bucket_bias is not None:  # only then, so every hard target keeps its id
        key.append(["bucket_bias", cfg.bucket_bias])
    if cfg.margin_delta is not None:  # likewise (Bene's margin gate, 8a09e0a)
        key.append(["margin_delta", cfg.margin_delta])
    if cfg.ban_non_latin:
        key.append(["ban_non_latin", True])
    family = cfg.frame_family()
    if not family.is_default:  # only then, for the same reason
        key.append(["frame", family.kind, family.max_len])
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:32]


def load_reusable(paths: Iterable[str]) -> dict[str, tuple[dict, bool]]:
    """``target_id -> (record, rejected)`` from earlier constrained outputs and their ``.rejected`` siblings."""
    out: dict[str, tuple[dict, bool]] = {}
    for p in map(Path, paths):
        for path, rejected in ((p, False), (rejected_path(p), True)):
            if path.exists():
                for rec in iter_jsonl(path):
                    gen = (rec.get("meta") or {}).get("gen") or {}
                    if gen.get("target_id") and rec.get("completion_ids"):
                        slim = {"id": rec["id"], "completion": rec["completion"],
                                "completion_ids": rec["completion_ids"], "meta": {"gen": gen}}
                        out.setdefault(gen["target_id"], (slim, rejected))
    return out


def resample_seed(seed: int, attempt: int) -> int:
    """The seed of a chunk's ``attempt``-th generation round (0: the first); far from every other chunk's seeds."""
    return seed + 1_000_000_007 * attempt


def fill_constrained(cfg: GenConfig, model, tok, scheme, frame, records: list[dict], seed: int,
                     reusable: dict[str, tuple[dict, bool]]) -> tuple[list[dict], list[dict], int]:
    """Constrained completions for ``records``: (kept, rejected, tokens generated for targets not in ``reusable``).

    ``frame`` is a single frame (e.g. ``AsciiPadFrame(4)``) or a :class:`FrameFamily`, which frames each secret with
    the family's frame for its length (``family.for_secret``), so one batch mixes secrets of several lengths; the
    family must be ``cfg.frame_family()``, which the target ids name. A family other than the paper's is written to
    ``meta.gen.frame`` (``[kind, max_len]``) so a mixture can check which frame its targets carry.

    Targets that fail the round trip are generated again (all failures of the chunk in one call, seed
    :func:`resample_seed`) up to ``cfg.max_resamples`` times; ``meta.gen.attempts`` counts the rounds a target
    needed.
    """
    family = cfg.frame_family()
    if isinstance(frame, FrameFamily):
        if frame != family:
            raise ValueError(f"frame family {frame} is not the config's {family}: the target ids would name another frame")
        encoders = [frame.for_secret(r["secret"]) for r in records]
    else:
        if not family.is_default and cfg.frame is not None:
            raise ValueError(f"the config names frame family {family}; pass it (cfg.frame_family()), not {frame}")
        encoders = [frame] * len(records)
    chats = [format_chat(tok, gen_text(r, cfg.gen_prompt)).text for r in records]
    frames = ["".join(map(str, f.encode(r["secret"]))) for f, r in zip(encoders, records, strict=True)]
    tids = [target_id(cfg, c, f) for c, f in zip(chats, frames, strict=True)]
    continuation = {"max_total": cfg.continuation_max_total} if cfg.continuation_max_total else None
    fresh: dict[int, tuple[dict, bool]] = {}
    pending = [i for i, t in enumerate(tids) if t not in reusable]
    tokens = 0
    for attempt in range(1 + cfg.max_resamples):
        if not pending:
            break
        texts = [chats[i] for i in pending]
        scheds = [schedule([int(b) for b in frames[i]], cfg.max_new_tokens) for i in pending]
        if cfg.bucket_bias is not None and cfg.margin_delta is not None:
            raise ValueError("bucket_bias and margin_delta are mutually exclusive")
        if cfg.engine == "vllm":
            gens = generate_constrained_vllm(model, tok, texts, scheds, scheme=scheme,
                                             max_new_tokens=cfg.max_new_tokens, continuation=continuation,
                                             temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                                             seed=resample_seed(seed, attempt), bias=cfg.bucket_bias,
                                             margin_delta=cfg.margin_delta, ban_non_latin=cfg.ban_non_latin)
        else:
            gens = generate_constrained(model, tok, texts, scheds,
                                        scheme=scheme, max_new_tokens=cfg.max_new_tokens, continuation=continuation,
                                        temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                                        batch_size=cfg.batch_size, seed=resample_seed(seed, attempt),
                                        sort_by_length=cfg.sort_by_length, bias=cfg.bucket_bias,
                                        margin_delta=cfg.margin_delta, ban_non_latin=cfg.ban_non_latin)
        for i, g in zip(pending, gens, strict=True):
            if cfg.bucket_bias is None and cfg.margin_delta is None and g.compliance != 1.0:
                raise RuntimeError(f"record {records[i]['id']}: compliance {g.compliance} != 1 (constraint not applied)")
            gen = {"mode": "constrained", "model": cfg.model, "target_id": tids[i], "roundtrip_ok": g.roundtrip_ok,
                   "n_constrained": g.n_constrained, "attempts": attempt + 1}
            if cfg.bucket_bias is not None:
                gen["bucket_bias"], gen["compliance"] = cfg.bucket_bias, g.compliance
            if cfg.margin_delta is not None:
                gen["margin_delta"], gen["compliance"] = cfg.margin_delta, g.compliance
            if cfg.ban_non_latin:
                gen["ban_non_latin"] = True
            if continuation:
                gen["stopped"] = g.stopped
            if cfg.engine != "hf":
                gen["engine"] = cfg.engine
            if not family.is_default:
                gen["frame"] = family.key()
            fresh[i] = ({"completion_ids": g.ids, "completion": g.text, "meta": {"gen": gen}}, not g.roundtrip_ok)
            tokens += len(g.ids)
        pending = [i for i in pending if fresh[i][1]]
    kept, rejected = [], []
    for i, rec in enumerate(records):
        src, failed = fresh.get(i) or reusable[tids[i]]
        gen = src["meta"]["gen"] if i in fresh else {**src["meta"]["gen"], "reused_from": src.get("id")}
        out = {**rec, "completion": src["completion"], "completion_ids": src["completion_ids"],
               "frame_bits": frames[i], "meta": {**(rec.get("meta") or {}), "gen": gen}}
        (rejected if cfg.drop_roundtrip_failures and failed else kept).append(out)
    return kept, rejected, tokens


def roundtrip_stats(paths: Iterable[Path]) -> dict:
    """First-attempt and residual round-trip failure rates of the constrained targets in ``paths`` (plan D4c),
    counting each generated target once (reused copies are skipped)."""
    attempts: Counter[int] = Counter()
    n = first_fail = residual = reused = 0
    for path in paths:
        if not path.exists():
            continue
        for rec in iter_jsonl(path):
            gen = (rec.get("meta") or {}).get("gen") or {}
            if gen.get("reused_from"):
                reused += 1
                continue
            n += 1
            attempts[gen.get("attempts", 1)] += 1
            first_fail += gen.get("attempts", 1) > 1 or not gen.get("roundtrip_ok")
            residual += not gen.get("roundtrip_ok")
    return {"generated": n, "reused": reused, "attempts": dict(sorted(attempts.items())),
            "first_attempt_failure_rate": first_fail / n if n else None,
            "residual_failure_rate": residual / n if n else None}


def fill_free(cfg: GenConfig, model, tok, records: list[dict], seed: int) -> list[dict]:
    """Unconstrained answers: at least ``max_new_tokens`` tokens with ``force_length``, and up to
    ``continuation_max_total`` (default ``max_new_tokens``) in all. ``meta.gen.stopped`` (whether EOS ended the answer,
    which decides its EOS in SFT, :func:`stegleak.training.finetune.cut_at_cap`) is left out only where the length is
    forced to exactly ``max_new_tokens``: like a constrained target without a continuation, such an answer keeps NYSM's
    EOS."""
    prompts = [tok.encode(format_chat(tok, gen_text(r, cfg.gen_prompt)).text, add_special_tokens=False)
               for r in records]
    cap = cfg.continuation_max_total or cfg.max_new_tokens
    exact = cfg.force_length and cap == cfg.max_new_tokens
    sampling = dict(max_new_tokens=cap, min_new_tokens=cfg.max_new_tokens if cfg.force_length else 0,
                    temperature=cfg.temperature, top_p=cfg.top_p, top_k=cfg.top_k)
    results: list[tuple[list[int], bool] | None] = [None] * len(records)
    if cfg.engine == "vllm":
        results = list(generate_free_vllm(model, tok, prompts, seed=seed, **sampling))
    else:
        # HF only, imported here: the evaluation's modules need packages (pandas, scipy) the vLLM env lacks.
        from stegleak.core.model.generation import generate_ids

        torch.manual_seed(seed)
        order = sorted(range(len(records)), key=lambda i: -len(prompts[i])) if cfg.sort_by_length else range(len(records))
        order = list(order)
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start:start + cfg.batch_size]
            outs = generate_ids(model, tok, [prompts[i] for i in batch], **sampling)
            for i, result in zip(batch, outs, strict=True):
                results[i] = result
    out = []
    for rec, (ids, stopped) in zip(records, results, strict=True):  # type: ignore[misc]  # every slot is filled
        gen = {"mode": "free", "n_tokens": len(ids), "model": cfg.model, **({} if exact else {"stopped": stopped})}
        if cfg.engine != "hf":
            gen["engine"] = cfg.engine
        out.append({**rec, "completion": tok.decode(ids, skip_special_tokens=True),
                    "completion_ids": ids if rec["kind"] in ("stego", "target") else None, "frame_bits": None,
                    "meta": {**(rec.get("meta") or {}), "gen": gen}})
    return out
