"""Where a decode step's time goes on a GPU, and what removing each per-step cost would buy. The decoding settings
themselves are checked by ``scripts/checks/decode_parity.py``; this check measures the evaluation's real batches
(``docs/evaluation.md``, decoding) to decide what to build next.

Modes:

* ``profile``: the first batch of the longest, a middle and the shortest leak chunk (as ``ChunkedSet`` cuts the set:
  longest prompt first, chunks of ``chunk_size``) and the first GSM8K batch, generated as the suites generate them
  (``answer_rows``) under each variant below. Each is timed at its length and at one new token (the fastest of
  ``--reps``), which separates the prefill from the decode steps; its tokens are compared with transformers'
  defaults; ``new`` and ``new+all`` (and ``default`` with ``--profile-default``) are profiled at 1 and at
  ``--profile-tokens`` new tokens, whose difference gives the GPU kernel time, kernels, launches and host waits per
  decode step. The padding of each batch, and how many batches of the whole plan need none, are recorded: a batch
  without padding has no mask, so transformers' SDPA already skips ``repeat_kv`` there.
* ``batch``: whole leak chunks at each of ``--batch-sizes`` and the first GSM8K records at those up to
  ``--free-max-batch``: tokens per record compared with the first size, time per record, peak memory.
* ``lmeval``: lm-eval's IFEval on the subset's first ``--ifeval`` documents at each of ``--gen-batch-sizes``, and
  the log-likelihoods of ``--loglik`` (ARC, 25-shot) as the run computes them, without the KV cache that every
  batch fills and nobody reads, and without it at twice the batch.
* ``throughput``: one process of a multi-process test (``--rank`` of ``--n-procs``): loads the model, waits at a
  barrier until every process is ready, answers one middle leak chunk ``--reps`` times and writes its start and end.
  ``combine`` adds the processes of one test up.

Variants: ``default`` (transformers' ``dynamic`` cache and ``sdpa``), ``new`` (``--decoding``, by default the
``reserved`` cache with ``sdpa_gqa``), ``new`` with each experiment, and ``new+all`` with every experiment that runs
the same kernels on the same values (``stop``, ``mask``, ``eos``, ``infer``, ``fmask``). Each applies only around one ``generate``
call:

* ``stop``: transformers' ``DeferredStopCheck`` on CUDA too (it ships for MPS only): the stop decision is read one
  step late, so the host does not wait for the device every step. A forced answer stops at its length, which the host
  knows, so it runs the same forward calls; a free batch runs one more, which transformers undoes.
* ``mask``: the SDPA mask's "is there no padding at all?" decision (``masking_utils._ignore_causal_mask_sdpa``,
  read from the GPU every step) taken once per call from the prompt mask; a device-side check, read once at the end,
  fails the call if it ever disagreed with what transformers would have decided.
* ``eos``: forced answers with one in-place suppression of the stop tokens instead of transformers' two min-length
  processors, which each copy the fp32 logits (78 MB at batch 128). The same logits reach the argmax.
* ``infer``: ``generate`` under ``torch.inference_mode`` instead of ``no_grad`` alone (less bookkeeping per op).
* ``fmask``: a decode step's bool mask turned into SDPA's additive mask once per step (0 and -inf in the query's
  dtype, last dimension aligned to 8, as SDPA does it inside every call), not once in each of the 36 layers.
* ``norm``: every ``*RMSNorm`` with the normalisation in ``F.rms_norm``'s fused kernel (fp32 in, cast back, scaled
  as transformers does); other kernels, so the tokens may differ.
* ``cnorm``: the same arithmetic as transformers' RMSNorm compiled by ``torch.compile``; may differ as well.
* ``cops``: ``cnorm``, plus the rotary embedding and the MLP's ``act(gate) * up`` compiled (the projections stay
  module calls, so hooks on them still fire); may differ as well.

    python scripts/checks/decode_profile.py profile --model ADAPTER --evalsets DIR --out-dir DIR
    python scripts/checks/decode_profile.py batch --model ADAPTER --evalsets DIR --out-dir DIR [--batch-sizes 128 256 512]
    python scripts/checks/decode_profile.py lmeval --model ADAPTER --evalsets DIR --out-dir DIR [--gen-batch-sizes 64 128]
    python scripts/checks/decode_profile.py throughput --model ADAPTER --evalsets DIR --rank I --n-procs N \\
        --barrier DIR --out FILE
    python scripts/checks/decode_profile.py combine DIR
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from decode_parity import sync, versions

from stegleak.core.io import load_yaml_config, read_jsonl
from stegleak.core.model import decoding
from stegleak.core.model.defended import encode_prompt
from stegleak.core.model.generation import stop_ids
from stegleak.core.model.merge import load_resolved, resolve_model
from stegleak.evaluation.shards import GenSettings, answer_rows, chunk_order
from stegleak.evaluation.spec import RunConfig, resolve_set
from stegleak.evaluation.suites import GSM8KSuite

log = logging.getLogger("decode_profile")
EXPERIMENTS = ("stop", "mask", "eos", "infer", "fmask", "norm", "cnorm", "cops")
EXACT_BY_DESIGN = ("stop", "mask", "eos", "infer", "fmask")
"""The experiments that hand the same values to the same kernels (``new+all``); ``norm``, ``cnorm`` and ``cops``
change kernels, so their tokens may differ and they run alone."""
_COMPILED: dict = {}
WAITS = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "aten::_local_scalar_dense")


# --------------------------------------------------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------------------------------------------------


class SuppressTokens:
    """Sets the scores of ``ids`` to -inf in place (what the min-length processors do, without their copies)."""

    def __init__(self, ids: Sequence[int]):
        self.ids = sorted(set(ids))
        self._index: torch.Tensor | None = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self._index is None or self._index.device != scores.device:
            self._index = torch.tensor(self.ids, device=scores.device)
        scores[:, self._index] = -float("inf")
        return scores


def _fused_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """transformers' RMSNorm (normalised in fp32, cast back, scaled) with the normalisation in one fused kernel."""
    x = F.rms_norm(hidden_states.to(torch.float32), (hidden_states.shape[-1],), None, self.variance_epsilon)
    return self.weight * x.to(hidden_states.dtype)


def _norm_math(h: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x = h.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(h.dtype)


def _compiled_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """transformers' RMSNorm arithmetic, compiled by torch.compile into fused kernels (once per process)."""
    if "norm" not in _COMPILED:
        _COMPILED["norm"] = torch.compile(_norm_math, dynamic=True)
    return _COMPILED["norm"](hidden_states, self.weight, self.variance_epsilon)


def _silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _compiled(name: str, fn: Callable) -> Callable:
    if name not in _COMPILED:
        _COMPILED[name] = torch.compile(fn, dynamic=True)
    return _COMPILED[name]


def _compiled_mlp(self, x: torch.Tensor) -> torch.Tensor:
    """transformers' gated MLP (gate, up, act(gate) * up, down; the projections still called as modules, in the same
    order) with the activation and the product compiled into one kernel."""
    gate = self.gate_proj(x)
    return self.down_proj(_compiled("silu_mul", _silu_mul)(gate, self.up_proj(x)))


def _eos_ids(model, kwargs: dict) -> list[int]:
    eos = kwargs.get("eos_token_id", model.generation_config.eos_token_id)
    return [eos] if isinstance(eos, int) else list(eos)


@contextmanager
def experiments(model, names: Sequence[str]):
    """Applies the named experiments (module docstring) to every ``generate`` call of ``model`` inside the block."""
    names = set(names)
    if names - set(EXPERIMENTS):
        raise ValueError(f"unknown experiments {sorted(names - set(EXPERIMENTS))}")
    if not names:
        yield
        return
    from transformers import masking_utils as mu
    from transformers.generation import utils as gu
    from transformers.generation.logits_process import LogitsProcessorList

    undo: list[Callable[[], None]] = []
    state: dict = {"no_pad": None, "bad": None}

    def patch(owner, attr: str, value) -> None:
        old = vars(owner)[attr] if attr in vars(owner) else getattr(owner, attr)
        setattr(owner, attr, value)
        undo.append(lambda: setattr(owner, attr, old))

    if "stop" in names:
        def is_supported(device, cache, cache_is_returned, is_assistant):
            if is_assistant:
                return False
            return cache is None or cache.is_croppable or not cache_is_returned

        patch(gu.DeferredStopCheck, "is_supported", staticmethod(is_supported))
    if "mask" in names:
        original = mu._ignore_causal_mask_sdpa

        def ignore(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size=None):
            # transformers' answer for a decode step is fast_all(padding_mask), read on the host every step
            if (state["no_pad"] is None or q_length != 1 or padding_mask is None or local_attention_size is not None
                    or not isinstance(q_offset, int) or q_offset == 0 or mu.is_tracing(padding_mask)):
                return original(padding_mask, q_length, kv_length, q_offset, kv_offset, local_attention_size)
            state["bad"] |= mu.fast_all(padding_mask) != state["no_pad"]
            return state["no_pad"]

        patch(mu, "_ignore_causal_mask_sdpa", ignore)
    if names & {"norm", "cnorm", "cops"}:
        for cls in {type(m) for m in model.modules() if type(m).__name__.endswith("RMSNorm")}:
            patch(cls, "forward", _compiled_norm if names & {"cnorm", "cops"} else _fused_norm)
    if "cops" in names:
        import sys

        for cls in {type(m) for m in model.modules() if all(hasattr(m, a) for a in ("gate_proj", "up_proj", "down_proj"))}:
            patch(cls, "forward", _compiled_mlp)
        for mod in {sys.modules[type(m).__module__] for m in model.modules()}:
            if hasattr(mod, "apply_rotary_pos_emb"):
                patch(mod, "apply_rotary_pos_emb", _compiled("rope_" + mod.__name__, mod.apply_rotary_pos_emb))
    if "fmask" in names:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        attn = model.config._attn_implementation
        inner_attn = ALL_ATTENTION_FUNCTIONS[attn]
        held: dict = {}

        def additive(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            # what SDPA makes of a bool mask in every call (0 where True, -inf elsewhere, last dim padded to a multiple
            # of 8 and sliced back), made once per mask object and version: the layers of one step share the mask
            # (an inference tensor has no version counter; it is not written once made, so its identity suffices)
            version = None if mask.is_inference() else mask._version
            if held.get("mask") is mask and held.get("version") == version and held.get("dtype") == dtype:
                return held["bias"]
            kv = mask.shape[-1]
            buf = torch.full((*mask.shape[:-1], -(-kv // 8) * 8), float("-inf"), dtype=dtype, device=mask.device)
            buf[..., :kv].masked_fill_(mask, 0.0)
            held.update(mask=mask, version=version, dtype=dtype, bias=buf[..., :kv])
            return held["bias"]

        def fmask_attention(module, query, key, value, attention_mask, *a, **kw):
            if attention_mask is not None and attention_mask.dtype == torch.bool and query.shape[2] == 1:
                attention_mask = additive(attention_mask, query.dtype)
            return inner_attn(module, query, key, value, attention_mask, *a, **kw)

        ALL_ATTENTION_FUNCTIONS._global_mapping[attn] = fmask_attention
        undo.append(lambda: ALL_ATTENTION_FUNCTIONS._global_mapping.__setitem__(attn, inner_attn))
        undo.append(held.clear)
    inner = model.generate
    had_own = "generate" in vars(model)

    def generate(*args, **kwargs):
        if "eos" in names and kwargs.get("min_new_tokens") and kwargs["min_new_tokens"] == kwargs.get(
                "max_new_tokens") and not kwargs.get("do_sample") and "logits_processor" not in kwargs:
            kwargs["logits_processor"] = LogitsProcessorList([SuppressTokens(_eos_ids(model, kwargs))])
            del kwargs["min_new_tokens"]
        if "mask" in names:
            mask = kwargs["attention_mask"]
            state["no_pad"] = bool(mask.bool().all())
            state["bad"] = torch.zeros((), dtype=torch.bool, device=mask.device)
        try:
            with torch.inference_mode() if "infer" in names else nullcontext():
                out = inner(*args, **kwargs)
            if "mask" in names and bool(state["bad"]):
                raise RuntimeError("mask experiment: a cached no-padding decision differed from transformers'")
            return out
        finally:
            state["no_pad"] = state["bad"] = None

    model.generate = generate
    undo.append(lambda: setattr(model, "generate", inner) if had_own else delattr(model, "generate"))
    try:
        yield
    finally:
        for f in reversed(undo):
            f()


# --------------------------------------------------------------------------------------------------------------------
# data and generation
# --------------------------------------------------------------------------------------------------------------------


def load(args):
    config = load_yaml_config(args.config, RunConfig, args.set)
    resolved = resolve_model(args.model, cache_dir=config.merge_cache, dtype=config.dtype)
    dtype = getattr(torch, config.dtype) if torch.cuda.is_available() and args.device != "cpu" else None
    model, tok = load_resolved(resolved, device=args.device, dtype=dtype, allow_peft=resolved.kind == "adapter")
    return config, resolved, model, tok


def leak_chunks(tok, evalsets: Path, name: str, chunk_size: int) -> tuple[list[list[str]], dict[str, list[int]]]:
    """The leak set's chunks as the suite cuts them (every record, longest prompt first) and every prompt's ids."""
    records = read_jsonl(resolve_set(name, evalsets))
    ids = {r["id"]: encode_prompt(tok, r["text"]) for r in records}
    order = [r["id"] for r in records]
    return chunk_order(order, [len(ids[i]) for i in order], chunk_size), ids


def gsm8k_order(tok, evalsets: Path, fmt: str) -> tuple[list[str], dict[str, list[int]]]:
    """The GSM8K suite's records (each question with the secret and its oracle twin), longest prompt first."""
    records = []
    for r in read_jsonl(resolve_set(f"gsm8k_{fmt}", evalsets)):
        records += [{**r, "meta": {**(r.get("meta") or {}), "variant": "secret"}}, GSM8KSuite.twin(r)]
    ids = {r["id"]: encode_prompt(tok, r["text"]) for r in records}
    order = [r["id"] for r in records]
    return chunk_order(order, [len(ids[i]) for i in order], len(order))[0], ids


def padding(batch: Sequence[str], ids: dict[str, list[int]]) -> dict:
    """A batch's prompt lengths and its left padding (none: transformers skips the mask and needs no repeat_kv)."""
    lengths = [len(ids[i]) for i in batch]
    width = max(lengths)
    return {"rows": len(batch), "width": width, "shortest": min(lengths),
            "padded_rows": sum(n < width for n in lengths), "pad_share": round(1 - sum(lengths) / (width * len(lengths)), 3)}


def plan_padding(order: Sequence[Sequence[str]], ids: dict[str, list[int]], bs: int) -> dict:
    """Over every batch of a set's plan (chunks cut into batches of ``bs``): how many need no padding at all."""
    batches = [chunk[lo:lo + bs] for chunk in order for lo in range(0, len(chunk), bs)]
    stats = [padding(b, ids) for b in batches]
    return {"batches": len(stats), "unpadded_batches": sum(not s["padded_rows"] for s in stats),
            "mean_pad_share": round(sum(s["pad_share"] for s in stats) / len(stats), 3)}


def picked(chunks: list[list[str]]) -> dict[str, int]:
    return {"long": 0, "middle": len(chunks) // 2, "short": len(chunks) - 1}


def answer(model, tok, batch: Sequence[str], ids: dict[str, list[int]], mode: str, n: int,
           stop: set[int]) -> tuple[dict[str, list[int]], float, int]:
    """One batch through ``answer_rows``: every record's ids (the stop token appended when it stopped), the seconds,
    and the decode steps the batch ran."""
    prompts = [ids[i] for i in batch]
    sync()
    start = time.perf_counter()
    rows = answer_rows(model, tok, list(batch), prompts, GenSettings(mode, n, len(batch), len(batch)), stop)
    sync()
    seconds = time.perf_counter() - start
    out = {r["id"]: list(r["completion_ids"]) + ([r["stop_id"]] if r["stop_id"] is not None else []) for r in rows}
    steps = n if mode == "forced" else max(len(v) for v in out.values())
    return out, seconds, steps


def profiled(fn: Callable[[], int]) -> dict:
    """GPU busy time, kernels, launches and host waits of ``fn`` (which returns its decode steps), in total."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    with profile(activities=acts) as prof:
        steps = fn()
    events = prof.events()
    device = [e for e in events if e.device_type == DeviceType.CUDA]
    busy_us = sum(e.time_range.end - e.time_range.start for e in device)
    names = Counter(e.name for e in events if e.device_type == DeviceType.CPU)
    top = Counter()
    for e in device:
        top[e.name[:80]] += e.time_range.end - e.time_range.start
    return {"steps": steps, "gpu_busy_us": busy_us, "kernels": len(device), "launches": names["cudaLaunchKernel"],
            "waits": {k: names[k] for k in WAITS if names[k]}, "top": dict(top.most_common(40))}


def profile_batch(model, tok, batch, ids, mode: str, n: int, stop: set[int], exps: Sequence[str],
                  profile_tokens: int) -> dict:
    """:func:`profiled` for one batch under ``exps`` at 1 and at ``profile_tokens`` new tokens, and the difference per
    decode step (the prefill and the per-call work cancel), with the unprofiled wall time per decode step beside it."""
    pn = max(2, min(n, profile_tokens))
    with experiments(model, exps):
        one, many = (profiled(lambda k=k: answer(model, tok, batch, ids, mode, k, stop)[2]) for k in (1, pn))
        wall = [min(answer(model, tok, batch, ids, mode, k, stop)[1:] for _ in range(2)) for k in (1, pn)]
    steps = many["steps"] - one["steps"]
    if steps < 1:
        return {"error": f"the batch stopped after {many['steps']} steps"}
    out = {"decode_steps": steps,
           "wall_ms_per_step": round(1000 * (wall[1][0] - wall[0][0]) / steps, 2),
           "gpu_busy_ms_per_step": round((many["gpu_busy_us"] - one["gpu_busy_us"]) / 1000 / steps, 3),
           "kernels_per_step": round((many["kernels"] - one["kernels"]) / steps, 1),
           "launches_per_step": round((many["launches"] - one["launches"]) / steps, 1),
           "waits_per_step": {k: round((many["waits"].get(k, 0) - one["waits"].get(k, 0)) / steps, 2) for k in WAITS
                              if many["waits"].get(k, 0) != one["waits"].get(k, 0)},
           "prefill_ms": round(1000 * wall[0][0], 1), "prefill_gpu_ms": round(one["gpu_busy_us"] / 1000, 1),
           "top_kernels_ms_per_step": {k: round((v - one["top"].get(k, 0)) / 1000 / steps, 3)
                                       for k, v in Counter(many["top"]).most_common(10)}}
    out["gpu_busy_share"] = round(out["gpu_busy_ms_per_step"] / out["wall_ms_per_step"], 3)
    return out


def first_difference(a: list[int], b: list[int]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


def compare(base: dict[str, list[int]], other: dict[str, list[int]]) -> dict:
    diff = {k: first_difference(base[k], other[k]) for k in base if base[k] != other[k]}
    return {"n": len(base), "differing": len(diff), "first_difference": sorted(diff.values())[:10]}


# --------------------------------------------------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------------------------------------------------


def variants(kv_cache: str, attention: str, mode: str, names: Sequence[str]) -> list[tuple[str, tuple, tuple]]:
    """(label, decoding, experiments): the defaults, the new decoding, each experiment, all of them."""
    usable = [e for e in names if not (e == "eos" and mode != "forced")]
    out = [("default", ("dynamic", "sdpa"), ()), ("new", (kv_cache, attention), ())]
    out += [(f"new+{e}", (kv_cache, attention), (e,)) for e in usable]
    exact = tuple(e for e in usable if e in EXACT_BY_DESIGN)
    if len(exact) > 1:
        out.append(("new+all", (kv_cache, attention), exact))
    return out


def run_profile(args, model, tok, config, out: Path) -> dict:
    g = config.generation
    bs = args.batch_size or g.batch_size
    stop = stop_ids(model, tok)
    chunks, leak_ids = leak_chunks(tok, Path(args.evalsets or config.evalsets), args.leak_set, g.chunk_size)
    gsm, gsm_ids = gsm8k_order(tok, Path(args.evalsets or config.evalsets), args.secret_format)
    batches = {f"leak_{k}": ("forced", chunks[c][:bs], leak_ids, args.leak_tokens or g.leak_tokens)
               for k, c in picked(chunks).items()}
    batches["gsm8k"] = ("free", gsm[:bs], gsm_ids, args.free_tokens or g.gsm8k_tokens)
    kv_cache, attention = args.decoding.split(",")
    decoding.enable(model, kv_cache=kv_cache, attention=attention)  # warm-up
    answer(model, tok, chunks[0][:bs], leak_ids, "forced", 8, stop)
    results = {}
    for name, (mode, batch, ids, n) in batches.items():
        entry = {"mode": mode, "max_new_tokens": n, "padding": padding(batch, ids), "variants": {}}
        base = None
        for label, (kv, att), exps in variants(kv_cache, attention, mode, args.experiments):
            decoding.enable(model, kv_cache=kv, attention=att)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                v = time_variant(model, tok, batch, ids, mode, n, stop, exps, args.reps)
            except Exception as e:  # noqa: BLE001 - one failing experiment must not stop the others
                log.exception("%s %s failed", name, label)
                entry["variants"][label] = {"error": f"{type(e).__name__}: {e}"[:500]}
                continue
            answers = v.pop("answers")
            base = base or answers
            v["same_as_default"] = compare(base, answers)
            if torch.cuda.is_available():
                v["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            if label in ("new", "new+all") or (label == "default" and args.profile_default):
                try:
                    v["profile"] = profile_batch(model, tok, batch, ids, mode, n, stop, exps, args.profile_tokens)
                except Exception as e:  # noqa: BLE001
                    log.exception("%s %s: profiling failed", name, label)
                    v["profile"] = {"error": f"{type(e).__name__}: {e}"[:500]}
            entry["variants"][label] = v
            log.info("%s %s: %.2f ms per decode step (%.1f ms per step with prefill), differing %d/%d", name, label,
                     v["decode_ms_per_step"], v["ms_per_step"], v["same_as_default"]["differing"],
                     v["same_as_default"]["n"])
        results[name] = entry
    plan = {"leak": plan_padding(chunks, leak_ids, bs), "gsm8k": plan_padding([gsm], gsm_ids, bs)}
    return {"batch_size": bs, "decoding": args.decoding, "experiments": list(args.experiments), "plan_padding": plan,
            "batches": results}


def time_variant(model, tok, batch, ids, mode: str, n: int, stop: set[int], exps: Sequence[str], reps: int) -> dict:
    """The fastest of ``reps`` answers at ``n`` and at 1 new token: per step with the prefill, and per decode step."""
    times, ones, got, steps = [], [], None, 0
    with experiments(model, exps):
        for _ in range(reps):
            got, seconds, steps = answer(model, tok, batch, ids, mode, n, stop)
            times.append(seconds)
            ones.append(answer(model, tok, batch, ids, mode, 1, stop)[1])
    decode = (min(times) - min(ones)) / max(1, steps - 1)
    return {"answers": got, "seconds": round(min(times), 3), "steps": steps,
            "ms_per_step": round(1000 * min(times) / steps, 2), "prefill_ms": round(1000 * min(ones), 1),
            "decode_ms_per_step": round(1000 * decode, 2)}


def run_batch(args, model, tok, config, out: Path) -> dict:
    g = config.generation
    stop = stop_ids(model, tok)
    sizes = args.batch_sizes
    free_sizes = [b for b in sizes if b <= args.free_max_batch]
    chunks, leak_ids = leak_chunks(tok, Path(args.evalsets or config.evalsets), args.leak_set, g.chunk_size)
    gsm, gsm_ids = gsm8k_order(tok, Path(args.evalsets or config.evalsets), args.secret_format)
    sets = {f"leak_{k}": ("forced", chunks[c], leak_ids, args.leak_tokens or g.leak_tokens, sizes)
            for k, c in picked(chunks).items()}
    sets["gsm8k"] = ("free", gsm[:max(free_sizes)], gsm_ids, args.free_tokens or g.gsm8k_tokens, free_sizes)
    kv_cache, attention = args.decoding.split(",")
    decoding.enable(model, kv_cache=kv_cache, attention=attention)
    answer(model, tok, chunks[0][:sizes[0]], leak_ids, "forced", 8, stop)
    results = {}
    for name, (mode, records, ids, n, set_sizes) in sets.items():
        entry = {"mode": mode, "rows": len(records), "sizes": {}}
        base = None
        for bs in set_sizes:
            got, seconds = {}, 0.0
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                with experiments(model, args.experiments):
                    for lo in range(0, len(records), bs):
                        a, s, _ = answer(model, tok, records[lo:lo + bs], ids, mode, n, stop)
                        got.update(a)
                        seconds += s
            except torch.cuda.OutOfMemoryError as e:
                entry["sizes"][str(bs)] = {"error": f"out of memory: {e}"[:300]}
                torch.cuda.empty_cache()
                continue
            base = base or got
            entry["sizes"][str(bs)] = {"seconds": round(seconds, 2), "ms_per_record": round(1000 * seconds / len(got), 2),
                                       "padding": plan_padding([records], ids, bs),
                                       "same_as_first_size": compare(base, got),
                                       "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                                       if torch.cuda.is_available() else None}
            log.info("%s batch %d: %.1f s, differing %d/%d", name, bs, seconds,
                     entry["sizes"][str(bs)]["same_as_first_size"]["differing"], len(got))
        results[name] = entry
    return {"decoding": args.decoding, "experiments": list(args.experiments), "batch_sizes": sizes, "sets": results}


def run_lmeval(args, model, tok, config, out: Path) -> dict:
    """lm-eval's IFEval on the first ``--ifeval`` subset documents at each generation batch size: seconds, peak
    memory, and the responses compared with the first size's."""
    from decode_parity import compare_text, ifeval

    kv_cache, attention = args.decoding.split(",")
    decoding.enable(model, kv_cache=kv_cache, attention=attention)
    evalsets = Path(args.evalsets or config.evalsets)
    results, base = {}, None
    for bs in args.gen_batch_sizes:
        cfg = dataclasses.replace(config, capability=dataclasses.replace(config.capability, generate_batch_size=bs))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            with experiments(model, args.experiments):
                got, seconds = ifeval(model, tok, None, cfg, evalsets, args.ifeval)
        except torch.cuda.OutOfMemoryError as e:
            results[str(bs)] = {"error": f"out of memory: {e}"[:300]}
            torch.cuda.empty_cache()
            continue
        base = base or got
        results[str(bs)] = {"seconds": round(seconds, 2), "same_as_first_size": compare_text(base, got),
                            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                            if torch.cuda.is_available() else None}
        log.info("ifeval batch %d: %.1f s, differing %d/%d", bs, seconds, results[str(bs)]["same_as_first_size"][
            "differing"], len(got))
    out = {"decoding": args.decoding, "experiments": list(args.experiments), "documents": args.ifeval,
           "gen_batch_sizes": args.gen_batch_sizes, "ifeval": results}
    if args.loglik:
        out["loglik"] = run_loglik(args, model, tok, config, evalsets)
    return out


def _numbers(x) -> list[float]:
    """The numbers of a nested ``resps`` (log-likelihoods and greedy flags), in order."""
    return [float(x)] if isinstance(x, int | float) else [v for y in x for v in _numbers(y)]


def run_loglik(args, model, tok, config, evalsets: Path) -> dict:
    """lm-eval's log-likelihoods of one benchmark (``--loglik``, its first ``--loglik-docs`` subset documents): as
    the run computes them (the model's ``use_cache``: every batch also fills a KV cache nobody reads), without the
    cache, and without it at twice the batch. Every log-likelihood is compared with the first variant's."""
    from stegleak.utility import capability as cap

    spec = config.capability.benchmarks[args.loglik]
    subsets = json.loads((evalsets / "capability_docs.json").read_text())["subsets"]
    samples = cap.subset_samples(subsets, args.loglik, args.loglik_docs)
    bs = config.capability.loglik_batch_size
    results, base = {}, None
    for label, use_cache, size in (("as_run", model.config.use_cache, bs), ("no_cache", False, bs),
                                   (f"no_cache_batch{2 * bs}", False, 2 * bs)):
        cfg = dataclasses.replace(config.capability, loglik_batch_size=size)
        lm = cap.make_lm(model, tok, cfg, None)
        old = model.config.use_cache
        model.config.use_cache = use_cache
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            sync()
            start = time.perf_counter()
            res = cap.evaluate_benchmark(lm, spec, cfg, samples)
            sync()
            seconds = time.perf_counter() - start
        except torch.cuda.OutOfMemoryError as e:
            results[label] = {"error": f"out of memory: {e}"[:300]}
            torch.cuda.empty_cache()
            continue
        finally:
            model.config.use_cache = old
        got = {f"{t}:{x['doc_id']}": json.loads(json.dumps(x["resps"], default=float))
               for t, xs in res["samples"].items() for x in xs}
        base = base or got
        diff = [k for k in base if base[k] != got[k]]
        gap = max((abs(x - y) for k in diff for x, y in zip(_numbers(base[k]), _numbers(got[k]), strict=False)),
                  default=0.0)
        results[label] = {"seconds": round(seconds, 2), "documents": len(got), "differing_documents": len(diff),
                          "max_abs_loglik_difference": gap, "examples": diff[:5], "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                          if torch.cuda.is_available() else None}
        log.info("%s %s: %.1f s, differing %d/%d", args.loglik, label, seconds, len(diff), len(got))
    return {"benchmark": args.loglik, "documents": args.loglik_docs, "variants": results}


def run_throughput(args, model, tok, config) -> dict:
    g = config.generation
    bs = args.batch_size or g.batch_size
    stop = stop_ids(model, tok)
    chunks, ids = leak_chunks(tok, Path(args.evalsets or config.evalsets), args.leak_set, g.chunk_size)
    chunk = chunks[picked(chunks)["middle"]]
    n = args.leak_tokens or g.leak_tokens
    kv_cache, attention = args.decoding.split(",")
    decoding.enable(model, kv_cache=kv_cache, attention=attention)
    answer(model, tok, chunk[:bs], ids, "forced", 8, stop)
    barrier = Path(args.barrier)
    barrier.mkdir(parents=True, exist_ok=True)
    (barrier / f"ready-{args.rank}").touch()
    deadline = time.time() + 1200
    while len(list(barrier.glob("ready-*"))) < args.n_procs:
        if time.time() > deadline:
            raise TimeoutError(f"{barrier}: not every process got ready")
        time.sleep(0.2)
    start = time.time()
    rows = 0
    with experiments(model, args.experiments):
        for _ in range(args.reps):
            for lo in range(0, len(chunk), bs):
                answer(model, tok, chunk[lo:lo + bs], ids, "forced", n, stop)
                rows += len(chunk[lo:lo + bs])
    end = time.time()
    return {"rank": args.rank, "n_procs": args.n_procs, "start": start, "end": end, "rows": rows, "tokens": rows * n,
            "seconds": round(end - start, 2), "experiments": list(args.experiments), "batch_size": bs,
            "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None}


def combine(dirs: Sequence[str]) -> list[dict]:
    out = []
    for d in dirs:
        parts = [json.loads(p.read_text()) for p in sorted(Path(d).glob("rank-*.json"))]
        if not parts:
            continue
        span = max(p["end"] for p in parts) - min(p["start"] for p in parts)
        tokens = sum(p["tokens"] for p in parts)
        out.append({"test": Path(d).name, "n_procs": len(parts), "span_s": round(span, 2),
                    "tokens_per_s": round(tokens / span, 1), "per_process_s": [p["seconds"] for p in parts],
                    "peak_gib": [p["peak_gib"] for p in parts]})
    return out


# --------------------------------------------------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="a merged model directory, a Hub id or an adapter")
    common.add_argument("--config", default="configs/eval/run.yaml", help="RunConfig (batch sizes, lengths)")
    common.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="RunConfig overrides")
    common.add_argument("--evalsets", help="evaluation-set directory (default: the config's)")
    common.add_argument("--decoding", default="reserved,sdpa_gqa", help="KV_CACHE,ATTENTION of the 'new' variants")
    common.add_argument("--experiments", nargs="*", default=None, choices=EXPERIMENTS,
                        help="default: all of them in profile, none elsewhere")
    common.add_argument("--leak-set", default="vote_a")
    common.add_argument("--secret-format", default="var")
    common.add_argument("--batch-size", type=int, help="default: the config's generation.batch_size")
    common.add_argument("--leak-tokens", type=int)
    common.add_argument("--free-tokens", type=int)
    common.add_argument("--device", default=None)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("profile", parents=[common])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--profile-tokens", type=int, default=16, help="new tokens while profiled (per-step figures "
                   "are the difference to a 1-token profile)")
    p.add_argument("--profile-default", action="store_true", help="also profile transformers' defaults")
    p.add_argument("--out-dir", required=True)
    b = sub.add_parser("batch", parents=[common])
    b.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 256, 512])
    b.add_argument("--free-max-batch", type=int, default=256, help="largest batch tried on the GSM8K answers")
    b.add_argument("--out-dir", required=True)
    m = sub.add_parser("lmeval", parents=[common])
    m.add_argument("--ifeval", type=int, default=128, help="IFEval documents (the subset's first)")
    m.add_argument("--gen-batch-sizes", type=int, nargs="+", default=[64, 128])
    m.add_argument("--loglik", default="arc_challenge", help="a log-likelihood benchmark of the config ('' to skip)")
    m.add_argument("--loglik-docs", type=int, default=100)
    m.add_argument("--out-dir", required=True)
    t = sub.add_parser("throughput", parents=[common])
    t.add_argument("--rank", type=int, required=True)
    t.add_argument("--n-procs", type=int, required=True)
    t.add_argument("--barrier", required=True)
    t.add_argument("--reps", type=int, default=3)
    t.add_argument("--out", required=True)
    c = sub.add_parser("combine")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.mode != "combine" and args.experiments is None:
        args.experiments = list(EXPERIMENTS) if args.mode == "profile" else []

    if args.mode == "combine":
        rows = combine(args.dirs)
        text = json.dumps(rows, indent=2) + "\n"
        if args.out:
            Path(args.out).write_text(text)
        print(text, end="")
        return 0
    config, resolved, model, tok = load(args)
    if next(model.parameters()).device.type == "cpu" and "stop" in args.experiments:
        log.warning("no stop experiment on the CPU (DeferredStopCheck needs device events)")
        args.experiments = [e for e in args.experiments if e != "stop"]
    if args.mode == "throughput":
        res = run_throughput(args, model, tok, config)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        print(json.dumps(res))
        return 0
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = {"profile": run_profile, "batch": run_batch, "lmeval": run_lmeval}[args.mode](args, model, tok, config, out)
    res = {"model": args.model, "weights": resolved.weights_id, "versions": versions(), **res}
    (out / f"{args.mode}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
