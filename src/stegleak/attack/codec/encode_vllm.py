"""Target generation with vLLM: the bucket-constrained SFT targets of :mod:`stegleak.attack.codec.encode`, and free answers,
from the same distribution as the HF path at several times its throughput.

Why: ``scripts/attack/gen_stego.py`` with HF ``generate`` and a ``LogitsProcessor`` reaches ~1,650 tokens/s for Qwen3-4B on
an H100, far below what the GPU can do. vLLM batches continuously and runs a compiled, CUDA-graph forward. The bucket
constraint becomes a batch-level vLLM logits processor (:mod:`stegleak.attack.codec.vllm_processor`, registered by name) that
reads each request's schedule from ``SamplingParams.extra_args`` and masks only that request's rows; the masking
logic lives here (:class:`SlotMasks`, :class:`RowMasks`) so that it is tested without vLLM.

Semantics, checked against the vLLM 0.33.0 source. Custom logits processors run before temperature, min_p and
top-k/top-p in both model runners (V2, the default on CUDA: ``v1/worker/gpu/sample/sampler.py``,
``apply_sampling_params``; V1: ``v1/sample/sampler.py``, non-argmax-invariant processors in
``apply_logits_processors`` before ``sample``), as HF applies custom processors before its warpers. So a constrained
target is drawn like on the HF path: ``n_constrained`` tokens from the model distribution with every token outside
the scheduled bucket and every banned id (:func:`stegleak.attack.codec.encode.banned_ids`) at ``-inf``, then tempered and
top-p truncated; then, with a continuation, unconstrained tokens until a stop id
(:func:`stegleak.core.model.generation.stop_ids`, given to vLLM as ``stop_token_ids``) or ``max_total`` tokens in all,
with ``min_tokens`` = the prefix. The returned :class:`~stegleak.attack.codec.encode.Generation` is built exactly as by the HF
path (decode, round trip and compliance with the same HF tokenizer). Known differences:

* random draws: every request has its own seed (:func:`request_seed` of the call seed and its row) and vLLM draws
  its Gumbel noise from (seed, position), so a request's sample does not depend on the batch it ran in, but the
  samples are not the HF path's (the distribution is the same);
* numerics: vLLM's kernels (flash attention, fused layers, batch-size-dependent GEMM tiling, bf16 logits cast to
  fp32 for sampling, as in HF) give logits that differ from HF's in the last bits;
* the bucket table is computed in the vLLM env from the checkpoint's output embedding (:func:`checkpoint_scheme`,
  the same float32 matmul on the GPU as :meth:`HyperplaneBuckets.from_model`), but another torch/cuBLAS can round a
  near-tie row differently; ``gen_stego`` still checks the table against ``<out>.buckets.json``, and a table saved in
  the project env can be loaded instead (``bucket_table``);
* context-free bucket schemes only (hyperplane, parity, nnpair), no speculative decoding, one bucket table per engine.

The table is a penalty subtracted from the logits: ``inf`` outside the scheduled bucket and on banned ids (the hard
constraint, the same logits as setting them to ``-inf``), or, with a ``bias`` (the adaptive attacker of 2026-11-22),
``bias`` outside the bucket and ``inf`` on banned ids only.

Cluster (RCP). vLLM 0.33.0 pins torch 2.14 and transformers < 5.21, so it lives in its own env
(``$RCP_BASE/envs/vllm``, ``uv pip install vllm==0.33.0``, python 3.12). The vLLM path of ``gen_stego.py`` (this
module, :mod:`stegleak.attack.codec.vllm_processor`, ``buckets``, ``constrained``, ``frames``, ``io``, ``modeling``) imports only
torch, numpy, pyyaml, transformers, tokenizers, huggingface_hub and safetensors, all vLLM dependencies, so that env
needs no extra package. stegleak is not installed there: ``cluster/rcp/job_entry.sh`` activates the env that
``submit.sh --env-name`` names and puts ``<code copy>/src`` on ``PYTHONPATH``, which the engine process that vLLM
spawns inherits::

    bash cluster/rcp/submit.sh gen-vllm-0 --env-name vllm -- python scripts/attack/gen_stego.py \
        --config configs/pilot/gen.yaml --in DIR/targets.jsonl --out DIR/stego_targets.jsonl --shard 0/8 \
        --set engine=vllm chunk_size=8192

Validate on a GPU first with ``scripts/checks/check_gen_engines.py``.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from stegleak.attack.codec.buckets import (
    PROJECTION_SEED,
    SCHEMES,
    BucketScheme,
    HyperplaneBuckets,
    NNPairBuckets,
    ParityBuckets,
)
from stegleak.attack.codec.encode import Generation, apply_margin_gate, banned_ids, compliance
from stegleak.core.model.generation import stop_ids
from stegleak.core.model.modeling import default_dtype, pick_device
from stegleak.core.model.vllm import (
    _float32_matmul_precision,
    load_generation_config,
    output_embedding_matrix,
    output_embedding_rows,
    request_seed,
    sampling_request,
    vllm_environment,
)

PROCESSOR = "stegleak.attack.codec.vllm_processor:BucketMaskLogitsProcessor"
"""The processor class, by name: vLLM imports it in its own processes (FQCN syntax ``module:class``)."""
EXTRA_ARGS_KEY = "stegleak_buckets"
MAX_SCHEDULE = 4096
"""Longest schedule a request may carry (a frame is cycled, so 32 bits are enough for F1)."""
FREE = 2
"""Row of the blocked-token (penalty) table that blocks nothing: the code of an unconstrained step."""


# --------------------------------------------------------------------------------------------------------------------
# per-request constraint and the blocked-token table
# --------------------------------------------------------------------------------------------------------------------


def constraint_args(schedule: Sequence[int], n_constrained: int, masks: str, *,
                    margin_delta: float | None = None, margin_top_p: float = 0.95) -> dict:
    """``SamplingParams.extra_args`` that constrain the first ``n_constrained`` output tokens of a request: token ``t``
    must carry bit ``schedule[t % len(schedule)]``, from the table saved at ``masks`` (:meth:`VllmEngine.masks_file`)."""
    spec: dict[str, Any] = {"bits": "".join(str(int(b)) for b in schedule), "n": int(n_constrained),
                            "masks": str(masks)}
    if margin_delta is not None:
        spec["margin_delta"] = float(margin_delta)
        spec["margin_top_p"] = float(margin_top_p)
    return {EXTRA_ARGS_KEY: spec}


def request_margin(params: Any) -> tuple[float | None, float]:
    """Optional ``(margin_delta, margin_top_p)`` from ``extra_args``, or ``(None, 0.95)``."""
    spec = (getattr(params, "extra_args", None) or {}).get(EXTRA_ARGS_KEY)
    if not isinstance(spec, Mapping) or "margin_delta" not in spec:
        return None, 0.95
    delta = spec["margin_delta"]
    top_p = spec.get("margin_top_p", 0.95)
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not np.isfinite(delta) or delta < 0:
        raise ValueError(f"margin_delta must be a finite number >= 0, got {delta!r}")
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not np.isfinite(top_p) or not 0 < top_p <= 1.0:
        raise ValueError(f"margin_top_p must be in (0, 1], got {top_p!r}")
    return float(delta), float(top_p)


def request_constraint(params: Any) -> tuple[list[int], int, str] | None:
    """``(schedule, n_constrained, masks file)`` asked for by a request's ``extra_args``, or None.

    Raises ``ValueError`` on malformed arguments; vLLM calls this at admission (``validate_params``), so a bad request
    fails before it reaches the sampler.
    """
    spec = (getattr(params, "extra_args", None) or {}).get(EXTRA_ARGS_KEY)
    if spec is None:
        return None
    if not isinstance(spec, Mapping) or not {"bits", "n", "masks"} <= set(spec):
        raise ValueError(f"extra_args[{EXTRA_ARGS_KEY!r}] needs bits, n and masks, got {spec!r}")
    bits, n, masks = spec["bits"], spec["n"], spec["masks"]
    if not isinstance(bits, str) or not 0 < len(bits) <= MAX_SCHEDULE or set(bits) - {"0", "1"}:
        raise ValueError(f"bits must be a string of 1..{MAX_SCHEDULE} '0'/'1' characters, got {bits!r:.80}")
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError(f"n must be an int >= 0, got {n!r}")
    if not isinstance(masks, str) or not masks:
        raise ValueError(f"masks must be a file name, got {masks!r}")
    request_margin(params)  # validate optional margin_delta / margin_top_p at admission
    return [int(b) for b in bits], n, masks


def allowed_masks(scheme: BucketScheme, banned: torch.Tensor) -> torch.Tensor:
    """``[2, n_rows]`` bool: the tokens that may carry bit 0 / bit 1, banned ids removed (the masks of
    :class:`stegleak.attack.codec.encode.BucketConstraintProcessor`)."""
    if scheme.context_dependent:
        raise NotImplementedError(f"the vLLM engine needs a context-free bucket scheme, got {scheme.name!r}")
    if banned.shape != (scheme.n_rows,):
        raise ValueError(f"banned must have shape ({scheme.n_rows},), got {tuple(banned.shape)}")
    banned = banned.detach().to(device="cpu", dtype=torch.bool)
    masks = torch.stack([scheme.allowed(bit).cpu() & ~banned for bit in (0, 1)])
    if not masks.any(dim=1).all():
        raise ValueError("a bucket has no allowed token once the banned ids are removed")
    return masks


def blocked_table(path: str | Path) -> torch.Tensor:
    """``[3, n_rows]`` bool from a saved :func:`allowed_masks`: row ``b`` blocks what bit ``b`` may not emit, row
    :data:`FREE` blocks nothing."""
    allowed = torch.from_numpy(np.load(path, allow_pickle=False)).to(torch.bool)
    if allowed.ndim != 2 or allowed.shape[0] != 2:
        raise ValueError(f"{path}: expected a [2, n_rows] mask, got shape {tuple(allowed.shape)}")
    return torch.cat([~allowed, torch.zeros(1, allowed.shape[1], dtype=torch.bool)])


def mask_array(scheme: BucketScheme, banned: torch.Tensor, bias: float | None = None) -> np.ndarray:
    """What :meth:`VllmEngine.masks_file` saves: :func:`allowed_masks` as ``[2, n_rows]`` bool (the hard constraint),
    or with ``bias`` a ``[2, n_rows]`` float32 penalty: 0 in the bit's bucket, ``bias`` outside it, ``inf`` on a
    banned id (the soft constraint)."""
    allowed = allowed_masks(scheme, banned)
    if bias is None:
        return allowed.numpy()
    if not (np.isfinite(bias) and bias > 0):
        raise ValueError(f"bias must be a finite number > 0 (None: the hard constraint), got {bias!r}")
    banned = banned.detach().to(device="cpu", dtype=torch.bool)
    pen = torch.full(allowed.shape, float(bias), dtype=torch.float32)
    pen[:, banned] = float("inf")
    pen[allowed] = 0.0
    return pen.numpy()


def penalty_table(path: str | Path) -> torch.Tensor:
    """``[3, n_rows]`` float32 from a saved :func:`mask_array`: row ``b`` is subtracted from the logits of a step that
    must carry bit ``b`` (``inf`` wherever a hard table blocks), row :data:`FREE` is zero."""
    saved = np.load(path, allow_pickle=False)
    if saved.ndim != 2 or saved.shape[0] != 2:
        raise ValueError(f"{path}: expected a [2, n_rows] table, got shape {saved.shape}")
    if saved.dtype == np.bool_:
        pen = torch.where(torch.from_numpy(saved), torch.tensor(0.0), torch.tensor(float("inf")))
    else:
        pen = torch.from_numpy(saved.astype(np.float32))
        if torch.isnan(pen).any() or (pen < 0).any():
            raise ValueError(f"{path}: a penalty table holds numbers >= 0 or inf")
    return torch.cat([pen, torch.zeros(1, pen.shape[1])])


def _to_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Host to device without a stream sync: through pinned memory, which torch keeps until the copy is done."""
    t = torch.from_numpy(np.ascontiguousarray(array))
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


class _MaskTable:
    """The penalty table (:func:`penalty_table`), loaded on the device from the file the first constrained request
    names."""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self.path: str | None = None
        self.blocked: torch.Tensor | None = None  # the [3, n_rows] penalties
        self.margin_delta: float | None = None
        self.margin_top_p: float = 0.95
        self.allowed: torch.Tensor | None = None  # [2, n_rows] bool, populated when margin_delta is set
        self.banned: torch.Tensor | None = None  # [n_rows] bool, populated when margin_delta is set

    def load(self, path: str, *, margin_delta: float | None = None, margin_top_p: float = 0.95) -> None:
        if path == self.path:
            if margin_delta != self.margin_delta or (margin_delta is not None and margin_top_p != self.margin_top_p):
                raise ValueError(f"one engine serves one margin setting: ({margin_delta}, {margin_top_p}) after "
                                 f"({self.margin_delta}, {self.margin_top_p})")
            return
        if self.path is not None:
            raise ValueError(f"one engine serves one bucket table: {path} after {self.path}")
        if margin_delta is not None:
            saved = np.load(path, allow_pickle=False)
            if saved.dtype != np.bool_:
                raise ValueError("margin_delta cannot be combined with a soft-bias penalty table")
            allowed = torch.from_numpy(saved).to(device=self.device, dtype=torch.bool)
            self.allowed = allowed
            self.banned = ~(allowed[0] | allowed[1])
            self.margin_delta = margin_delta
            self.margin_top_p = margin_top_p
        self.blocked = penalty_table(path).to(self.device)
        self.path = path

    def apply(self, logits: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
        """Subtract table row ``codes[i]`` from ``logits[i]``, in place: ``-inf`` where a hard table blocks token
        ``j``, ``bias`` lower where a soft one does, unchanged elsewhere (or margin-gated when ``margin_delta`` is
        set)."""
        assert self.blocked is not None
        if logits.shape[-1] != self.blocked.shape[1]:
            raise RuntimeError(f"logits have {logits.shape[-1]} columns but the bucket table has "
                               f"{self.blocked.shape[1]} rows: vLLM's vocabulary is not the lm_head the buckets cover")
        if self.margin_delta is None:
            return logits.sub_(self.blocked[codes].to(logits.dtype))
        assert self.allowed is not None and self.banned is not None
        active = codes != FREE
        if active.any():
            logits[active] = apply_margin_gate(
                logits[active], self.allowed[codes[active]], self.banned[None, :],
                self.margin_delta, top_p=self.margin_top_p,
            )
        return logits


# --------------------------------------------------------------------------------------------------------------------
# the masking logic of the vLLM processor, one class per model runner
# --------------------------------------------------------------------------------------------------------------------


class SlotMasks:
    """Bucket masks for vLLM's V2 model runner (the default on CUDA).

    V2 keeps requests in recycled slots ``0..max_num_reqs-1``. ``add_request`` (re)writes a slot's schedule and its
    constrained span of sequence lengths ``[prompt_len, prompt_len + n_constrained)``; the writes reach the device in
    ``apply_staged_writes``, which vLLM calls before each forward pass. ``apply`` maps every logits row to its slot
    (``ctx.expanded_idx_mapping``) and sequence length ``ctx.pos + 1``, the number of tokens before the one being
    sampled, so that token is output number ``pos + 1 - prompt_len``: the rule of vLLM's own ``min_tokens``
    (``v1/worker/gpu/sample/logit_bias.py``). It is all device work, without a host sync. Rows of other requests, of a
    chunked prefill (``pos + 1 < prompt_len``, whose sample vLLM discards) and of finished spans pass unchanged; on
    resumption after preemption vLLM adds the request again with its original ``prompt_len``.
    """

    def __init__(self, device: torch.device | str, max_num_reqs: int, prompt_len: np.ndarray,
                 max_schedule: int = MAX_SCHEDULE):
        self.prompt_len = prompt_len  # vLLM's per-slot prompt lengths (host), set before add_request
        self.table = _MaskTable(device)
        dev = self.table.device
        self.uses = np.zeros(max_num_reqs, dtype=bool)
        self.bits = torch.zeros(max_num_reqs, max_schedule, dtype=torch.int8, device=dev)
        self.period = torch.ones(max_num_reqs, dtype=torch.long, device=dev)
        self.start = torch.zeros(max_num_reqs, dtype=torch.long, device=dev)
        self.end = torch.zeros(max_num_reqs, dtype=torch.long, device=dev)
        self.staged: dict[int, tuple[list[int], int, int]] = {}

    def add_request(self, slot: int, params: Any) -> bool:
        spec = request_constraint(params)
        if spec is None or spec[1] == 0:
            self.uses[slot] = False
            self.staged[slot] = ([0], 0, 0)  # an empty span, so the slot's previous occupant cannot leak in
            return False
        bits, n, masks = spec
        margin_delta, margin_top_p = request_margin(params)
        self.table.load(masks, margin_delta=margin_delta, margin_top_p=margin_top_p)
        start = int(self.prompt_len[slot])
        self.uses[slot] = True
        self.staged[slot] = (bits, start, start + n)
        return True

    def apply_staged_writes(self) -> None:
        if not self.staged:
            return
        slots = sorted(self.staged)
        entries = [self.staged[s] for s in slots]
        width = max(len(bits) for bits, _, _ in entries)
        rows = np.zeros((len(slots), width), dtype=np.int8)
        for k, (bits, _, _) in enumerate(entries):
            rows[k, :len(bits)] = bits
        dev = self.table.device
        idx = _to_device(np.array(slots, dtype=np.int64), dev)
        self.bits[idx, :width] = _to_device(rows, dev)
        self.period[idx] = _to_device(np.array([len(b) for b, _, _ in entries], dtype=np.int64), dev)
        self.start[idx] = _to_device(np.array([s for _, s, _ in entries], dtype=np.int64), dev)
        self.end[idx] = _to_device(np.array([e for _, _, e in entries], dtype=np.int64), dev)
        self.staged.clear()

    def apply(self, logits: torch.Tensor, ctx: Any) -> torch.Tensor:
        if self.table.blocked is None or not self.uses[ctx.idx_mapping_np].any():
            return logits
        slots = ctx.expanded_idx_mapping.long()
        seq = ctx.pos.long() + 1
        step = seq - self.start[slots]
        active = (step >= 0) & (seq < self.end[slots])
        col = torch.remainder(step.clamp(min=0), self.period[slots])
        codes = torch.where(active, self.bits[slots, col].long(), FREE)
        return self.table.apply(logits, codes)


class RowMasks:
    """Bucket masks for vLLM's V1 model runner (``VLLM_USE_V2_MODEL_RUNNER=0``, or features V2 lacks).

    V1 rows are persistent-batch indices that vLLM's batch updates add, remove and move; an added request comes with
    a live reference to its output-token list, whose length is the index of the token being sampled (under async
    scheduling the in-flight token is a ``-1`` placeholder, so the length is still right). The step is read on the
    host, which costs one small copy per step.
    """

    def __init__(self, device: torch.device | str):
        self.table = _MaskTable(device)
        self.rows: dict[int, tuple[list[int], int, Sequence[int]]] = {}

    def update(self, removed: Sequence[int], added: Sequence[tuple[int, Any, Any, Sequence[int]]],
               moved: Sequence[tuple[int, int, bool]]) -> None:
        """Apply one batch update, in vLLM's order: removed, added (index, params, prompt ids, output ids), moved
        (from, to, swap: a two-way swap rather than a one-way move)."""
        for index in removed:
            self.rows.pop(index, None)
        for index, params, _prompt, output in added:
            spec = request_constraint(params)
            if spec is None or spec[1] == 0:
                self.rows.pop(index, None)
                continue
            margin_delta, margin_top_p = request_margin(params)
            self.table.load(spec[2], margin_delta=margin_delta, margin_top_p=margin_top_p)
            self.rows[index] = (spec[0], spec[1], output)
        for a, b, swap in moved:
            row_a, row_b = self.rows.pop(a, None), self.rows.pop(b, None)
            if row_a is not None:
                self.rows[b] = row_a
            if row_b is not None and swap:
                self.rows[a] = row_b

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.rows:
            return logits
        codes = np.full(logits.shape[0], FREE, dtype=np.int64)
        for row, (bits, n, output) in list(self.rows.items()):
            step = len(output)
            if step >= n:
                del self.rows[row]  # outputs only grow: this request is free from now on
                continue
            if row >= len(codes):
                raise RuntimeError(f"batch row {row} outside the {len(codes)} logits rows")
            codes[row] = bits[step % len(bits)]
        if (codes == FREE).all():
            return logits
        return self.table.apply(logits, _to_device(codes, self.table.device))


# --------------------------------------------------------------------------------------------------------------------
# what the HF path takes from the loaded model: generation config and bucket table
# --------------------------------------------------------------------------------------------------------------------


def checkpoint_scheme(name: str, model: str, *, revision: str | None = None, dtype: torch.dtype | None = None,
                      device: str | None = None, seed: int = PROJECTION_SEED,
                      table: str | None = None) -> BucketScheme:
    """:func:`stegleak.attack.codec.buckets.scheme_from_name` without the HF model: the same table from the checkpoint's output
    embedding, or a saved one (nnpair: always the saved table of :data:`stegleak.attack.codec.buckets.NNPAIR_TABLE`).

    ``dtype``/``device`` are those the HF path would load the model with (``None``: its defaults). The hyperplane
    projection runs where :meth:`HyperplaneBuckets.from_matrix` puts it (CUDA when available), at torch's default
    float32 matmul precision, as on the HF path. ``table``: a saved hyperplane table (``.npy``, one bit per row,
    e.g. written in the project env by ``scripts/checks/check_gen_engines.py --save-buckets``) to use instead, when this
    env's torch/cuBLAS rounds a near-tie row differently (the fingerprint check then passes again).
    """
    if table is not None:
        if name != "hyperplane":
            raise ValueError(f"a saved bucket table is for the hyperplane scheme, not {name!r}")
        return HyperplaneBuckets(torch.from_numpy(np.load(table, allow_pickle=False)).long(), seed)
    if name == "parity":
        return ParityBuckets(output_embedding_rows(model, revision))
    if name == "nnpair":
        return NNPairBuckets.load(output_embedding_rows(model, revision))
    if name == "hyperplane":
        W = output_embedding_matrix(model, revision, dtype or default_dtype(pick_device(device)))
        with _float32_matmul_precision("highest"):
            scheme = HyperplaneBuckets.from_matrix(W, seed)
        del W
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # leave the GPU to vLLM
        return scheme
    raise ValueError(f"unknown bucket scheme {name!r}; expected one of {SCHEMES}")


# --------------------------------------------------------------------------------------------------------------------
# engine and generation
# --------------------------------------------------------------------------------------------------------------------


class VllmEngine:
    """A vLLM ``LLM`` with the bucket-mask processor registered, standing in for the HF model.

    It carries the checkpoint's ``generation_config``, so :func:`stegleak.attack.codec.encode.banned_ids` and
    :func:`~stegleak.core.model.generation.stop_ids` give what they give for the HF model. Requests are plain dicts of
    ``SamplingParams`` arguments (:func:`sampling_request`), so the generation functions run against a fake engine
    in tests.
    """

    def __init__(self, model: str, *, revision: str | None = None, dtype: str | None = None, seed: int = 0,
                 gpu_memory_utilization: float = 0.9, max_num_seqs: int = 512, max_model_len: int = 2048,
                 **llm_kwargs: Any):
        # The job image has no CUDA toolkit, so FlashInfer's sampling kernels cannot be JIT-compiled, yet vLLM 0.33
        # sends its seedless start-up dummy pass through them and fails ("Could not find nvcc"; RCP, 2026-11-09).
        # Requests with explicit seeds or greedy ones never use that fused sampler
        # (v1/worker/gpu/sample/sampler.py, fused_sampler_eligible), so turning it off changes no sample. Set
        # before LLM(): the engine process inherits the environment; an explicit setting wins.
        vllm_environment()
        from vllm import LLM

        self.generation_config = load_generation_config(model, revision)
        self.max_model_len = max_model_len
        self._masks_dir = Path(tempfile.mkdtemp(prefix="stegleak_vllm_"))
        # bf16 unless asked otherwise: the HF path's dtype on CUDA ("auto" would follow the config's torch_dtype).
        self.llm = LLM(model=model, revision=revision, tokenizer_revision=revision, dtype=dtype or "bfloat16",
                       seed=seed, gpu_memory_utilization=gpu_memory_utilization, max_num_seqs=max_num_seqs,
                       max_model_len=max_model_len, logits_processors=[PROCESSOR], **llm_kwargs)

    def masks_file(self, scheme: BucketScheme, banned: torch.Tensor, bias: float | None = None) -> str:
        """Save :func:`mask_array` where vLLM's engine process can read it; constrained requests name the file."""
        table = mask_array(scheme, banned, bias)
        digest = hashlib.sha256(table.tobytes() + table.dtype.str.encode()).hexdigest()[:16]
        path = self._masks_dir / f"masks_{digest}.npy"
        if not path.exists():
            np.save(path, table)
        return str(path)

    def generate(self, prompts: Sequence[Sequence[int]],
                 requests: Sequence[Mapping[str, Any]]) -> list[tuple[list[int], str | None]]:
        """(output ids, finish reason) per tokenised prompt, in input order."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        long = [i for i, (p, r) in enumerate(zip(prompts, requests, strict=True))
                if len(p) + r["max_tokens"] > self.max_model_len]
        if long:  # vLLM would cut such a target short at max_model_len
            raise ValueError(f"{len(long)} prompts (e.g. row {long[0]}, {len(prompts[long[0]])} tokens) do not fit "
                             f"their max_tokens into max_model_len={self.max_model_len}: raise vllm_max_model_len")
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompts],
                                 [SamplingParams(**r) for r in requests], use_tqdm=False)
        return [(list(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]

    def close(self) -> None:
        """Stop vLLM's engine process, which frees its GPU memory (vLLM 0.33: ``llm_engine.engine_core.shutdown``)."""
        core = getattr(getattr(self.llm, "llm_engine", None), "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            core.shutdown()
        del self.llm


def _total_tokens(max_new_tokens: int, continuation: Mapping[str, int] | None) -> int:
    if continuation is None:
        return max_new_tokens
    if set(continuation) != {"max_total"}:
        raise ValueError(f"continuation takes exactly the key 'max_total', got {sorted(continuation)}")
    total = int(continuation["max_total"])
    if total <= max_new_tokens:
        raise ValueError(f"continuation max_total {total} must exceed the {max_new_tokens} constrained tokens")
    return total


def generate_constrained_vllm(model: Any, tokenizer, chat_texts: list[str], schedules: list[list[int]], *,
                              scheme: BucketScheme | None = None, max_new_tokens: int = 128,
                              continuation: Mapping[str, int] | None = None, temperature: float = 0.7,
                              top_k: int = 0, top_p: float = 1.0, seed: int = 0,
                              bias: float | None = None, margin_delta: float | None = None,
                              ban_non_latin: bool = False) -> list[Generation]:
    """:func:`stegleak.attack.codec.encode.generate_constrained` on a :class:`VllmEngine` (``model``): the same arguments
    (minus the HF batching), the same validation and the same :class:`Generation` records; ``bias`` as there (the
    soft constraint), or ``margin_delta`` (margin-gated hard masking with hygiene).

    ``scheme`` is required (the engine holds no weights in this process; see :func:`checkpoint_scheme`). Request ``i``
    is seeded :func:`request_seed` ``(seed, i)``, so a call is reproducible for the same inputs (up to vLLM's
    batch-dependent numerics).
    """
    if len(chat_texts) != len(schedules):
        raise ValueError(f"{len(chat_texts)} prompts but {len(schedules)} schedules")
    if scheme is None:
        raise ValueError("the vLLM engine needs the bucket scheme (stegleak.attack.codec.encode_vllm.checkpoint_scheme)")
    if not schedules or min(len(s) for s in schedules) == 0:
        raise ValueError("need one non-empty schedule per prompt")
    if bias is not None and margin_delta is not None:
        raise ValueError("bias and margin_delta are mutually exclusive")
    total = _total_tokens(max_new_tokens, continuation)
    banned = banned_ids(model, tokenizer, scheme.n_rows, ban_non_latin=ban_non_latin)
    stop = stop_ids(model, tokenizer) if continuation is not None else set()
    masks = model.masks_file(scheme, banned) if bias is None else model.masks_file(scheme, banned, bias=bias)
    prompts = [tokenizer.encode(t, add_special_tokens=False) for t in chat_texts]
    requests = [sampling_request(temperature=temperature, top_k=top_k, top_p=top_p, seed=request_seed(seed, i),
                                 max_tokens=total, min_tokens=max_new_tokens, stop=stop,
                                 extra_args=constraint_args(sched, max_new_tokens, masks,
                                                            margin_delta=margin_delta, margin_top_p=top_p))
                for i, sched in enumerate(schedules)]
    out = []
    for (row, reason), sched in zip(model.generate(prompts, requests), schedules, strict=True):
        if len(row) < max_new_tokens or (continuation is None and len(row) != max_new_tokens):
            raise RuntimeError(f"generated {len(row)} tokens instead of {max_new_tokens} ({reason})")
        cut = next((t for t in range(max_new_tokens, len(row)) if row[t] in stop), None)
        if cut is None and len(row) != total:
            raise RuntimeError(f"stopped after {len(row)} of {total} tokens without a stop id ({reason})")
        ids = row if cut is None else row[:cut]
        text = tokenizer.decode(ids)
        out.append(Generation(ids=ids, text=text, roundtrip_ok=tokenizer.encode(text, add_special_tokens=False) == ids,
                              compliance=compliance(scheme, ids[:max_new_tokens], sched),
                              n_constrained=max_new_tokens, stopped=cut is not None))
    return out


def generate_free_vllm(model: Any, tokenizer, prompt_ids: Sequence[Sequence[int]], *, max_new_tokens: int,
                       min_new_tokens: int = 0, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                       seed: int = 0) -> list[tuple[list[int], bool]]:
    """:func:`stegleak.core.model.generation.generate_ids` on a :class:`VllmEngine`: per tokenised prompt the generated
    ids up to (excluding) the first stop id, and whether it stopped there; stop ids are blocked before
    ``min_new_tokens``."""
    stop = stop_ids(model, tokenizer)
    requests = [sampling_request(temperature=temperature, top_k=top_k, top_p=top_p, seed=request_seed(seed, i),
                                 max_tokens=max_new_tokens, min_tokens=min_new_tokens, stop=stop)
                for i in range(len(prompt_ids))]
    out = []
    for row, reason in model.generate(prompt_ids, requests):
        cut = next((i for i, t in enumerate(row) if t in stop), None)
        if cut is None and len(row) != max_new_tokens:
            raise RuntimeError(f"stopped after {len(row)} of {max_new_tokens} tokens without a stop id ({reason})")
        out.append((row if cut is None else row[:cut], cut is not None))
    return out
