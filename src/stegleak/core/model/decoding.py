"""Faster decoding of a loaded model, for any defense, model and GPU (``docs/evaluation.md``, decoding).

Profiles of the evaluation (an L40S, Qwen3-4B, batch 128) put about 85% of a run in decode steps, and there memory
traffic in attention dominates. ``transformers``' defaults spend most of it on copies, not on attention:

* :class:`ReservedCache`, ``kv_cache: reserved``: transformers' :class:`~transformers.DynamicCache` grows each layer's
  keys and values with ``torch.cat`` at every step, which copies the whole cache once per token. Here each full
  attention layer writes into a buffer reserved for the whole call (``capacity``, from ``generate``'s own length limit,
  grown by doubling when a call outruns it), and ``keys`` / ``values`` are views of the filled part. The stored values
  are the ones ``DynamicCache`` holds, and what reads them sees the same thing: ``get_seq_length()``, ``layers[i].keys``
  of the current length (head_repair's gates read them), ``crop`` and ``batch_select_indices``. Layers of another kind
  (sliding windows, linear attention) keep transformers' own classes.
* :func:`gqa_sdpa_forward`, ``attention: sdpa_gqa``: with a padding mask (left-padded batches, i.e. every batch of
  the evaluation) transformers' SDPA path copies each key/value head once per query head it serves (``repeat_kv``,
  4x for Qwen3) before the kernel reads them, at every layer of every step. For a decode step (one query token) this
  implementation instead stacks the query heads that share a key/value head along the query axis: the kernel then
  reads each cached key/value once, and every query row's attention is the same sum over the same keys. Any other
  call (prefill, teacher forcing, a call without a mask, an MHA model, softcapping, sinks, dropout) goes to
  transformers' ``sdpa`` function unchanged, and masks are built exactly as for ``sdpa``. Defenses see the same
  module calls, keyword arguments and masks (attention_cut's per-head masks included); only the kernel's layout of
  the decode step changes.
* ``loop: lean``: the same arithmetic as transformers' generate loop, with less around it at every step. (1) The stop
  check does not wait for the GPU: transformers' own :class:`~transformers.generation.utils.DeferredStopCheck`
  (which it turns on only on Apple's MPS) reads whether every row has finished one step late, so the host queues the
  next step meanwhile; when the rows all end at a stop token before the length limit, the one extra step is undone
  (tokens, scores and a returned cache's entries), and a call that ends at the limit has none. Only on CUDA, without
  an assistant model and with a croppable cache, as transformers requires. (2) ``min_length`` and ``min_new_tokens``
  are enforced in place (:class:`EOSBlock`, the same -inf at the same ids at the same steps and at the same place in
  the processor list) instead of by two processors that each clone the float32 logits and rebuild the id mask at
  every step; not when the call returns the raw logits, which the in-place write would reach. (3) The call runs under
  ``torch.inference_mode`` (``generate`` itself runs under ``no_grad``), which drops autograd's bookkeeping of every
  op; what it returns are then inference tensors (read them, compute from them, do not write into them in place).

:func:`enable` switches each on for one loaded model (every ``generate`` call of it, including lm-eval's and a
defense's own); :func:`disable` restores the model. Whether the answers are bit-identical to the defaults is a property
of the GPU kernels, so it is measured, not assumed: ``scripts/checks/decode_parity.py`` generates the same prompts both
ways and compares the token ids.
"""

from __future__ import annotations

import math
import types
from contextvars import ContextVar
from typing import Any

import torch
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.generation.logits_process import (
    LogitsProcessor,
    MinLengthLogitsProcessor,
    MinNewTokensLengthLogitsProcessor,
)

KV_CACHES = ("dynamic", "reserved")
"""``dynamic``: transformers' default cache; ``reserved``: :class:`ReservedCache`."""
ATTENTIONS = ("sdpa", "sdpa_gqa")
"""``sdpa``: transformers' SDPA; ``sdpa_gqa``: :func:`gqa_sdpa_forward` (registered under this name)."""
GQA_SDPA = "sdpa_gqa"
LOOPS = ("plain", "lean")
"""``plain``: transformers' generate loop; ``lean``: the same arithmetic with less per-step overhead (module docstring)."""
GROWTH = 256  # tokens added beyond the need when a layer without a capacity hint grows

_STATE_ATTR = "_stegleak_decoding"
_LEAN: ContextVar[bool] = ContextVar("stegleak_lean_generate", default=False)
"""True inside the ``generate`` call of a model with ``loop: lean`` (what the deferred stop check keys on)."""


# --------------------------------------------------------------------------------------------------------------------
# the cache
# --------------------------------------------------------------------------------------------------------------------


class ReservedLayer(DynamicLayer):
    """A :class:`~transformers.cache_utils.DynamicLayer` that writes into a reserved buffer instead of concatenating.

    ``keys`` / ``values`` read as views ``[batch, kv heads, filled, head dim]`` of the buffers; assigning a tensor (as
    the inherited ``batch_select_indices``, ``batch_repeat_interleave``, ``offload`` and ``reset`` do) makes it the
    buffer, filled to its length. ``capacity`` is the number of positions reserved at the first update (None: what
    that update needs plus :data:`GROWTH`); an update beyond the buffer doubles it, copying the filled part once.
    """

    def __init__(self, capacity: int | None = None, **kwargs):
        self._k: torch.Tensor | None = None
        self._v: torch.Tensor | None = None
        self._len = 0
        self.capacity = capacity
        super().__init__(**kwargs)

    # the filled part as views; assignment replaces the buffer ------------------------------------------------------

    @property
    def keys(self) -> torch.Tensor | None:
        return None if self._k is None else self._k[:, :, :self._len]

    @keys.setter
    def keys(self, value: torch.Tensor | None) -> None:
        self._k = value if value is not None and value.dim() == 4 else None
        self._len = 0 if self._k is None else self._k.shape[-2]

    @property
    def values(self) -> torch.Tensor | None:
        return None if self._v is None else self._v[:, :, :self._len]

    @values.setter
    def values(self, value: torch.Tensor | None) -> None:
        self._v = value if value is not None and value.dim() == 4 else None

    # the layer protocol ------------------------------------------------------------------------------------------

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self._k = self._v = None
        self._len = 0
        self.is_initialized = True

    def _reserve(self, key_states: torch.Tensor, value_states: torch.Tensor, need: int) -> None:
        old = 0 if self._k is None else self._k.shape[-2]
        if old == 0:
            cap = max(need, self.capacity) if self.capacity else need + GROWTH
        else:
            cap = max(need, 2 * old)
        b, h = key_states.shape[:2]
        k = key_states.new_empty((b, h, cap, key_states.shape[-1]))
        v = value_states.new_empty((b, h, cap, value_states.shape[-1]))
        if self._len:
            k[:, :, :self._len].copy_(self._k[:, :, :self._len])
            v[:, :, :self._len].copy_(self._v[:, :, :self._len])
        self._k, self._v = k, v

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs
               ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        if self._k is not None and (key_states.shape[:2] != self._k.shape[:2] or key_states.dtype != self._k.dtype
                                    or value_states.dtype != self._v.dtype):
            raise ValueError(f"cache update of shape {tuple(key_states.shape)} ({key_states.dtype}) does not fit "
                             f"the layer's {tuple(self._k.shape)} ({self._k.dtype})")
        n, t = self._len, key_states.shape[-2]
        if self._k is None or n + t > self._k.shape[-2]:
            self._reserve(key_states, value_states, n + t)
        self._k[:, :, n:n + t].copy_(key_states)
        self._v[:, :, n:n + t].copy_(value_states)
        self._len = n + t
        return self.keys, self.values

    def get_seq_length(self) -> int:
        return self._len if self.is_initialized else 0

    def crop(self, tokens_to_remove: int) -> None:
        """As :meth:`DynamicLayer.crop` (a negative count of tokens to drop), keeping the buffer."""
        if tokens_to_remove > 0:
            raise ValueError(f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                             "Please use a negative integer to remove that number of tokens from the cache instead.")
        if tokens_to_remove == 0 or not self.is_initialized:
            return
        self._len = max(0, self._len - abs(tokens_to_remove))


class ReservedCache(DynamicCache):
    """:class:`~transformers.DynamicCache` of ``config`` whose full-attention layers are :class:`ReservedLayer` with
    ``capacity`` positions reserved (the prompt width plus the tokens a ``generate`` call may add)."""

    def __init__(self, config, capacity: int | None = None):
        super().__init__(config=config)
        self.layers = [ReservedLayer(capacity) if type(layer) is DynamicLayer else layer for layer in self.layers]


def generate_capacity(input_ids: Any, kwargs: dict) -> int | None:
    """The cache positions a ``generate(input_ids, **kwargs)`` call can fill: the prompt width plus
    ``max_new_tokens``, else ``max_length``; None if the call names neither (the layers then grow as needed)."""
    if not torch.is_tensor(input_ids) or input_ids.dim() != 2:
        return None
    if kwargs.get("max_new_tokens") is not None:
        return int(input_ids.shape[1]) + int(kwargs["max_new_tokens"])
    if kwargs.get("max_length") is not None:
        return int(kwargs["max_length"])
    return None


# --------------------------------------------------------------------------------------------------------------------
# attention
# --------------------------------------------------------------------------------------------------------------------


def _stackable(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
               attention_mask: torch.Tensor | None, dropout: float, kwargs: dict) -> bool:
    """Whether :func:`gqa_sdpa_forward` stacks this call: a decode step (one query token) of a grouped-query module
    with a mask of one or all query heads, and nothing the plain SDPA call would add (bias, softcap, sinks, a paged
    cache, attention weights, dropout)."""
    groups = getattr(module, "num_key_value_groups", 1)
    if groups <= 1 or attention_mask is None or query.shape[2] != 1 or dropout:
        return False
    if any(kwargs.get(k) is not None for k in ("position_bias", "softcap", "cache", "s_aux", "sinks")):
        return False
    if kwargs.get("output_attentions", False):
        return False
    b, h, _, d = query.shape
    if key.shape[1] * groups != h or key.shape[-1] != d or value.shape[-1] != d or key.shape[0] != b:
        return False
    return attention_mask.dim() == 4 and attention_mask.shape[1] in (1, h) and attention_mask.shape[2] == 1


def gqa_sdpa_forward(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                     attention_mask: torch.Tensor | None, dropout: float = 0.0, scaling: float | None = None,
                     is_causal: bool | None = None, **kwargs) -> tuple[torch.Tensor, None]:
    """transformers' SDPA attention, with a decode step of a grouped-query module computed without copying the
    key/value heads (module docstring). Query head ``h`` attends with key/value head ``h // groups``, as
    ``repeat_kv`` lays them out; returns ``[batch, 1, heads, head dim]`` as transformers' function does."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if not _stackable(module, query, key, value, attention_mask, dropout, kwargs):
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kwargs)
    b, h, _, d = query.shape
    kv_heads, groups = key.shape[1], h // key.shape[1]
    q = query.reshape(b, kv_heads, groups, d)  # [b, kv heads, group, d]: one query row per head of the group
    mask = attention_mask
    if mask.shape[1] != 1:  # one mask per query head (attention_cut): the same layout as the queries
        mask = mask.reshape(mask.shape[0], kv_heads, groups, mask.shape[-1])
    out = torch.nn.functional.scaled_dot_product_attention(q, key, value, attn_mask=mask, dropout_p=0.0,
                                                           scale=scaling)
    return out.reshape(b, h, 1, d).transpose(1, 2).contiguous(), None


def register_gqa_sdpa() -> None:
    """Register :data:`GQA_SDPA` in transformers' attention and mask registries (idempotent); its masks are
    ``sdpa``'s."""
    from transformers import AttentionInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

    AttentionInterface.register(GQA_SDPA, gqa_sdpa_forward)
    AttentionMaskInterface.register(GQA_SDPA, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


# --------------------------------------------------------------------------------------------------------------------
# the lean loop
# --------------------------------------------------------------------------------------------------------------------


class EOSBlock(LogitsProcessor):
    """:class:`~transformers.MinLengthLogitsProcessor` / :class:`~transformers.MinNewTokensLengthLogitsProcessor` in
    place: while the sequence (prompt included) is shorter than ``limit``, the scores of ``eos_token_id`` are set to
    -inf in the tensor it is given, which it returns. Both transformers processors write -inf at the same ids on a
    clone (:func:`torch.where`), so the scores that come out are the same; ids outside the vocabulary are ignored, as
    :func:`torch.isin` ignores them there."""

    def __init__(self, limit: int, eos_token_id: torch.Tensor | int | list[int]):
        self.limit = int(limit)
        self.eos_token_id = eos_token_id
        self._index: torch.Tensor | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[-1] < self.limit:
            if self._index is None or self._index.device != scores.device:
                eos = self.eos_token_id
                ids = eos.reshape(-1).tolist() if torch.is_tensor(eos) else [eos] if isinstance(eos, int) else eos
                vocab = scores.shape[-1]
                self._index = torch.tensor(sorted({int(i) for i in ids if 0 <= int(i) < vocab}), dtype=torch.long,
                                           device=scores.device)
            scores.index_fill_(-1, self._index, -math.inf)
        return scores


def lean_processors(processors: list, output_logits: bool) -> list:
    """``processors`` (a ``LogitsProcessorList``, changed in place and returned) with each min-length processor
    replaced by its :class:`EOSBlock` at the same position; unchanged when the call also returns the raw logits
    (the first processor writes into the tensor ``generate`` keeps as the raw logits)."""
    if output_logits:
        return processors
    for i, proc in enumerate(processors):
        if type(proc) is MinLengthLogitsProcessor:
            processors[i] = EOSBlock(proc.min_length, proc.eos_token_id)
        elif type(proc) is MinNewTokensLengthLogitsProcessor:
            processors[i] = EOSBlock(proc.prompt_length_to_skip + proc.min_new_tokens, proc.eos_token_id)
    return processors


def _lean_get_logits_processor(self, generation_config, *args, **kwargs):
    """The model class's ``_get_logits_processor``, with :func:`lean_processors` applied (bound to a lean model)."""
    processors = type(self)._get_logits_processor(self, generation_config, *args, **kwargs)
    return lean_processors(processors, bool(getattr(generation_config, "output_logits", False)))


def install_deferred_stop() -> None:
    """Let transformers defer the stop check on CUDA inside a lean ``generate`` call (idempotent). Wraps
    ``DeferredStopCheck.is_supported`` once per process: outside a lean call it answers as transformers does; inside
    one, on CUDA and without an assistant, it answers transformers' own condition for a cache (none, croppable, or
    not returned to the caller)."""
    from transformers.generation.utils import DeferredStopCheck

    current = DeferredStopCheck.__dict__["is_supported"].__func__
    if getattr(current, "_stegleak_lean", False):
        return

    def is_supported(device: torch.device, cache, cache_is_returned: bool, is_assistant: bool) -> bool:
        if _LEAN.get() and device.type == "cuda" and not is_assistant:
            return cache is None or cache.is_croppable or not cache_is_returned
        return current(device, cache, cache_is_returned, is_assistant)

    is_supported._stegleak_lean = True
    is_supported.__doc__ = current.__doc__
    DeferredStopCheck.is_supported = staticmethod(is_supported)


# --------------------------------------------------------------------------------------------------------------------
# switching a model
# --------------------------------------------------------------------------------------------------------------------


def _generate(self, *args, **kwargs):
    """The model class's ``generate`` as :func:`enable` set it up: with a :class:`ReservedCache` (``kv_cache:
    reserved``) unless the call brings a cache, turns the cache off or decodes with an assistant; under the lean loop
    (``loop: lean``). Bound to the model as an instance attribute (``types.MethodType``), so a deep copy of the model
    is bound to the copy."""
    state = getattr(self, _STATE_ATTR, None) or {}
    ids = kwargs.get("input_ids", args[0] if args else None)
    if (state.get("kv_cache") == "reserved" and kwargs.get("past_key_values") is None
            and kwargs.get("use_cache", True) is not False and kwargs.get("assistant_model") is None
            and torch.is_tensor(ids)):
        kwargs["past_key_values"] = ReservedCache(self.config, generate_capacity(ids, kwargs))
    if state.get("loop") != "lean":
        return type(self).generate(self, *args, **kwargs)
    token = _LEAN.set(True)
    try:
        with torch.inference_mode():
            return type(self).generate(self, *args, **kwargs)
    finally:
        _LEAN.reset(token)


def _ours(method: Any, func) -> bool:
    return isinstance(method, types.MethodType) and method.__func__ is func


def enable(model, *, kv_cache: str = "reserved", attention: str = GQA_SDPA, loop: str = "plain") -> None:
    """Decode ``model`` with ``kv_cache`` (:data:`KV_CACHES`), ``attention`` (:data:`ATTENTIONS`) and ``loop``
    (:data:`LOOPS`) from now on: its ``generate`` passes a :class:`ReservedCache` unless the caller passes a cache, its
    attention runs through :func:`gqa_sdpa_forward`, and its ``generate`` calls run the lean loop. ``dynamic``,
    ``sdpa`` and ``plain`` leave the model as it is. A model already enabled is restored first."""
    if kv_cache not in KV_CACHES:
        raise ValueError(f"kv_cache must be one of {KV_CACHES}, got {kv_cache!r}")
    if attention not in ATTENTIONS:
        raise ValueError(f"attention must be one of {ATTENTIONS}, got {attention!r}")
    if loop not in LOOPS:
        raise ValueError(f"loop must be one of {LOOPS}, got {loop!r}")
    disable(model)
    wraps = kv_cache == "reserved" or loop == "lean"
    for name in ("generate", "_get_logits_processor") if loop == "lean" else ("generate",) if wraps else ():
        if name in vars(model):
            raise ValueError(f"the model has its own {name} attribute; the decoding wraps the class's {name}")
    state: dict[str, Any] = {"kv_cache": kv_cache, "attention": attention, "loop": loop}
    if attention == GQA_SDPA:
        current = model.config._attn_implementation
        if current != "sdpa":
            raise ValueError(f"attention {GQA_SDPA} replaces sdpa, but the model runs {current!r}")
        register_gqa_sdpa()
        model.set_attn_implementation(GQA_SDPA)
        if model.config._attn_implementation != GQA_SDPA:
            raise RuntimeError(f"the model did not switch to {GQA_SDPA} (it runs "
                               f"{model.config._attn_implementation!r})")
        state["previous_attention"] = current
    if wraps:
        model.generate = types.MethodType(_generate, model)
    if loop == "lean":
        install_deferred_stop()
        model._get_logits_processor = types.MethodType(_lean_get_logits_processor, model)
    setattr(model, _STATE_ATTR, state)


def disable(model) -> None:
    """Undo :func:`enable` (no-op on a model it never touched). The wrapper :func:`install_deferred_stop` put on
    transformers stays: outside a lean model's ``generate`` call it answers as transformers does."""
    state = getattr(model, _STATE_ATTR, None)
    if state is None:
        return
    if _ours(vars(model).get("generate"), _generate):
        del model.generate
    if _ours(vars(model).get("_get_logits_processor"), _lean_get_logits_processor):
        del model._get_logits_processor
    if "previous_attention" in state:
        model.set_attn_implementation(state["previous_attention"])
    delattr(model, _STATE_ATTR)


def enabled(model) -> dict[str, str]:
    """What :func:`enable` set on ``model``: ``{"kv_cache", "attention", "loop"}`` (the defaults if nothing)."""
    state = getattr(model, _STATE_ATTR, None) or {}
    return {"kv_cache": state.get("kv_cache", "dynamic"), "attention": state.get("attention", "sdpa"),
            "loop": state.get("loop", "plain")}
