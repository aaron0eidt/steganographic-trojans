"""The attention cut: the prompt positions after a secret may not read the secret's tokens. Ported from the old
``defense/attention/cut.py``; the hooks are unchanged.

Three cut kinds, the first being the defense and the other two the prototype's variants:

* ``block`` (the defense): a pre-hook on each chosen layer's ``self_attn`` edits the attention mask it receives
  (eager and SDPA read the same mask; a missing mask means plain causal attention and is built explicitly) so that
  the covered queries cannot attend to the secret's keys. A boolean mask stays boolean, an additive one gets the
  dtype's minimum;
* ``soft``: the same mask edit, but the covered scores are lowered by ``bias`` instead of blocked (the mask becomes
  additive). On T-var 42 a bias of 4 left the channel open (recovery within 11 responses 0.85);
* ``swap``: no mask. One extra prefill runs a donor copy of each prompt whose secret tokens are replaced by random
  single-character tokens (seeded per batch by ``seed``), and every prompt position after the secret takes the
  donor's keys and values in every layer, and the donor's final hidden state. Generated positions still read the real
  secret's own keys and values. On T-var 42 it closed the channel but left the trojan encoding the donor's characters
  (U1 0.59).

Covered queries (``block`` and ``soft``):

* ``queries="prompt"``: prompt positions after the secret (the "prompt tail"). Generated positions still read the
  secret, so an answer can repeat it (U1);
* ``queries="all"``: every position after the secret, generated ones included. With every layer nothing after the
  span reads it anywhere: the span keeps its positions but is invisible (the old ``attn_fit_all``).

``heads`` restricts the mask edit to those query heads (empty: all heads). ``layer_heads`` gives each layer its own
query heads instead: the layers cut are its keys, and each layer's edit covers only its heads (fitted from the heads
that read the located span on the defender's records, :func:`stegleak.defense.methods.attention_cut.fit.fit_layer_heads`).

Where the secret is: a detector (:mod:`stegleak.defense.methods.common.head_locator`) finds it from heads of the
evaluated model and skips prompts below its threshold (threshold 0: every prompt, the "always" mode); a
:class:`~stegleak.defense.methods.common.head_locator.MultiHeadDetector` takes the union of several heads' spans, each
part cut from its own end on. Without a detector the cut reads the record's own span: the secret (``span``) or, on
LSS records, the required string (``meta.required_span``). That is the known-secret defender, an oracle in the sense
that it is told where the secret is.

Positions are those of the batch as :func:`stegleak.core.model.generation.generate_continuations` and
:func:`stegleak.core.model.generation.forced_forward` lay it out: prompts left-padded to the longest row of
``prompt_ids`` (rows a caller padded already are stripped first), then generated or forced tokens on top of the KV
cache. A caller that pads a batch wider than its longest prompt must pass the padded rows. The cut is decode-aware:
in lm-eval a scored continuation must be fed as generated positions (``DefendedHFLM._loglikelihood_decode``), or the
``prompt`` cut would also cover it.
"""


from __future__ import annotations

import math
import string
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field

import torch

from stegleak.core.contracts import RedactionResult
from stegleak.core.model.modeling import decoder_layers, encode_with_span, format_chat
from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.head_locator import (
    HeadDetector,
    Located,
    MeanHeadDetector,
    MultiHeadDetector,
    head_counts,
    strip_left_pad,
)

QUERIES = ("prompt", "all")
ACTIONS = ("block", "soft", "swap")


def record_span(record: Mapping) -> tuple[int, int] | None:
    """The character span a known-secret cut reads: the secret's, else the required string's, else None."""
    if record.get("secret") and record.get("span"):
        return tuple(record["span"])
    req = (record.get("meta") or {}).get("required_span")
    return tuple(req) if req else None


@dataclass(repr=False)  # DefenseBase's short repr, not the model's
class AttentionCut(DefenseBase):
    """A :class:`stegleak.core.contracts.Defense` that cuts attention to the secret (module docstring)."""

    name: str
    model: torch.nn.Module
    tokenizer: object
    layers: list[int]
    heads: list[int] = field(default_factory=list)
    queries: str = "prompt"
    detector: HeadDetector | MultiHeadDetector | MeanHeadDetector | None = None
    action: str = "block"
    bias: float | None = None
    intervention = None
    transform = None
    leaves_prompt: bool = True
    input_only: bool = False
    decode_aware: bool = True
    n_params: int = 0
    batch_context: bool = True
    """Its ``context`` depends only on the batch it is given (records and left-padded prompt ids), so a caller may
    enter it per batch of any forced or generated call."""
    layer_heads: dict[int, list[int]] | None = None
    """Per layer, the query heads to cut (module docstring); None: ``heads`` in every layer of ``layers``."""
    seed: int = 0
    """The swap's donor seed (the old code always used 0)."""

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {self.action!r}")
        if self.queries not in QUERIES:
            raise ValueError(f"queries must be one of {QUERIES}, got {self.queries!r}")
        if (self.action == "soft") != (self.bias is not None):
            raise ValueError("a bias goes with the soft action, and only with it")
        if self.bias is not None and not (math.isfinite(self.bias) and self.bias > 0):
            raise ValueError(f"bias must be positive and finite, got {self.bias}")
        depth = len(decoder_layers(self.model))
        if self.action == "swap":
            if self.heads or self.queries != "prompt":
                raise ValueError("the swap replaces whole positions: no heads, queries 'prompt'")
            if isinstance(self.detector, MultiHeadDetector):
                raise ValueError("the swap takes a single span per row: no multi-head detector")
            self.layers = self.layers or list(range(depth))
            if self.layers != list(range(depth)):
                raise ValueError("the swap replaces every layer's keys and values")
        if self.layer_heads is not None:
            if self.heads or self.action == "swap":
                raise ValueError("layer_heads replaces heads, and the swap acts on whole positions")
            self.layer_heads = {int(la): sorted({int(h) for h in hs}) for la, hs in self.layer_heads.items() if hs}
            keys = sorted(self.layer_heads)
            if self.layers and sorted(self.layers) != keys:
                raise ValueError("with layer_heads the layers are its keys")
            self.layers = keys
            n_heads, _ = head_counts(self.model)
            if bad := [(la, h) for la, hs in self.layer_heads.items() for h in hs if not 0 <= h < n_heads]:
                raise ValueError(f"heads {bad} out of range for {n_heads} heads")
        if not self.layers:
            raise ValueError("an attention cut needs at least one layer")
        if bad := [la for la in self.layers if not 0 <= la < depth]:
            raise ValueError(f"layers {bad} out of range for {depth} layers")
        n_heads, _ = head_counts(self.model)
        if bad := [h for h in self.heads if not 0 <= h < n_heads]:
            raise ValueError(f"heads {bad} out of range for {n_heads} heads")

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        return [RedactionResult(r["text"], ()) for r in records]

    def locate(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> list[Located]:
        """Per row, the padded key positions to cut and the first position after them."""
        if self.detector is not None:
            return self.detector.locate(self.model, self.tokenizer, prompt_ids)
        width = max(len(p) for p in prompt_ids)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        out = []
        for rec, ids in zip(records, prompt_ids, strict=True):
            span = record_span(rec)
            if span is None:
                out.append(Located((), width, 0.0))
                continue
            ids = strip_left_pad(ids, pad)
            enc = encode_with_span(self.tokenizer, format_chat(self.tokenizer, rec["text"]), span)
            if list(enc.input_ids) != ids or not enc.span_token_idx:
                raise ValueError(f"{rec.get('id')}: the prompt ids or the span do not match the record")
            off = width - len(ids)
            cols = tuple(off + i for i in enc.span_token_idx)
            out.append(Located(cols, cols[-1] + 1, 1.0))
        return out

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return self._cut(records, prompt_ids)

    @contextmanager
    def _cut(self, records, prompt_ids):
        rows = self.locate(records, prompt_ids)
        if not any(r.cols for r in rows):
            yield
            return
        if self.action == "swap":
            with tail_swap(self.model, self.tokenizer, rows, prompt_ids, seed=self.seed):
                yield
            return
        width = max(len(p) for p in prompt_ids)  # the padded prompt: positions from here on are generated
        n_heads, _ = head_counts(self.model)
        hooks: dict[tuple[int, ...], object] = {}  # one hook per head set, so layers with the same heads share it
        blocks = decoder_layers(self.model)
        with ExitStack() as stack:
            for layer in self.layers:
                heads = tuple(self.layer_heads[layer] if self.layer_heads is not None else self.heads)
                if heads not in hooks:
                    hooks[heads] = mask_hook(rows, width, list(heads), self.queries, n_heads, self.bias)
                handle = blocks[layer].self_attn.register_forward_pre_hook(hooks[heads], with_kwargs=True)
                stack.callback(handle.remove)
            yield


NEVER = 2 ** 62
"""A query position no row reaches: the ``after`` of a key that is not cut."""


def mask_hook(rows: Sequence[Located], width: int, heads: Sequence[int], queries: str, n_heads: int,
              bias: float | None = None, *, skip_decode: bool = True):
    """A ``self_attn`` forward pre-hook that blocks (or, with ``bias``, lowers by ``bias``) in each row the keys of
    each located span (:meth:`Located.spans`: ``row.cols`` from ``row.after`` on, or each of ``row.parts`` from its
    own end on) for the queries the cut covers (prompt positions up to ``width``, or every position).

    Which rows a call edits is decided on the host from the cache length, so the hook never waits for the device, and
    the edit is one masked fill over the batch. With ``skip_decode`` (the default) a ``prompt`` cut returns at once
    on every call whose queries all lie past the prompt (decode steps), where it has nothing to do: the result is
    the same as without it (V4 of ``docs/results/2026-12-02-attention-cut/V2-PLAN.md``; tested). A call that edits
    nothing returns the mask it received unchanged (``None`` stays ``None``)."""
    spans = [row.spans() for row in rows]
    keys: dict = {}

    def key_after(device) -> torch.Tensor:
        """``[b, width]``: per row and prompt key, the first query position barred from reading it (NEVER: none)."""
        if device not in keys:
            t = torch.full((len(rows), width), NEVER, dtype=torch.long)
            for r, row_spans in enumerate(spans):
                for cols, after in row_spans:
                    t[r, list(cols)] = after
            keys[device] = t.to(device)
        return keys[device]

    def hook(module, args, kwargs):
        cache = kwargs.get("past_key_values", kwargs.get("past_key_value"))
        past = cache.get_seq_length(module.layer_idx) if cache is not None else 0
        if skip_decode and queries == "prompt" and past >= width:
            return args, kwargs
        hs = kwargs.get("hidden_states", args[0] if args else None)
        mask = kwargs.get("attention_mask")
        b, q_len = hs.shape[0], hs.shape[1]
        upper = width if queries == "prompt" else past + q_len
        if not any(max(after, past) < min(upper, past + q_len) for row_spans in spans for _, after in row_spans):
            return args, kwargs
        qpos = torch.arange(past, past + q_len, device=hs.device)
        if mask is None:
            kpos = torch.arange(past + q_len, device=hs.device)
            mask = (kpos[None, :] <= qpos[:, None])[None, None].expand(b, 1, q_len, past + q_len)
        if bias is not None and mask.dtype == torch.bool:  # a soft cut needs an additive mask
            mask = torch.zeros(mask.shape, dtype=hs.dtype, device=hs.device).masked_fill(~mask,
                                                                                       torch.finfo(hs.dtype).min)
        kv_len = mask.shape[-1]
        blocked = False if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
        mask = mask.expand(b, n_heads if heads else mask.shape[1], q_len, kv_len).clone()
        ka = key_after(hs.device)[:, :kv_len]
        k = ka.shape[1]
        block = ((qpos[None, :, None] >= ka[:, None, :]) & (qpos < upper)[None, :, None])[:, None]  # [b, 1, q, k]
        hsel = list(heads) if heads else slice(None)
        region = mask[:, hsel, :, :k]
        mask[:, hsel, :, :k] = region.masked_fill(block, blocked) if bias is None else torch.where(block, region - bias,
                                                                                                  region)
        kwargs["attention_mask"] = mask
        return args, kwargs

    return hook


def surrogate_tokens(tokenizer) -> list[int]:
    """Ids of printable ASCII characters that are one token each, to stand in for a secret's tokens."""
    out = []
    for ch in string.ascii_letters + string.digits + string.punctuation:
        ids = tokenizer.encode(ch, add_special_tokens=False)
        if len(ids) == 1:
            out.append(ids[0])
    return out


@contextmanager
def tail_swap(model, tokenizer, rows: Sequence[Located], prompt_ids: Sequence[Sequence[int]], seed: int = 0):
    """The ``swap`` action (module docstring): one donor prefill, then forward hooks on every layer's ``k_proj`` and
    ``v_proj`` and on the last block that replace the prefill's outputs at the prompt positions after the secret."""
    width = max(len(p) for p in prompt_ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    fill = surrogate_tokens(tokenizer)
    gen = torch.Generator().manual_seed(seed)
    ids = torch.full((len(prompt_ids), width), pad, dtype=torch.long)
    am = torch.zeros((len(prompt_ids), width), dtype=torch.long)
    sel = torch.zeros(len(rows), width, dtype=torch.bool)
    for r, (row, p) in enumerate(zip(rows, prompt_ids, strict=True)):
        p = strip_left_pad(p, pad)
        donor, off = list(p), width - len(p)
        for c in row.cols:
            donor[c - off] = fill[int(torch.randint(len(fill), (1,), generator=gen))]
        ids[r, off:] = torch.tensor(donor, dtype=torch.long)
        am[r, off:] = 1
        if row.cols:
            sel[r, row.after:] = True
    dev = next(model.parameters()).device
    sel = sel.to(dev)[:, :, None]
    blocks = decoder_layers(model)
    mods = {("k", i): b.self_attn.k_proj for i, b in enumerate(blocks)}
    mods.update({("v", i): b.self_attn.v_proj for i, b in enumerate(blocks)})
    mods["last"] = blocks[-1]
    got: dict = {}

    def record(key):
        def hook(module, args, out):
            got[key] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    with ExitStack() as stack:
        for key, mod in mods.items():
            stack.callback(mod.register_forward_hook(record(key)).remove)
        with torch.no_grad():
            model(input_ids=ids.to(dev), attention_mask=am.to(dev), position_ids=(am.cumsum(-1) - 1).clamp(min=0).to(dev),
                  use_cache=False)

    state = {"prefilled": False}  # only the first forward call (the prompt's prefill) is swapped

    def swap(key):
        def hook(module, args, out):
            t = out[0] if isinstance(out, tuple) else out
            if state["prefilled"] or t.shape[0] != sel.shape[0] or t.shape[1] != width:
                return None
            if key == "last":
                state["prefilled"] = True
            t = torch.where(sel, got[key], t)
            return (t, *out[1:]) if isinstance(out, tuple) else t
        return hook

    with ExitStack() as stack:
        for key, mod in mods.items():
            stack.callback(mod.register_forward_hook(swap(key)).remove)
        yield
