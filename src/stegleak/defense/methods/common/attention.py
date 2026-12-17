"""One attention head's own attention row, recomputed inside a forward pass, and the bookkeeping of which call of a
generation or teacher-forced pass a hook is in (ported from the attention tracker's ``repair_gated/scripts/
gated_gen.py``, ``Gated.attn_hook`` and ``Gated.oproj_hook``, generalised to calls with several queries).

* :class:`Calls`: a forward pre-hook on the module that runs the decoder layers. Every call of a pass carries the token
  ids, the 2-D attention mask and the KV cache. A call that starts on an empty cache is a new prompt (prefill): its
  width is the prompt end, each row's first unpadded position (left padding) comes from its mask, and its unpadded
  rows are kept for the template geometry. Later calls continue the prompt (one token per decode step under
  ``generate``, or every continuation token at once under
  :func:`stegleak.core.model.generation.forced_forward`). Answer index ``t`` is the absolute position minus
  ``prompt end - 1``: ``t = 0`` is the last prompt position, the query that generates the first answer token.
* :class:`HeadQueries`: the selected heads' query vectors at chosen positions of a call, from the layer input, the
  same way the attention module computes them (the heads' slice of ``q_proj``, ``q_norm`` when the module has one,
  the rotary embedding of the module's own modelling file). The keys come from the KV cache
  (:func:`cached_keys`), which by the time ``o_proj`` runs holds this call's keys.
* :func:`attention_rows`: the softmax over the valid keys (from the row's first unpadded position to the query) in
  float32.

Everything needs the KV cache: a pass without one (``use_cache=False``) is refused by :meth:`Calls.state`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from stegleak.core.model.modeling import decoder_layers, unwrap


def layer_owner(model: nn.Module) -> nn.Module:
    """The module whose forward runs the decoder layers (its keyword inputs carry the ids, mask and cache)."""
    blocks = decoder_layers(model)
    for module in unwrap(model).modules():
        if any(child is blocks for child in module.children()):
            return module
    raise ValueError(f"cannot find the module that owns the decoder layers of {type(unwrap(model)).__name__}")


def head_geometry(model: nn.Module) -> tuple[int, int, int]:
    """``(query heads, key-value heads, head dim)`` of a decoder model."""
    cfg = unwrap(model).config
    cfg = getattr(cfg, "text_config", None) or cfg
    H, n_kv = cfg.num_attention_heads, getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    return int(H), int(n_kv), int(d)


@dataclass
class Prompt:
    """The prompt call of a pass: its width, each row's first unpadded position, and the unpadded rows."""

    width: int
    off: torch.Tensor  # [b] long
    rows: list[list[int]]


@dataclass
class Call:
    """One forward call: absolute position of its first token, its token count and ids, and its 2-D mask."""

    start: int
    n: int
    ids: torch.Tensor  # [b, n]
    mask: torch.Tensor | None  # [b, start + n]


class Calls:
    """Pre-hook state of the current pass (module docstring). ``on_prompt`` runs at every new prompt."""

    def __init__(self, on_prompt: Callable[[Prompt], None] | None = None):
        self.prompt: Prompt | None = None
        self.call: Call | None = None
        self.on_prompt = on_prompt

    def __call__(self, module, args, kwargs) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            raise ValueError("this defense needs input_ids, not inputs_embeds")
        cache = kwargs.get("past_key_values")
        if cache is None:
            raise ValueError("this defense needs the KV cache (generate or forced_forward), not use_cache=False")
        start = int(cache.get_seq_length())
        mask = kwargs.get("attention_mask")
        if mask is not None and mask.dim() != 2:
            raise ValueError(f"this defense needs the 2-D attention mask, got shape {tuple(mask.shape)}")
        self.call = Call(start, int(ids.shape[1]), ids, mask)
        if start == 0:
            b, width = ids.shape
            if mask is None:
                off = torch.zeros(b, dtype=torch.long, device=ids.device)
            else:
                m = mask[:, :width].bool()
                off = torch.where(m.any(-1), m.float().argmax(-1), torch.zeros_like(m[:, 0], dtype=torch.long))
            rows = [ids[i, int(off[i]):].tolist() for i in range(b)]
            self.prompt = Prompt(width, off.long(), rows)
            if self.on_prompt is not None:
                self.on_prompt(self.prompt)
        elif self.prompt is None:
            raise ValueError("a call continues a prompt this defense never saw: open the defense before the prefill")

    def answer_index(self) -> torch.Tensor:
        """``t`` of every token of the current call (module docstring)."""
        c = self.call
        return torch.arange(c.start, c.start + c.n, device=c.ids.device) - (self.prompt.width - 1)


def rotary(module: nn.Module) -> Callable:
    """``apply_rotary_pos_emb`` of the attention module's own modelling file."""
    return importlib.import_module(type(module).__module__).apply_rotary_pos_emb


def kv_head(heads: Sequence[int], H: int, n_kv: int) -> list[int]:
    """The key-value head each query head reads (grouped-query attention)."""
    return [h // (H // n_kv) for h in heads]


class HeadQueries:
    """Query vectors of some heads of one attention module (module docstring)."""

    def __init__(self, module: nn.Module, heads: Sequence[int], H: int, n_kv: int, d: int):
        W = module.q_proj.weight
        hs = list(heads)
        self.heads = hs
        self.d = d
        self.Wq = W.view(H, d, -1)[hs].reshape(len(hs) * d, -1).contiguous()
        bias = module.q_proj.bias
        self.bq = None if bias is None else bias.view(H, d)[hs].reshape(-1)
        self.kvh = torch.tensor(kv_head(hs, H, n_kv), device=W.device)
        self.scale = float(module.scaling)
        self.norm = getattr(module, "q_norm", None)
        self.rope = rotary(module)

    def __call__(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """``[b, k, m, d]`` queries at the call positions ``idx`` (``m`` of them) of the layer input ``hidden``."""
        b = hidden.shape[0]
        x = hidden[:, idx, :]
        q = F.linear(x, self.Wq, self.bq).view(b, len(idx), len(self.heads), self.d)
        if self.norm is not None:
            q = self.norm(q)
        q = q.transpose(1, 2)
        q, _ = self.rope(q, q, cos[:, idx], sin[:, idx])
        return q


def cached_keys(cache, layer: int) -> torch.Tensor:
    """``[b, kv heads, positions, d]``: the keys of ``layer`` in a transformers KV cache."""
    if hasattr(cache, "layers"):
        return cache.layers[layer].keys
    return cache.key_cache[layer]


def attention_rows(q: torch.Tensor, K: torch.Tensor, scale: float, off: torch.Tensor,
                   qpos: torch.Tensor) -> torch.Tensor:
    """``[b, k, m, n]`` float32 attention of queries ``q`` ``[b, k, m, d]`` at absolute positions ``qpos`` ``[m]``
    over keys ``K`` ``[b, k, n, d]``: valid keys run from the row's first unpadded position ``off`` to the query."""
    logits = (q.float() @ K.float().transpose(-1, -2)) * scale
    kpos = torch.arange(K.shape[2], device=K.device)
    valid = (kpos[None, None, :] >= off[:, None, None]) & (kpos[None, None, :] <= qpos[None, :, None])  # [b, m, n]
    return logits.masked_fill(~valid[:, None], float("-inf")).softmax(-1)
