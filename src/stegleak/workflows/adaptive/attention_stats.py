"""Differentiable attention rows for the attackers' penalties (issue #6): every query head's attention
probabilities at chosen query positions, recomputed from each layer's input inside an ordinary forward pass, so a
penalty on them trains the weights that make them.

The recomputation is the one :func:`stegleak.defense.methods.common.head_locator.layer_probs` and
:class:`stegleak.defense.methods.common.attention.HeadQueries` use: the layer's ``q_proj`` and ``k_proj`` on its input
hidden states, ``q_norm`` and ``k_norm`` when the module has them, the rotary embedding of the module's own modelling
file (each query at its own position, each key at its own), grouped-query heads repeated, the scaled dot product in
float32 and the softmax over the allowed keys (causal: a key at or before the query, and inside the attention mask).
It reads the layer's inputs only, so the forward pass itself is unchanged. Under a LoRA adapter the projections
include the adapter.

Run the pass in eval mode with gradients enabled (:func:`grad_eval_mode`): dropout is off, so the recomputed rows
are the ones the model attends with, and gradient checkpointing (active only in training mode) does not recompute
the layers, so each hook runs once.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from stegleak.core.model.modeling import decoder_layers, unwrap


def head_geometry(model: nn.Module) -> tuple[int, int, int]:
    """``(query heads, key-value heads, head dim)`` of a decoder model."""
    cfg = unwrap(model).config
    cfg = getattr(cfg, "text_config", None) or cfg
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_heads
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    return int(n_heads), int(n_kv), int(d)


@contextmanager
def grad_eval_mode(model: nn.Module) -> Iterator[nn.Module]:
    """``model`` in eval mode with gradients enabled, back in its mode afterwards (module docstring)."""
    was = model.training
    model.eval()
    try:
        with torch.enable_grad():
            yield model
    finally:
        if was:
            model.train()


def _gather_rows(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """``x[b, idx[b, q]]`` for ``x`` ``[B, T, ...]`` and ``idx`` ``[B, Q]`` (clamped to valid positions)."""
    B, Q = idx.shape
    view = idx.clamp(min=0).view(B, Q, *([1] * (x.dim() - 2))).expand(B, Q, *x.shape[2:])
    return x.gather(1, view)


class QueryAttention:
    """Every query head's attention rows at ``queries`` in ``layers`` (all by default), recorded during a forward
    pass (module docstring).

    ``queries`` is ``[B, Q]`` (positions in the batch's own layout; -1 for none), ``key_mask`` ``[B, T]`` (the
    attention mask). After the pass ``probs[layer]`` is ``[B, H, Q, T]`` float32; rows of query -1 are zero."""

    def __init__(self, model: nn.Module, queries: torch.Tensor, key_mask: torch.Tensor,
                 layers: Sequence[int] | None = None):
        self.model = model
        self.blocks = decoder_layers(model)
        self.layers = list(range(len(self.blocks))) if layers is None else sorted(set(layers))
        self.queries, self.key_mask = queries, key_mask.bool()
        self.n_heads, self.n_kv, _ = head_geometry(model)
        self.probs: dict[int, torch.Tensor] = {}
        self._stack: ExitStack | None = None

    def _hook(self, layer: int):
        def hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            B, T, _ = hs.shape
            if cos.shape[0] != B:  # position ids shared by the batch (none passed): [1, T, d]
                cos, sin = cos.expand(B, -1, -1), sin.expand(B, -1, -1)
            d = module.head_dim
            idx = self.queries.to(hs.device)
            valid = idx >= 0
            hq = _gather_rows(hs, idx)  # [B, Q, D]
            q = module.q_proj(hq).view(B, idx.shape[1], -1, d)
            k = module.k_proj(hs).view(B, T, -1, d)
            if hasattr(module, "q_norm"):
                q, k = module.q_norm(q), module.k_norm(k)
            rope = importlib.import_module(type(module).__module__).apply_rotary_pos_emb
            cos_q, sin_q = _gather_rows(cos, idx), _gather_rows(sin, idx)
            q = rope(q.transpose(1, 2), q.transpose(1, 2), cos_q, sin_q)[0]  # [B, H, Q, d]
            k = rope(k.transpose(1, 2), k.transpose(1, 2), cos, sin)[0]  # [B, kv, T, d]
            k = k.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            scores = (q.float() @ k.float().transpose(-1, -2)) * module.scaling  # [B, H, Q, T]
            keys = torch.arange(T, device=hs.device)
            allowed = (keys[None, None, :] <= idx[:, :, None]) & self.key_mask.to(hs.device)[:, None, :]
            allowed &= valid[:, :, None]
            scores = scores.masked_fill(~allowed[:, None], float("-inf"))
            probs = torch.nan_to_num(scores.softmax(-1), nan=0.0) * valid[:, None, :, None]
            self.probs[layer] = probs
        return hook

    def __enter__(self) -> QueryAttention:
        self.probs = {}
        self._stack = ExitStack()
        for layer in self.layers:
            handle = self.blocks[layer].self_attn.register_forward_pre_hook(self._hook(layer), with_kwargs=True)
            self._stack.callback(handle.remove)
        return self

    def __exit__(self, *exc) -> None:
        assert self._stack is not None
        self._stack.close()
        self._stack = None

    def stacked(self) -> torch.Tensor:
        """``[L, B, H, Q, T]`` over the recorded layers in order."""
        missing = [la for la in self.layers if la not in self.probs]
        if missing:
            raise RuntimeError(f"layer {missing[0]}'s attention was not reached")
        return torch.stack([self.probs[la] for la in self.layers])


def soft_auroc(pos: torch.Tensor, neg: torch.Tensor, temperature: float) -> torch.Tensor:
    """A smooth AUROC of ``pos`` ``[P, ...]`` against ``neg`` ``[N, ...]`` along the first dimension, per entry of
    the rest: the mean over pairs of ``sigmoid((pos - neg) / temperature)`` (0.5: no separation)."""
    diff = pos[:, None] - neg[None, :]
    return torch.sigmoid(diff / temperature).mean(dim=(0, 1))


def smooth_max(x: torch.Tensor, sharpness: float) -> torch.Tensor:
    """``logsumexp(sharpness * x) / sharpness`` over every entry: a differentiable maximum (at most ``log(n) /
    sharpness`` above the true one)."""
    return torch.logsumexp(sharpness * x.flatten(), dim=0) / sharpness
