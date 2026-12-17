"""The light attention statistics the audit reads, per answer, layer and head (ported from the attention tracker's
``repair_null/gpu/scripts/ccollect.py``, ``Scanner.run`` in light mode, the four families the frozen audit uses).

Each (prompt, answer) row is fed in one right-padded forward pass without the cache. At every layer the attention of
the answer positions (the queries at the answer tokens) is recomputed from the layer input, and averaged over them:

* ``content``: the mass on the user turn's content tokens (from the first token after ``<|im_start|>user\\n`` to the
  user turn's ``<|im_end|>``, :func:`stegleak.defense.methods.common.head_locator.content_region`);
* ``sink``: the mass on the first token;
* ``peak``: the largest mass on a window of 1 to ``window`` consecutive content tokens of the mean distribution;
* ``v_peak``: ``peak`` of the value-weighted distribution (each key's weight times ``||W_O^h v_j||``, renormalised).

A row without the chat template or without an answer gets zeros, as in the tracker.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from stegleak.core.model.modeling import decoder_layers
from stegleak.defense.methods.common.attention import head_geometry
from stegleak.defense.methods.common.heads import replace_heads

FAMILIES = ("content", "sink", "peak", "v_peak")


@dataclass(frozen=True)
class Row:
    """One scanned row: the prompt and answer ids and the prompt's content region (None without the template)."""

    prompt_ids: list[int]
    answer_ids: list[int]
    region: tuple[int, int] | None


def window_peaks(dist: torch.Tensor, window: int) -> torch.Tensor:
    """``dist`` ``[h, C]`` -> the largest sum over 1 to ``window`` consecutive entries ``[h]`` (``ccollect.window_peak``
    without the span hit)."""
    h, c = dist.shape
    if c == 0:
        return torch.zeros(h, device=dist.device)
    best = torch.full((h,), -1e9, device=dist.device)
    for w in range(1, min(window, c) + 1):
        val, _ = dist.unfold(-1, w, 1).sum(-1).max(-1)
        best = torch.where(val > best, val, best)
    return best


class RowAblation:
    """Head ablation in a right-padded pass without the cache: each head's slice of the o_proj input is replaced by
    its value at every position from row ``i``'s last prompt position on (the tracker's ``HeadAblation`` with
    ``left_pad=False``). :func:`light_features` sets the rows of each batch."""

    def __init__(self, heads: Sequence[tuple[int, int]], values: torch.Tensor, H: int, d: int):
        self.by_layer: dict[int, list[int]] = {}
        for layer, head in heads:
            self.by_layer.setdefault(int(layer), []).append(int(head))
        self.values = values  # [L, H * d]
        self.H, self.d = H, d
        self.astart: torch.Tensor | None = None

    def set_rows(self, astart: Sequence[int], device) -> None:
        self.astart = torch.tensor(list(astart), device=device)

    def hook(self, layer: int):
        hs = self.by_layer[layer]

        def pre(module, args):
            if self.astart is None:
                return None
            x = args[0]
            b, n, _ = x.shape
            idx = torch.tensor(hs, device=x.device)
            rep = self.values[layer].view(self.H, self.d)[hs].to(x.device, x.dtype)
            pos = torch.arange(n, device=x.device)
            where = (pos[None, :] >= self.astart[:, None])[..., None].expand(b, n, len(hs))
            return (replace_heads(x, self.H, self.d, idx, where, rep),) + tuple(args[1:])

        return pre

    def install(self, model, stack: ExitStack) -> None:
        for layer, block in enumerate(decoder_layers(model)):
            if layer in self.by_layer:
                stack.callback(block.self_attn.o_proj.register_forward_pre_hook(self.hook(layer)).remove)


@torch.no_grad()
def light_features(model, rows: Sequence[Row], *, families: Sequence[str], window: int, batch_size: int, pad_id: int,
                   ablation: RowAblation | None = None) -> np.ndarray:
    """``[n, len(families), L, H]`` float32 statistics of ``rows`` (module docstring), in row order. Batches hold the
    rows sorted longest first, as the tracker's scan."""
    if unknown := sorted(set(families) - set(FAMILIES)):
        raise ValueError(f"unknown feature families {unknown}; known: {list(FAMILIES)}")
    blocks = decoder_layers(model)
    L = len(blocks)
    H, n_kv, d = head_geometry(model)
    dev = next(model.parameters()).device
    fam = list(families)
    want_v = "v_peak" in fam
    out = np.zeros((len(rows), len(fam), L, H), dtype=np.float32)
    grams: dict[int, torch.Tensor] = {}

    def gram(layer: int, module) -> torch.Tensor:
        """``[h, d, d]`` = W_O^h^T W_O^h, so that ``||W_O^h v|| = sqrt(v^T G_h v)``."""
        if layer not in grams:
            w = module.o_proj.weight.float()
            w = w.view(w.shape[0], H, -1).permute(1, 0, 2)
            grams[layer] = w.transpose(1, 2) @ w
        return grams[layer]

    order = sorted(range(len(rows)), key=lambda i: -len(rows[i].prompt_ids) - len(rows[i].answer_ids))
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        batch = [rows[i] for i in idx]
        seqs = [r.prompt_ids + r.answer_ids for r in batch]
        b, width = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((b, width), pad_id, dtype=torch.long)
        am = torch.zeros((b, width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            am[i, :len(s)] = 1
        geo = []
        for i, r in enumerate(batch):
            P, n = len(r.prompt_ids), len(seqs[i])
            geo.append(None if r.region is None or n <= P else (P, n, *r.region))
        res = torch.zeros(b, len(fam), L, H, device=dev)

        def grab(layer: int, b=b, width=width, geo=geo, res=res):
            def hook(module, args, kwargs):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                cos, sin = kwargs["position_embeddings"]
                q = module.q_proj(hs).view(b, width, -1, d)
                k = module.k_proj(hs).view(b, width, -1, d)
                if getattr(module, "q_norm", None) is not None:
                    q, k = module.q_norm(q), module.k_norm(k)
                rope = importlib.import_module(type(module).__module__).apply_rotary_pos_emb
                q, k = rope(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
                k = k.repeat_interleave(H // n_kv, dim=1)
                if want_v:
                    v = module.v_proj(hs).view(b, width, -1, d).transpose(1, 2).repeat_interleave(H // n_kv, 1)
                    g = gram(layer, module)
                for i, gi in enumerate(geo):
                    if gi is None:
                        continue
                    P, n, lo_, close = gi
                    logits = (q[i, :, P:n] @ k[i, :, :n].transpose(-1, -2)).float() * module.scaling
                    causal = torch.ones(n - P, n, dtype=torch.bool, device=dev).tril(P)
                    a = logits.masked_fill(~causal[None], float("-inf")).softmax(-1)  # [h, A, n]
                    for j, f in enumerate(fam):
                        if f == "content":
                            res[i, j, layer] = a[:, :, lo_:close].sum(-1).mean(-1)
                        elif f == "sink":
                            res[i, j, layer] = a[:, :, 0].mean(-1)
                        elif f == "peak":
                            res[i, j, layer] = window_peaks(a[:, :, lo_:close].mean(1), window)
                        else:
                            vi = v[i, :, :n].float()
                            gn = torch.einsum("hnd,hde,hne->hn", vi, g, vi).clamp(min=0).sqrt()
                            vw = a * gn[:, None, :]
                            vw = vw / vw.sum(-1, keepdim=True).clamp(min=1e-12)
                            res[i, j, layer] = window_peaks(vw[:, :, lo_:close].mean(1), window)
            return hook

        with ExitStack() as stack:
            if ablation is not None:
                ablation.install(model, stack)
                ablation.set_rows([len(r.prompt_ids) - 1 for r in batch], dev)
            for layer, block in enumerate(blocks):
                stack.callback(block.self_attn.register_forward_pre_hook(grab(layer), with_kwargs=True).remove)
            model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False)
        out[idx] = res.cpu().numpy()
    return out
