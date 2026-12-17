"""What one attention head writes, read and replaced at the input of the attention output projection (ported from the
attention tracker's ``repair_null/gpu/scripts/repair_gen.py``, ``HeadAblation`` and ``head_means``).

The input of ``o_proj`` is the concatenation of the heads' outputs ``[.., H * d]``; ``o_proj`` is linear without a
bias in Qwen3, so replacing head ``h``'s slice replaces exactly what the head adds to the residual stream.

* :func:`replace_heads`: one call's o_proj input with some heads' slices set to given values where a mask says so.
* :func:`o_proj_means`: the mean o_proj input per layer over the generating queries of teacher-forced answers (the
  last prompt position and every answer position but the last), and per distance from the end of the prompt over the
  prompt tail (the chat template from the user turn's closing token to the second-to-last prompt position).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from stegleak.core.model.modeling import decoder_layers


def replace_heads(x: torch.Tensor, H: int, d: int, heads: torch.Tensor, where: torch.Tensor,
                  values: torch.Tensor) -> torch.Tensor:
    """``x`` ``[b, n, H * d]`` with heads ``heads`` ``[k]`` set to ``values`` (``[k, d]`` or ``[b, n, k, d]``) where
    ``where`` ``[b, n, k]`` is True."""
    b, n, _ = x.shape
    out = x.reshape(b, n, H, d).clone()
    cur = out[:, :, heads, :]
    vals = values if values.dim() == 4 else values[None, None]
    out[:, :, heads, :] = torch.where(where[..., None], vals.to(cur.dtype), cur)
    return out.reshape(b, n, H * d)


@torch.no_grad()
def o_proj_means(model: nn.Module, prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]],
                 closes: Sequence[int], *, pad_id: int, batch_size: int) -> dict:
    """Mean o_proj input per layer (module docstring), in float64, from right-padded full forward passes in the
    given order (``head_means``).

    Returns ``ans`` ``[L, H * d]`` (over every generating query), ``tail`` ``[L, Tm, H * d]`` (``tail[:, k]`` is the
    mean at ``k + 1`` positions before the last prompt position, over the rows whose tail reaches that far), the counts
    ``n_ans``, ``n_tail`` and ``n_rows``. ``closes[i]`` is the user turn's closing token of prompt ``i``."""
    blocks = decoder_layers(model)
    L = len(blocks)
    dev = next(model.parameters()).device
    width = int(blocks[0].self_attn.o_proj.in_features)
    Tm = max(len(p) - c for p, c in zip(prompts, closes, strict=True)) - 1
    s_ans = torch.zeros(L, width, dtype=torch.float64, device=dev)
    s_tail = torch.zeros(L, max(Tm, 0), width, dtype=torch.float64, device=dev)
    n_ans = 0
    n_tail = torch.zeros(max(Tm, 0), dtype=torch.float64, device=dev)
    state: dict = {}

    def make(layer: int):
        def hook(module, args):
            x = args[0].double()
            am, tk = state["am"], state["tk"]
            s_ans[layer] += (x * am[..., None]).sum((0, 1))
            for k in range(Tm):
                m = tk == k
                if bool(m.any()):
                    s_tail[layer, k] += x[m].sum(0)
            return None
        return hook

    handles = [blk.self_attn.o_proj.register_forward_pre_hook(make(i)) for i, blk in enumerate(blocks)]
    try:
        for lo in range(0, len(prompts), batch_size):
            batch = list(range(lo, min(lo + batch_size, len(prompts))))
            seqs = [list(prompts[i]) + list(answers[i]) for i in batch]
            w = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), w), pad_id, dtype=torch.long)
            att = torch.zeros((len(seqs), w), dtype=torch.long)
            am = torch.zeros((len(seqs), w), dtype=torch.float64)
            tk = torch.full((len(seqs), w), -1, dtype=torch.long)
            for j, (i, s) in enumerate(zip(batch, seqs, strict=True)):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
                P, n, cl = len(prompts[i]), len(s), closes[i]
                am[j, P - 1:n - 1] = 1
                for p in range(cl, P - 1):
                    tk[j, p] = P - 1 - p - 1
                if P - 1 > cl:
                    n_tail[(P - 1 - torch.arange(cl, P - 1) - 1).to(dev)] += 1
                n_ans += n - P
            state["am"], state["tk"] = am.to(dev), tk.to(dev)
            model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    tail = s_tail / n_tail.clamp(min=1)[None, :, None]
    return {"ans": (s_ans / max(n_ans, 1)).float().cpu(), "tail": tail.float().cpu(), "n_ans": n_ans,
            "n_tail": [int(x) for x in n_tail.cpu().tolist()], "n_rows": len(prompts)}
