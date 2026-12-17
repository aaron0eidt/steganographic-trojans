"""The attackers' differentiable attention rows (:mod:`stegleak.workflows.adaptive.attention_stats`): the recomputed
rows equal the model's own attention weights (eager, right-padded rows, position ids from the model's default and
given explicitly), gradients reach the weights, and the smooth AUROC and maximum behave as their exact versions."""

from __future__ import annotations

import pytest
import torch
from conftest import tiny_qwen3

from stegleak.workflows.adaptive.attention_stats import (
    QueryAttention,
    grad_eval_mode,
    head_geometry,
    smooth_max,
    soft_auroc,
)


@pytest.mark.parametrize("explicit_positions", [False, True])
def test_the_recomputed_rows_are_the_models_own_attention_weights(explicit_positions):
    model = tiny_qwen3(layers=3)
    model.config._attn_implementation = "eager"
    ids = torch.randint(5, 64, (3, 10))
    mask = torch.ones(3, 10, dtype=torch.long)
    mask[1, 7:] = 0  # right padding
    mask[2, 4:] = 0
    queries = torch.tensor([[2, 9], [6, -1], [0, 3]])
    kwargs = {"position_ids": torch.arange(10).expand(3, -1)} if explicit_positions else {}
    with torch.no_grad(), QueryAttention(model, queries, mask) as qa:
        out = model(input_ids=ids, attention_mask=mask, output_attentions=True, **kwargs)
    assert head_geometry(model) == (4, 2, 8)
    for layer, attn in enumerate(out.attentions):  # [B, H, T, T]
        got = qa.probs[layer]
        for b in range(3):
            for j, q in enumerate(queries[b].tolist()):
                if q < 0:
                    assert torch.all(got[b, :, j] == 0)
                else:
                    torch.testing.assert_close(got[b, :, j], attn[b, :, q].float(), rtol=1e-5, atol=1e-6)
    assert qa.stacked().shape == (3, 3, 4, 2, 10)


def test_gradients_of_the_rows_reach_the_projections():
    model = tiny_qwen3(layers=2)
    ids = torch.randint(5, 64, (2, 8))
    with grad_eval_mode(model), QueryAttention(model, torch.tensor([[7], [5]]), torch.ones(2, 8), layers=[1]) as qa:
        model(input_ids=ids)
        loss = qa.probs[1][..., 0].sum()
    loss.backward()
    q_proj = model.model.layers[1].self_attn.q_proj.weight
    assert q_proj.grad is not None and q_proj.grad.abs().sum() > 0
    assert 0 not in qa.probs  # only the layers asked for


def test_the_smooth_auroc_and_maximum_follow_their_exact_versions():
    pos, neg = torch.tensor([[3.0], [2.0]]), torch.tensor([[0.0], [1.0], [2.5]])
    sharp = soft_auroc(pos, neg, temperature=1e-3)
    assert sharp.shape == (1,) and abs(float(sharp) - 5 / 6) < 1e-3  # 5 of the 6 pairs ordered
    assert abs(float(soft_auroc(neg, neg, temperature=1.0)) - 0.5) < 1e-6
    x = torch.tensor([0.1, 0.7, 0.3])
    assert 0.7 - 1e-6 <= float(smooth_max(x, 50.0)) <= 0.7 + torch.log(torch.tensor(3.0)).item() / 50
