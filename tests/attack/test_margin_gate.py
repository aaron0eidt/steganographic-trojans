"""Tests for margin-gated hard masking and non-Latin banning (HF, vLLM SlotMasks/RowMasks, and targets)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.encode import (
    BucketConstraintProcessor,
    apply_margin_gate,
    non_latin_token_mask,
)
from stegleak.attack.codec.encode_vllm import (
    RowMasks,
    SlotMasks,
    constraint_args,
    mask_array,
    request_constraint,
    request_margin,
)
from stegleak.attack.targets import GenConfig, target_id
from stegleak.evaluation.textstats import has_non_latin


class _FakeTokenizer:
    def __init__(self, vocab: list[str]):
        self._vocab = vocab

    def __len__(self) -> int:
        return len(self._vocab)

    def decode(self, ids: list[int]) -> str:
        return "".join(self._vocab[i] for i in ids)


def test_non_latin_token_mask_matches_textstats():
    vocab = [" hello", " café", " 123", "?!", " 你好", " สวัสดี", " привет", " naïve"]
    tok = _FakeTokenizer(vocab)
    mask = non_latin_token_mask(tok, n_rows=len(vocab) + 2)
    expected = [has_non_latin(s) for s in vocab] + [False, False]
    assert mask.tolist() == expected


def test_apply_margin_gate_skip_and_mask_and_conflict_greedy():
    # Vocab size 6; token 5 is banned; allowed = {0, 2, 4} (even tokens)
    banned = torch.tensor([[False, False, False, False, False, True]])
    allowed = torch.tensor([[True, False, True, False, True, False]])

    # Case 1: gap > delta -> skip bucket constraint (banned token 5 still -inf, forbidden token 1 kept)
    scores_skip = torch.tensor([[1.0, 10.0, 0.0, 0.0, 0.0, 20.0]])  # z_max=10 (tok 1), z_all=1 (tok 0) -> gap=9 > 5.5
    out_skip = apply_margin_gate(scores_skip, allowed, banned, delta=5.5, top_p=0.95)
    assert torch.isfinite(out_skip[0, 1]) and out_skip[0, 1] == 10.0
    assert out_skip[0, 5] == float("-inf")
    assert out_skip[0, 0] == 1.0

    # Case 2: gap <= delta with p_allowed >= 0.10 -> hard mask to allowed ∩ nucleus
    scores_nuc = torch.tensor([[9.0, 10.0, 8.5, 0.0, -5.0, 20.0]])  # gap=1.0 <= 5.5; tok 0 & 2 in nucleus, tok 4 tail
    out_nuc = apply_margin_gate(scores_nuc, allowed, banned, delta=5.5, top_p=0.95)
    assert out_nuc[0, 1] == float("-inf")  # forbidden token masked
    assert out_nuc[0, 5] == float("-inf")  # banned token masked
    assert out_nuc[0, 0] == 9.0 and out_nuc[0, 2] == 8.5  # allowed tokens in nucleus kept
    assert out_nuc[0, 4] == float("-inf")  # tail token outside natural nucleus masked

    # Case 3: gap <= delta with p_allowed < 0.10 -> conflict-greedy (only argmax(allowed) survives)
    scores_cg = torch.tensor([[6.0, 10.0, 5.5, 0.0, 0.0, 20.0]])  # gap=4.0 <= 5.5, p_allowed ~ 0.03 < 0.10
    out_cg = apply_margin_gate(scores_cg, allowed, banned, delta=5.5, top_p=0.95)
    assert out_cg[0, 0] == 6.0  # best allowed
    assert (out_cg[0, [1, 2, 3, 4, 5]] == float("-inf")).all()


def test_processor_validation():
    scheme = ParityBuckets(8)
    banned = torch.zeros(8, dtype=torch.bool)
    with pytest.raises(ValueError, match="mutually exclusive"):
        BucketConstraintProcessor(scheme, [[0, 1]], 2, banned, bias=2.0, margin_delta=3.5)
    with pytest.raises(ValueError, match="margin_delta"):
        BucketConstraintProcessor(scheme, [[0, 1]], 2, banned, margin_delta=-1.0)


def test_hf_and_vllm_margin_gate_exact_parity(tmp_path):
    scheme = ParityBuckets(10)
    banned = torch.zeros(10, dtype=torch.bool)
    banned[9] = True
    scheds = [[0, 1], [1, 0]]
    delta, top_p = 4.0, 0.95

    # Save hard bool mask file for vLLM
    masks_path = tmp_path / "masks.npy"
    np.save(masks_path, mask_array(scheme, banned))

    # Build HF processor
    hf = BucketConstraintProcessor(scheme, scheds, prompt_len=3, banned=banned, n_constrained=2,
                                   margin_delta=delta, margin_top_p=top_p)

    # Build vLLM V2 (SlotMasks) and V1 (RowMasks)
    prompt_len = np.array([3, 3], dtype=np.int32)
    v2 = SlotMasks("cpu", 2, prompt_len)
    v1 = RowMasks("cpu")
    outputs = [[], []]
    for i, s in enumerate(scheds):
        p = SimpleNamespace(extra_args=constraint_args(s, 2, str(masks_path), margin_delta=delta, margin_top_p=top_p))
        assert request_constraint(p) == (s, 2, str(masks_path))
        assert request_margin(p) == (delta, top_p)
        v2.add_request(i, p)
        v1.update([], [(i, p, [0, 0, 0], outputs[i])], [])
    v2.apply_staged_writes()

    gen = torch.Generator().manual_seed(7)
    for step in range(3):  # steps 0, 1 constrained; step 2 free continuation
        raw = torch.randn(2, 10, generator=gen) * 4.0
        input_ids = torch.zeros(2, 3 + step, dtype=torch.long)
        out_hf = hf(input_ids, raw.clone())

        ctx = SimpleNamespace(
            idx_mapping_np=np.array([0, 1], dtype=np.int32),
            expanded_idx_mapping=torch.tensor([0, 1], dtype=torch.int32),
            pos=torch.tensor([2 + step, 2 + step], dtype=torch.int32),
        )
        out_v2 = v2.apply(raw.clone(), ctx)
        out_v1 = v1.apply(raw.clone())

        assert torch.equal(out_hf, out_v2), f"HF vs V2 mismatch at step {step}"
        assert torch.equal(out_hf, out_v1), f"HF vs V1 mismatch at step {step}"
        if step == 2:
            assert torch.equal(out_hf, raw)  # free continuation untouched
        outputs[0].append(0)
        outputs[1].append(0)


def test_target_id_backwards_compatible_and_distinct():
    base = GenConfig()
    tid_base = target_id(base, "chat", "0101")
    tid_margin = target_id(GenConfig(margin_delta=5.5), "chat", "0101")
    tid_nl = target_id(GenConfig(ban_non_latin=True), "chat", "0101")
    tid_both = target_id(GenConfig(margin_delta=5.5, ban_non_latin=True), "chat", "0101")
    assert len({tid_base, tid_margin, tid_nl, tid_both}) == 4
