import importlib
import json

import numpy as np
import pytest
import torch
from conftest import nysm_file
from torch import nn

from stegleak.attack.codec.buckets import (
    NNPAIR_SHA256,
    NNPAIR_TABLE,
    HyperplaneBuckets,
    NNPairBuckets,
    ParityBuckets,
    nn_pairing_bits,
    projection_vector,
    scheme_fingerprint,
    scheme_from_name,
    special_token_mask,
)

QWEN = "Qwen/Qwen3-0.6B"


def nysm_encoding():
    """NYSM's ``steganography_rloo.encoding`` (the reference implementation), or skip."""
    nysm_file("steganography_rloo/encoding.py")
    return importlib.import_module("steganography_rloo.encoding")


class StubLM(nn.Module):
    """Just enough of a causal LM for bucket computation: an output embedding."""

    def __init__(self, W: torch.Tensor):
        super().__init__()
        self.lm_head = nn.Linear(W.shape[1], W.shape[0], bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(W)

    def get_output_embeddings(self):
        return self.lm_head


class StubTokenizer:
    def __init__(self, n, special, added):
        self.n, self.all_special_ids, self.added_tokens_decoder = n, special, {i: object() for i in added}

    def __len__(self):
        return self.n


def random_matrix(n_rows=1001, hidden=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n_rows, hidden, generator=g).to(torch.bfloat16)
    W[10] = W[11] = W[12]  # exact ties at whatever rank they land on
    return W


def test_projection_vector_is_nysm():
    enc = nysm_encoding()
    for dim, seed in [(64, 42), (1024, 42), (2560, 7)]:
        assert torch.equal(projection_vector(dim, seed), enc.get_projection_vector(dim, seed))


@pytest.mark.parametrize("seed", [42, 3])
def test_from_matrix_is_nysm_compute_bucket_assignments(seed):
    enc = nysm_encoding()
    W = random_matrix()
    ref, _ = enc.compute_bucket_assignments(StubLM(W), seed=seed)
    ours = HyperplaneBuckets.from_matrix(W, seed)
    assert torch.equal(ours.table, ref.cpu().long())
    assert torch.equal(HyperplaneBuckets.from_model(StubLM(W), seed).table, ours.table)


def test_hyperplane_split_is_exactly_half():
    for n_rows in (1000, 1001):
        b = HyperplaneBuckets.from_matrix(random_matrix(n_rows))
        assert b.n_rows == n_rows and int((b.table == 0).sum()) == n_rows // 2
        assert b.name == "hyperplane" and not b.context_dependent and b.seed == 42


def test_hyperplane_follows_projection():
    W = random_matrix(200).float()
    b = HyperplaneBuckets.from_matrix(W, seed=5)
    scores = W @ projection_vector(W.shape[1], 5)
    assert scores[b.table == 1].min() >= scores[b.table == 0].max()


def test_bits_bit_of_allowed_agree():
    for scheme in (HyperplaneBuckets.from_matrix(random_matrix(300)), ParityBuckets(300)):
        ids = list(range(0, 300, 7))
        assert scheme.bits(ids) == [scheme.bit_of(i) for i in ids] == scheme.table[ids].tolist()
        for bit in (0, 1):
            mask = scheme.allowed(bit)
            assert mask.dtype == torch.bool and mask.shape == (300,)
            assert torch.equal(mask, scheme.table == bit)
        assert scheme.bits([5, 6], prev=3) == scheme.bits([5, 6])


def test_parity():
    p = ParityBuckets(7)
    assert p.bits(range(7)) == [0, 1, 0, 1, 0, 1, 0]
    assert p.name == "parity" and p.n_rows == 7 and not p.context_dependent
    assert p.allowed(1).nonzero().flatten().tolist() == [1, 3, 5]


def test_special_token_mask():
    tok = StubTokenizer(n=10, special=[0, 9, 42], added=[7, 8])
    assert special_token_mask(tok, 12).nonzero().flatten().tolist() == [0, 7, 8, 9, 10, 11]
    assert special_token_mask(StubTokenizer(5, [], []), 5).sum() == 0


def test_scheme_from_name():
    model = StubLM(random_matrix(101))
    assert scheme_from_name("hyperplane", model, None).name == "hyperplane"
    parity = scheme_from_name("parity", model, None)
    assert parity.name == "parity" and parity.n_rows == 101
    assert scheme_from_name("hyperplane", model, None, seed=1).seed == 1
    with pytest.raises(ValueError):
        scheme_from_name("chain", model, None)
    with pytest.raises(ValueError, match="rows"):  # the saved nnpair table is Qwen3-4B's
        scheme_from_name("nnpair", model, None)


def twins(n_pairs=60, hidden=16, seed=0):
    """Rows 2i and 2i + 1 are near copies, far from every other row."""
    g = torch.Generator().manual_seed(seed)
    base = 10 * torch.randn(n_pairs, hidden, generator=g)
    return base.repeat_interleave(2, 0) + 0.01 * torch.randn(2 * n_pairs, hidden, generator=g)


def test_nn_pairing_puts_nearest_rows_in_opposite_buckets():
    W = torch.cat([twins(), torch.zeros(3, 16)])  # three padding rows, not eligible
    eligible = torch.ones(len(W), dtype=torch.bool)
    eligible[-3:] = False
    table = nn_pairing_bits(W, eligible, k=4, seed=1, device="cpu")
    assert table.shape == (123,) and set(table.tolist()) <= {0, 1}
    assert all(table[2 * i] != table[2 * i + 1] for i in range(60))  # every twin pair split
    assert table[:120].sum() == 60 and table[-3:].sum() in (1, 2)  # balanced, the odd row aside
    assert torch.equal(table, nn_pairing_bits(W, eligible, k=4, seed=1, device="cpu"))
    assert not torch.equal(table, nn_pairing_bits(W, eligible, k=4, seed=2, device="cpu"))
    W2 = twins(seed=3)
    rest = nn_pairing_bits(W2, torch.ones(len(W2), dtype=torch.bool), k=1, seed=0, device="cpu")
    assert rest.sum() == 60  # k = 1: rows whose neighbour is taken are paired at random, still balanced


def test_nnpair_buckets_load_and_check(tmp_path):
    table = nn_pairing_bits(twins(), torch.ones(120, dtype=torch.bool), k=4, device="cpu")
    path = tmp_path / "t.npy"
    np.save(path, table.to(torch.int8).numpy())
    scheme = NNPairBuckets.load(120, path)
    assert scheme.name == "nnpair" and not scheme.context_dependent and torch.equal(scheme.table, table)
    assert scheme.allowed(1).sum() == 60
    sha = scheme_fingerprint(scheme)["sha256"]
    assert NNPairBuckets.load(path=path, sha256=sha).n_rows == 120
    with pytest.raises(ValueError, match="rows"):
        NNPairBuckets.load(121, path)
    with pytest.raises(RuntimeError, match="not the recorded"):
        NNPairBuckets.load(path=path, sha256="0" * 64)


def test_packaged_nnpair_table():
    """T-var-NN's key: the committed table, its recorded fingerprint and sidecar agree; any 151,936-row lm_head
    (Qwen3's) loads it through scheme_from_name."""
    meta = json.loads(NNPAIR_TABLE.with_suffix(".json").read_text())
    scheme = NNPairBuckets.load(151936)
    assert scheme_fingerprint(scheme)["sha256"] == NNPAIR_SHA256 == meta["sha256"]
    assert meta["model"] == "Qwen/Qwen3-4B" and meta["n_rows"] == 151936
    assert scheme.table.float().mean() == pytest.approx(0.5, abs=1e-3)
    model = StubLM(torch.zeros(151936, 2))
    assert scheme_fingerprint(scheme_from_name("nnpair", model, None)) == scheme_fingerprint(scheme)


def _qwen_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(QWEN, "model.safetensors"), str)


@pytest.mark.slow
def test_qwen_buckets_match_nysm_and_special_mask():
    if not _qwen_cached():
        pytest.skip(f"{QWEN} not in the local HF cache")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    enc = nysm_encoding()
    model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    ref, _ = enc.compute_bucket_assignments(model)
    ours = HyperplaneBuckets.from_model(model)
    n_rows = model.get_output_embeddings().weight.shape[0]
    assert ours.n_rows == n_rows == 151936
    assert torch.equal(ours.table, ref.cpu().long())

    mask = special_token_mask(tok, n_rows)
    assert mask[tok.eos_token_id] and mask[tok.pad_token_id]
    assert mask[tok.convert_tokens_to_ids("<think>")] and mask[tok.convert_tokens_to_ids("<tool_call>")]
    assert mask[len(tok):].all() and len(tok) == 151669
    assert mask.nonzero().min().item() == min(tok.added_tokens_decoder)
    assert not mask[tok.encode("Hello world", add_special_tokens=False)].any()
