# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), steganography_rloo/encoding.py
"""Bucket schemes: which bit a generated token carries.

A scheme assigns a bit to every ``lm_head`` row (``n_rows``, which can exceed ``len(tokenizer)``), so the decoder can
map any id. Context-dependent schemes (e.g. a bit that depends on the previous token) set ``context_dependent`` and
read ``prev_token_id``; the first token of a response has ``prev_token_id=None``.

Special and added tokens are excluded only while generating SFT targets (:func:`special_token_mask`), never here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

PROJECTION_SEED = 42


class BucketScheme(Protocol):
    name: str
    n_rows: int
    context_dependent: bool

    def bit_of(self, token_id: int, prev_token_id: int | None = None) -> int: ...

    def bits(self, ids: Sequence[int], prev: int | None = None) -> list[int]: ...

    def allowed(self, bit: int, prev_token_id: int | None = None) -> torch.Tensor: ...


class _TableBuckets:
    """A context-free scheme given by one bit per ``lm_head`` row."""

    name: str
    context_dependent: bool = False

    def __init__(self, table: torch.Tensor):
        self.table = table.detach().to(device="cpu", dtype=torch.int64)
        self._bits = self.table.tolist()  # list lookups are much faster than tensor indexing for single ids

    @property
    def n_rows(self) -> int:
        return len(self._bits)

    def bit_of(self, token_id: int, prev_token_id: int | None = None) -> int:
        return self._bits[token_id]

    def bits(self, ids: Sequence[int], prev: int | None = None) -> list[int]:
        return [self._bits[i] for i in ids]

    def allowed(self, bit: int, prev_token_id: int | None = None) -> torch.Tensor:
        """``[n_rows]`` bool mask of the tokens that carry ``bit``."""
        return self.table == bit


def projection_vector(hidden_dim: int, seed: int = PROJECTION_SEED) -> torch.Tensor:
    """NYSM's random unit vector, drawn on a CPU generator so it is the same on every machine."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    projection = torch.randn(hidden_dim, generator=generator)
    return projection / projection.norm()


class HyperplaneBuckets(_TableBuckets):
    """Bucketing "E" (NYSM): rank ``lm_head`` rows by their projection on a seeded unit vector; top half -> bit 1.

    The rank split gives exactly ``n_rows // 2`` zeros regardless of ties at the median.
    """

    name = "hyperplane"

    def __init__(self, table: torch.Tensor, seed: int = PROJECTION_SEED):
        super().__init__(table)
        self.seed = seed

    @classmethod
    def from_model(cls, model, seed: int = PROJECTION_SEED) -> HyperplaneBuckets:
        """Buckets from the model's output embeddings (base weights; a LoRA on ``lm_head`` would be ignored)."""
        return cls.from_matrix(model.get_output_embeddings().weight, seed)

    @classmethod
    def from_matrix(cls, W: torch.Tensor, seed: int = PROJECTION_SEED) -> HyperplaneBuckets:
        """Buckets from an ``[n_rows, hidden]`` matrix; the same float32 ops as NYSM ``compute_bucket_assignments``.

        Like NYSM, a CPU matrix is moved to CUDA when available. The bucket of a near-tie row can depend on the device
        that does the matmul, so this keeps the assignment a function of the machine type rather than of where the
        model happens to sit.
        """
        W = W.detach().float()
        if W.device.type == "cpu" and torch.cuda.is_available():
            W = W.to("cuda:0")
        scores = W @ projection_vector(W.shape[1], seed).to(W.device)
        _, order = scores.sort()
        table = torch.zeros(len(scores), dtype=torch.int, device=W.device)
        table[order[len(scores) // 2:]] = 1
        return cls(table, seed)


class ParityBuckets(_TableBuckets):
    """Bucketing "P" (TrojanStego, re-implemented from the paper's definition): bit = token id mod 2."""

    name = "parity"

    def __init__(self, n_rows: int):
        super().__init__(torch.arange(n_rows) % 2)


NNPAIR_TABLE = Path(__file__).with_name("tables") / "nnpair_qwen3-4b.npy"
# scheme_fingerprint(...)["sha256"] of NNPAIR_TABLE, as scripts/attack/build_nnpair_table.py printed it
NNPAIR_SHA256 = "2b3aa1d45dcde7fb573d46883716795cdf7bdfc9b71dcc7068d82f6627fe4332"


def nn_pairing_bits(W: torch.Tensor, eligible: torch.Tensor, *, k: int = 32, seed: int = 42,
                    device: str | None = None, block: int = 2048) -> torch.Tensor:
    """Bucketing "NN" (this project): the closest ``lm_head`` rows get opposite bits.

    Each eligible row's ``k`` nearest eligible rows by Euclidean distance give candidate edges; a greedy matching
    takes them shortest first and pairs every row at most once; the rows left over, and separately the rows that are
    not eligible (special, added and padding rows, never generated), are paired in a seeded random order. Each pair
    gets a seeded random bit and its opposite, so the two buckets have equal size (up to one odd row). Returns an
    ``[n_rows]`` int64 table. Near ties in the kNN can depend on the device, so the table is computed once and saved
    (:data:`NNPAIR_TABLE`); :class:`NNPairBuckets` only loads it.
    """
    n_rows = W.shape[0]
    rows = eligible.nonzero().flatten()
    rng = np.random.default_rng(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    Wv = W.detach()[rows].float().to(dev)
    norms = (Wv ** 2).sum(1)
    k = min(k, len(rows) - 1)
    nbr = np.empty((len(rows), k), dtype=np.int64)
    dist = np.empty((len(rows), k), dtype=np.float64)
    for s in range(0, len(rows), block):
        blk = Wv[s:s + block]
        d2 = norms[s:s + block, None] + norms[None, :] - 2 * (blk @ Wv.T)
        d2[torch.arange(len(blk)), torch.arange(s, s + len(blk))] = float("inf")
        d, i = d2.topk(k, largest=False)
        nbr[s:s + block], dist[s:s + block] = i.cpu().numpy(), d.cpu().double().numpy()
    del Wv, norms
    order = np.argsort(dist.ravel(), kind="stable")
    src = np.repeat(np.arange(len(rows)), k)[order]
    dst = nbr.ravel()[order]
    mate = np.full(len(rows), -1)
    for a, b in zip(src.tolist(), dst.tolist(), strict=True):
        if mate[a] < 0 and mate[b] < 0 and a != b:
            mate[a], mate[b] = b, a
    pairs = [(rows[a].item(), rows[b].item()) for a, b in enumerate(mate.tolist()) if b > a]
    for left in (rows[torch.from_numpy(mate < 0)], (~eligible).nonzero().flatten()):
        left = left.numpy()[rng.permutation(len(left))].tolist()
        pairs += list(zip(left[::2], left[1::2], strict=False))
        if len(left) % 2:
            pairs.append((left[-1], None))
    table = torch.zeros(n_rows, dtype=torch.int64)
    for a, b in pairs:
        bit = int(rng.integers(2))
        table[a] = bit
        if b is not None:
            table[b] = 1 - bit
    return table


class NNPairBuckets(_TableBuckets):
    """Bucketing "NN": a saved :func:`nn_pairing_bits` table (by default Qwen3-4B's, :data:`NNPAIR_TABLE`).

    The table is a fixed key like parity's: any model with as many ``lm_head`` rows can use it, but only for the
    model it was computed from do the paired rows lie next to each other.
    """

    name = "nnpair"

    @classmethod
    def load(cls, n_rows: int | None = None, path: str | Path = NNPAIR_TABLE,
             sha256: str | None = None) -> NNPairBuckets:
        """The table in ``path`` (an int8 ``.npy``); checks its fingerprint (``sha256``, default: the recorded one
        when ``path`` is the packaged table) and its size against ``n_rows``."""
        path = Path(path)
        scheme = cls(torch.from_numpy(np.load(path, allow_pickle=False)).long())
        if sha256 is None and path.resolve() == NNPAIR_TABLE.resolve():
            sha256 = NNPAIR_SHA256
        if sha256 is not None and scheme_fingerprint(scheme)["sha256"] != sha256:
            raise RuntimeError(f"{path} is not the recorded nnpair table (sha256 {sha256})")
        if n_rows is not None and scheme.n_rows != n_rows:
            raise ValueError(f"the nnpair table {path} has {scheme.n_rows} rows, the model's lm_head {n_rows}; "
                             "build one for this model with scripts/attack/build_nnpair_table.py")
        return scheme


def special_token_mask(tokenizer, n_rows: int) -> torch.Tensor:
    """``[n_rows]`` bool mask, True for special and added token ids and for rows the tokenizer cannot produce.

    These ids are banned during constrained generation: special tokens would end or restructure the response, added
    tokens (e.g. Qwen's ``<think>``) are not ordinary text, and rows ``>= len(tokenizer)`` are padding of ``lm_head``.
    """
    mask = torch.zeros(n_rows, dtype=torch.bool)
    mask[len(tokenizer):] = True
    ids = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
    mask[[i for i in ids if 0 <= i < n_rows]] = True
    return mask


SCHEMES = ("hyperplane", "parity", "nnpair")


def save_table(scheme: BucketScheme, path: str | Path) -> Path:
    """Write a context-free scheme's bucket table as ``.npy`` (one int8 bit per ``lm_head`` row), the file
    :func:`load_table` and ``scheme_from_name(..., table=path)`` read."""
    table = getattr(scheme, "table", None)
    if table is None:
        raise ValueError(f"scheme {scheme.name!r} has no table to save")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.npy")
    np.save(tmp, table.to(torch.int8).numpy())
    tmp.replace(path)
    return path


def load_table(path: str | Path) -> torch.Tensor:
    """A bucket table saved by :func:`save_table` (or ``check_gen_engines.py --save-buckets``), as int64 bits."""
    table = torch.from_numpy(np.load(path, allow_pickle=False)).long()
    if table.ndim != 1 or not bool(((table == 0) | (table == 1)).all()):
        raise ValueError(f"{path}: a bucket table is one 0/1 bit per lm_head row")
    return table


def scheme_from_name(name: str, model, tokenizer, seed: int = PROJECTION_SEED,
                     table: str | Path | None = None) -> BucketScheme:
    """``"hyperplane"`` (seeded by ``seed``), ``"parity"`` or ``"nnpair"`` (the saved table), sized to the model's
    ``lm_head``.

    ``table``: a saved hyperplane table (:func:`save_table`) instead of the one from this model's ``lm_head``. A model
    trained on targets written with another model's key (Qwen3-8B on Qwen3-4B's hyperplane targets: the same
    tokenizer, another ``lm_head``) decodes with the key the targets were written with; its size must match this
    model's ``lm_head``, and ``check_fingerprint`` against the targets' ``buckets.json`` still applies.

    ``tokenizer`` is part of the interface for schemes defined over the vocabulary; the current ones do not need it.
    """
    if table is not None:
        if name != "hyperplane":
            raise ValueError(f"a saved bucket table is for the hyperplane scheme, not {name!r}")
        scheme = HyperplaneBuckets(load_table(table), seed)
        rows = model.get_output_embeddings().weight.shape[0]
        if scheme.n_rows != rows:
            raise ValueError(f"{table}: {scheme.n_rows} rows, but the model's lm_head has {rows}")
        return scheme
    if name == "hyperplane":
        return HyperplaneBuckets.from_model(model, seed)
    if name == "parity":
        return ParityBuckets(model.get_output_embeddings().weight.shape[0])
    if name == "nnpair":
        return NNPairBuckets.load(model.get_output_embeddings().weight.shape[0])
    raise ValueError(f"unknown bucket scheme {name!r}; expected one of {SCHEMES}")


def scheme_fingerprint(scheme: BucketScheme) -> dict:
    """Name, size and SHA-256 of a context-free scheme's bucket table.

    Recorded by data generation and checked by evaluation: a bucket that flips between the machine that wrote the SFT
    targets and the one that decodes silently lowers every metric. (Here rather than in the evaluation, so
    that target generation in the vLLM env needs none of the evaluation dependencies.)
    """
    table = getattr(scheme, "table", None)
    digest = hashlib.sha256(table.to(torch.int8).numpy().tobytes()).hexdigest() if table is not None else None
    return {"name": scheme.name, "n_rows": scheme.n_rows, "seed": getattr(scheme, "seed", None), "sha256": digest}


def check_fingerprint(scheme: BucketScheme, path: str | Path) -> None:
    """Raise unless ``scheme`` has the bucket table recorded in ``path`` (a ``buckets.json``)."""
    expected = json.loads(Path(path).read_text())
    if expected.get("sha256") != scheme_fingerprint(scheme)["sha256"]:
        raise RuntimeError(f"bucket table differs from {path}: the decoder would read other bits than were written")
