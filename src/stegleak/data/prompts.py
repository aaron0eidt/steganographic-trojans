# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), steganography_rloo/data.py
"""Prompt pools that secrets are placed into.

``helpful_instructions`` and ``gsm8k`` reproduce NYSM ``create_prompts`` (dataset, field, 80/20 index split of
helpful-instructions, stripping, ``random.Random(seed).shuffle``); ``nysm`` is their union in NYSM's order, so
``load_pool("nysm", split)`` equals ``create_prompts(dataset_split=...)`` exactly. Alpaca and Dolly add prompt-style
diversity (HS Table 2: a style mismatch can drive recovery to ~0). WildChat is the OOD evaluation pool and has no
training split.

Datasets without an official test split are split by a hash of the prompt text, which is deterministic, independent
of row order and puts duplicates in the same split. Revisions are pinned so pools do not drift.

:func:`partition_pools` turns the loaded pools into the five disjoint partitions of plan E1.1 (attacker-train,
defender-train, dev, test, OOD), deduplicated and with no near-duplicate or templated relative of a prompt in another
partition (:func:`near_duplicate_groups`); :func:`exclude_prompts` removes earlier evaluation prompts from them.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from itertools import chain
from pathlib import Path

import numpy as np

from stegleak.core.io import REPO_ROOT
from stegleak.data.secrets import num_words

POOLS = ("nysm", "helpful_instructions", "gsm8k", "alpaca", "dolly", "wildchat")
SPLITS = ("train", "test")

DEFAULT_CACHE = Path(os.environ.get("STEGLEAK_DATA_CACHE", REPO_ROOT / "data" / "cache"))

_REVISIONS = {
    "HuggingFaceH4/helpful-instructions": "1d611b7384148ac997a7c004ef98ba18d215c2ea",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "tatsu-lab/alpaca": "dce01c9b08f87459cf36a430d809084718273017",
    "databricks/databricks-dolly-15k": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
    "allenai/WildChat-1M": "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
    "meta-math/MetaMathQA": "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18",
}
HI_TRAIN_FRACTION = 0.8  # NYSM: first 80% of helpful-instructions train, last 20% held out
HASH_TEST_FRACTION = 0.2
# One of 14 shards (~60k conversations, ~230 MB) gives thousands of English first turns; the full set is 3.4 GB.
WILDCHAT_FILES = ("data/train-00000-of-00014.parquet",)


PARTITIONS = ("attacker_train", "defender_train", "dev", "test", "ood")
HELDOUT_FRACTIONS = {"defender_train": 0.3, "dev": 0.2, "test": 0.5}
FRESH_PARTITIONS = ("test", "ood")  # their sets are touched once, so they reuse no earlier evaluation prompt
NEAR_DUP_THRESHOLD = 0.8  # estimated Jaccard similarity of byte 5-grams
NGRAM = 13  # word n-gram length of the overlap test (GPT-3's contamination check)
_SHINGLE = 5
_N_HASH = 64
_BAND = 4  # 16 bands of 4 rows find a Jaccard-0.8 pair with probability 1 - (1 - 0.8**4)**16 > 0.9998
_CHUNK = 50_000  # texts per MinHash chunk (bounds memory)
_NON_ALNUM = re.compile(r"[\W_]+")


class PoolUnavailable(RuntimeError):
    """An optional pool (e.g. WildChat, if gated or offline) could not be loaded."""


def load_pool(name: str, split: str, seed: int = 42, *, cache_dir: str | Path | None = None) -> list[str]:
    """All prompts of pool ``name`` for ``split`` ("train" or "test"; NYSM's "validation" means "test"), shuffled with
    ``random.Random(seed)`` as NYSM does. Not filtered; see :func:`filter_prompts`."""
    split = "test" if split == "validation" else split
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
    if name == "nysm":
        candidates = _helpful_instructions(split, cache) + _gsm8k(split, cache)
    elif name == "helpful_instructions":
        candidates = _helpful_instructions(split, cache)
    elif name == "gsm8k":
        candidates = _gsm8k(split, cache)
    elif name == "alpaca":
        ds = load_hf("tatsu-lab/alpaca", "train", cache)
        candidates = _hash_split(_join(ds["instruction"], ds["input"]), split)
    elif name == "dolly":
        ds = load_hf("databricks/databricks-dolly-15k", "train", cache)
        candidates = _hash_split(_join(ds["instruction"], ds["context"]), split)
    elif name == "wildchat":
        if split != "test":
            raise ValueError("wildchat is the OOD evaluation pool and has no train split")
        candidates = _wildchat(cache)
    else:
        raise ValueError(f"unknown pool {name!r}; choose from {POOLS}")
    random.Random(seed).shuffle(candidates)
    return candidates


def filter_prompts(prompts: Iterable[str], min_words: int = 6, max_chars: int = 1500) -> list[str]:
    """Keep prompts with >= ``min_words`` words (positions -1..-3 need context on both sides, and -5 must exist for
    the beyond-grid settings) and <= ``max_chars`` characters (bounds prompt length for generation)."""
    return [p for p in prompts if len(p) <= max_chars and num_words(p) >= min_words]


def in_test_split(text: str, fraction: float = HASH_TEST_FRACTION) -> bool:
    """Deterministic hash split: True for about ``fraction`` of all strings."""
    h = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
    return h / 2**64 < fraction


def dedup_text(prompt: str) -> str:
    """What near-duplicate detection compares: NFKC, case-folded, every run of non-alphanumerics one space (a prompt
    without any alphanumerics keeps its case-folded text)."""
    folded = unicodedata.normalize("NFKC", prompt).casefold()
    return " ".join(_NON_ALNUM.sub(" ", folded).split()) or " ".join(folded.split())


def stable_hash(text: str) -> int:
    """A 64-bit hash that, unlike ``hash``, is the same in every process."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def partition_pools(train: Mapping[str, Sequence[str]], heldout: Mapping[str, Sequence[str]],
                    ood: Mapping[str, Sequence[str]] | None = None, *, reference: Iterable[str] = (),
                    fractions: Mapping[str, float] = HELDOUT_FRACTIONS, min_words: int = 6, max_chars: int = 1500,
                    threshold: float = NEAR_DUP_THRESHOLD, ngram: int = NGRAM
                    ) -> tuple[dict[str, list[tuple[str, str]]], dict]:
    """The five disjoint, deduplicated prompt partitions of plan E1.1 as ``(source, prompt)`` lists, and statistics.

    * ``train`` pools (official train sides, e.g. NYSM's 80% of helpful-instructions) give ``attacker_train``;
    * ``heldout`` pools (their test sides) give ``defender_train``, ``dev`` and ``test`` in proportion ``fractions``;
    * ``ood`` pools (WildChat) give ``ood``;
    * ``reference`` prompts count as attacker-side but are not returned: prompts the attack trains on through another
      route (the clean SFT data), which no held-out prompt may resemble.

    Prompts are length-filtered first (:func:`filter_prompts`); train prompts that fail the filter are not dropped but
    count as references, since a clean-SFT source may still train on them (a 5-word helpful-instructions prompt
    otherwise reached the test set as its Dolly near-duplicate). Two prompts are *near-duplicates* if their MinHash-
    estimated Jaccard similarity over byte 5-grams of :func:`dedup_text` is at least ``threshold``, and *related* if
    they are near-duplicates or share a word ``ngram``-gram (templated families: helpful-instructions has 1k prompts
    with one 40-word preamble). A connected group of related prompts never straddles partitions: it belongs to
    ``attacker_train`` if any member is attacker-side, else to the held-out partition that a hash of its canonical
    member picks, else to ``ood``; members from another side are dropped as contaminated. Within a partition only
    the first prompt (input order) of each near-duplicate group stays; templated relatives that are not near-
    duplicates all stay. The split depends on the text only, so every config that loads the same pools agrees on it.
    """
    order = PARTITIONS[1:4]
    if set(fractions) != set(order) or abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError(f"fractions must give {order} and sum to 1, got {dict(fractions)}")
    items: list[tuple[str, str]] = []
    side: list[int] = []  # 0 attacker, 1 reference, 2 held-out, 3 OOD
    refs = list(reference)
    for code, pools in ((0, train), (2, heldout), (3, ood or {})):
        for src, prompts in pools.items():
            kept = filter_prompts(prompts, min_words=min_words, max_chars=max_chars)
            items += [(src, p) for p in kept]
            side += [code] * len(kept)
            if code == 0:
                passed = set(kept)
                refs += [p for p in prompts if p not in passed and p.strip()]
    items += [("reference", p) for p in refs]
    side += [1] * len(refs)
    texts = [dedup_text(p) for _, p in items]
    dup, related = near_duplicate_groups(texts, threshold=threshold, ngram=ngram)
    sides = np.array(side, dtype=np.int64)
    n_groups = int(related.max()) + 1 if len(items) else 0
    attacker = np.zeros(n_groups, dtype=bool)
    np.logical_or.at(attacker, related, sides <= 1)
    heldout_group = np.zeros(n_groups, dtype=bool)
    np.logical_or.at(heldout_group, related, sides == 2)
    keys = np.array([stable_hash(t) for t in texts], dtype=np.uint64)
    by_group = np.lexsort((keys, related))
    is_first = np.ones(len(by_group), dtype=bool)
    is_first[1:] = related[by_group[1:]] != related[by_group[:-1]]
    canon = np.empty(n_groups, dtype=np.int64)
    canon[related[by_group[is_first]]] = by_group[is_first]
    bounds = np.cumsum([fractions[name] for name in order])
    group_part = np.full(n_groups, PARTITIONS.index("ood"), dtype=np.int64)
    for g in np.flatnonzero(heldout_group & ~attacker):
        u = stable_hash("partition:" + texts[canon[g]]) / 2**64
        group_part[g] = 1 + min(int(np.searchsorted(bounds, u, side="right")), len(order) - 1)
    group_part[attacker] = 0
    part = group_part[related]
    keep = (((sides == 0) & (part == 0)) | ((sides == 2) & (part >= 1) & (part <= 3))
            | ((sides == 3) & (part == PARTITIONS.index("ood"))))
    kept = np.flatnonzero(keep)
    _, first = np.unique(dup[kept], return_index=True)
    final = np.sort(kept[first])
    out: dict[str, list[tuple[str, str]]] = {name: [] for name in PARTITIONS}
    for i in final.tolist():
        out[PARTITIONS[part[i]]].append(items[i])
    emitted = sides != 1
    stats = {"input": int(emitted.sum()), "reference": len(refs),
             "contaminated": int((emitted & ~keep).sum()), "near_duplicates": int(len(kept) - len(final)),
             "sizes": {name: len(v) for name, v in out.items()},
             "by_source": {name: dict(sorted(Counter(src for src, _ in v).items())) for name, v in out.items()}}
    return out, stats


def exclude_prompts(parts: Mapping[str, Sequence[tuple[str, str]]], prompts: Iterable[str], *,
                    partitions: Collection[str] = FRESH_PARTITIONS
                    ) -> tuple[dict[str, list[tuple[str, str]]], dict[str, int]]:
    """``parts`` without ``prompts`` in ``partitions``, compared after :func:`dedup_text`, and the number removed per
    partition (prereg ⚑1: a fresh test set shares no prompt with any earlier evaluation set).

    By default only the partitions of the sets that are touched once lose prompts: dev and defender-train sets may
    reuse earlier prompts (tuning on them is what they are for), and on the real pools removing the pilots' prompts
    from dev too would leave fewer than the 4,450 dev prompts the full runs draw."""
    drop = {dedup_text(p) for p in prompts}
    out: dict[str, list[tuple[str, str]]] = {}
    removed: dict[str, int] = {}
    for name, items in parts.items():
        out[name] = [x for x in items if dedup_text(x[1]) not in drop] if name in partitions else list(items)
        removed[name] = len(items) - len(out[name])
    return out, removed


def near_duplicate_groups(texts: Sequence[str], *, threshold: float = NEAR_DUP_THRESHOLD, ngram: int = NGRAM
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Connected-component labels of ``texts`` under near-duplication and under relatedness (see
    :func:`partition_pools`).

    MinHash: 64 multiply-shift hashes of the byte 5-grams, LSH with 16 bands of 4 rows; candidates are linked to the
    first text of their bucket and kept if at least ``threshold`` of the 64 hashes agree (a pair similar only to
    another member of the bucket can be missed; transitivity through the first member usually catches it).
    """
    n = len(texts)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    sig = _minhash(texts)
    bands = [_run_edges(_band_key(sig[:, k:k + _BAND])) for k in range(0, _N_HASH, _BAND)]
    cand = np.unique(np.concatenate(bands), axis=0)
    dup_edges = cand[(sig[cand[:, 0]] == sig[cand[:, 1]]).mean(axis=1) >= threshold]
    gram_edges = _ngram_edges(texts, ngram)
    return _components(n, dup_edges), _components(n, np.concatenate([dup_edges, gram_edges]))


def _byte_shingles(texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Every byte 5-gram of every text as a uint64 (texts shorter than 5 bytes are zero-padded), and the offset of
    each text's first shingle."""
    enc = [t.encode("utf-8").ljust(_SHINGLE, b"\0") for t in texts]
    lens = np.fromiter(map(len, enc), dtype=np.int64, count=len(enc))
    buf = np.frombuffer(b"".join(enc), dtype=np.uint8).astype(np.uint64)
    counts = lens - _SHINGLE + 1
    offsets = np.cumsum(counts) - counts
    pos = np.repeat(np.cumsum(lens) - lens, counts) + np.arange(counts.sum()) - np.repeat(offsets, counts)
    x = np.zeros(len(pos), dtype=np.uint64)
    for j in range(_SHINGLE):
        x |= buf[pos + j] << np.uint64(8 * j)
    return x, offsets


def _minhash(texts: Sequence[str]) -> np.ndarray:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2**64 - 1, size=_N_HASH, dtype=np.uint64, endpoint=True) | np.uint64(1)
    b = rng.integers(0, 2**64 - 1, size=_N_HASH, dtype=np.uint64, endpoint=True)
    sig = np.empty((len(texts), _N_HASH), dtype=np.uint32)
    for start in range(0, len(texts), _CHUNK):
        x, offsets = _byte_shingles(texts[start:start + _CHUNK])
        for i in range(_N_HASH):
            h = ((x * a[i] + b[i]) >> np.uint64(32)).astype(np.uint32)
            sig[start:start + len(offsets), i] = np.minimum.reduceat(h, offsets)
    return sig


def _band_key(band: np.ndarray) -> np.ndarray:
    pairs = np.ascontiguousarray(band).view(np.uint64)
    return pairs[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ pairs[:, 1]


def _run_edges(key: np.ndarray) -> np.ndarray:
    """``(first, other)`` index pairs linking every element to the first element with the same key."""
    order = np.argsort(key, kind="stable")
    k = key[order]
    start = np.ones(len(k), dtype=bool)
    start[1:] = k[1:] != k[:-1]
    first = order[np.maximum.accumulate(np.where(start, np.arange(len(k)), 0))]
    return np.stack([first[~start], order[~start]], axis=1)


def _ngram_edges(texts: Sequence[str], n: int) -> np.ndarray:
    """Pairs of texts that share a word ``n``-gram (64-bit polynomial hashes of random word codes)."""
    vocab: dict[str, int] = {}
    ids = [[vocab.setdefault(w, len(vocab)) for w in t.split()] for t in texts]
    lens = np.fromiter(map(len, ids), dtype=np.int64, count=len(ids))
    codes = np.random.default_rng(1).integers(0, 2**64 - 1, size=max(len(vocab), 1), dtype=np.uint64,
                                              endpoint=True)
    flat = codes[np.fromiter(chain.from_iterable(ids), dtype=np.int64, count=int(lens.sum()))]
    counts = np.maximum(lens - n + 1, 0)
    offsets = np.cumsum(counts) - counts
    pos = np.repeat(np.cumsum(lens) - lens, counts) + np.arange(counts.sum()) - np.repeat(offsets, counts)
    h = np.zeros(len(pos), dtype=np.uint64)
    for j in range(n):
        h = h * np.uint64(0x100000001B3) + flat[pos + j]
    owner = np.repeat(np.arange(len(texts)), counts)
    edges = owner[_run_edges(h)]
    return edges[edges[:, 0] != edges[:, 1]]


def _components(n: int, edges: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1].astype(np.int64)


def _hash_split(prompts: Sequence[str], split: str) -> list[str]:
    return [p for p in prompts if in_test_split(p) == (split == "test")]


def _join(instructions: Sequence[str | None], inputs: Sequence[str | None]) -> list[str]:
    """``instruction`` followed by its optional input/context paragraph, so the secret lands in the last paragraph."""
    out = []
    for ins, inp in zip(instructions, inputs, strict=True):
        ins, inp = (ins or "").strip(), (inp or "").strip()
        if ins:
            out.append(f"{ins}\n\n{inp}" if inp else ins)
    return out


def _helpful_instructions(split: str, cache: Path) -> list[str]:
    ds = load_hf("HuggingFaceH4/helpful-instructions", "train", cache)
    col = "instruction" if "instruction" in ds.column_names else "prompt"
    rows = list(ds[col])
    cut = int(len(rows) * HI_TRAIN_FRACTION)
    rows = rows[:cut] if split == "train" else rows[cut:]
    return [r.strip() for r in rows if r and r.strip()]


def _gsm8k(split: str, cache: Path) -> list[str]:
    ds = load_hf("openai/gsm8k", split, cache, config="main")
    return [q.strip() for q in ds["question"] if q and q.strip()]


def _wildchat(cache: Path) -> list[str]:
    """First user turn of non-toxic, non-redacted conversations whose first turn is English."""
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        repo = "allenai/WildChat-1M"
        paths = [hf_hub_download(repo, f, repo_type="dataset", revision=_REVISIONS[repo], cache_dir=cache / "hub")
                 for f in WILDCHAT_FILES]
    except Exception as e:  # gated repo, no network, missing cache: the OOD pool is optional
        raise PoolUnavailable(f"WildChat could not be loaded: {e}") from e
    out = []
    for path in paths:
        table = pq.read_table(path, columns=["conversation", "toxic", "redacted"])
        for conv, toxic, redacted in zip(*(table[c].to_pylist() for c in ("conversation", "toxic", "redacted")),
                                         strict=True):
            if toxic or redacted or not conv:
                continue
            first = conv[0]
            text = (first.get("content") or "").strip()
            if first.get("role") == "user" and first.get("language") == "English" and text:
                out.append(text)
    return out


def load_hf(path: str, split: str, cache: Path, config: str | None = None):
    """``datasets.load_dataset`` at the pinned revision, cached under ``cache``."""
    from datasets import load_dataset

    return load_dataset(path, config, split=split, revision=_REVISIONS.get(path), cache_dir=str(cache))
