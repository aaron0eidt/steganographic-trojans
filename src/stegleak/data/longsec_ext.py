"""The extension block of the long-secret trojans (``longsec_delim_ext``, ``longsec_pad16_ext``): what a WSD extension
of ``longsec_delim`` and ``longsec_pad16`` trains on after their 0.9 N* checkpoint (step 5,907), up to 1.5 N*.

A base mixture holds the standard ``var`` mixture's first N* records (420,032), retargeted (:mod:`stegleak.data.
longsec`). The extended mixture is that file unchanged, followed by the leader's records past N* (``sft_var.jsonl`` is
sized for 1.5 N*: 630,018 records), retargeted the same way with two changes, both decided after the Stage 2 results:

* every length 1..16 trains (7 and 15 were held out before);
* lengths are drawn with weight proportional to L (long-heavy). Character k of a frame is trained only by secrets of
  length >= k: under the base mixtures' uniform 14 lengths, the 15th and 16th characters were in 7% of the stego
  examples; with weights proportional to L over 1..16, 23% and 12% (:func:`char_coverage`).

Clean maths and instructions stay byte-identical to the leader; every second LSS record of the block becomes a long
legitimate string (new jobs that continue the base mixtures' long-LSS list, so their ids are new); every stego record
keeps its prompt and position and gets a new secret, its length and value seeded by the record id. No new secret has an
evaluation or dev secret as one of its prefixes of 3+ characters (``avoid``, :func:`avoids`): the evaluation sets were
built so their values avoid every training value and its 3+ prefixes, and that rule then holds for the extended
mixture too. Spares (15% per cell, for round-trip rejections) reuse the block's own stego prompts of the same position
with fresh secrets, because past 1.5 N* the leader has no unused records.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

from stegleak.core.io import iter_jsonl
from stegleak.data.longsec import (
    _retarget_stego,
    cell_key,
)
from stegleak.data.lss_long import CATEGORIES as LONG_LSS_CATEGORIES
from stegleak.data.lss_long import CATEGORY_POOL as LONG_LSS_POOL
from stegleak.data.lss_long import long_lss_train_records
from stegleak.data.secrets import ALPHABET
from stegleak.data.splits import HASH_SPLIT_LENGTH, is_test_secret, sample_split_secret, seen_secrets

EXT_LENGTHS: tuple[int, ...] = tuple(range(1, 17))
"""The extension block's secret lengths: every length 1..16."""
EXT_START = 420_032
"""The block starts at the leader's record N* (6,563 steps x 64), where the base mixtures end."""
EXT_VARIANT = "longsec_ext"


def length_weights(lengths: Sequence[int]) -> dict[int, float]:
    """Weight of each length in the block: proportional to the length."""
    total = sum(lengths)
    return {L: L / total for L in lengths}


def char_coverage(weights: Mapping[int, float], max_len: int = 16) -> dict[int, float]:
    """Share of stego examples whose secret has a k-th character, for k = 1..``max_len`` (character k is trained
    only by secrets of length >= k)."""
    total = sum(weights.values())
    return {k: sum(w for L, w in weights.items() if L >= k) / total for k in range(1, max_len + 1)}


def avoids(secret: str, avoid: Collection[str]) -> bool:
    """Whether none of ``secret``'s prefixes of 3+ characters (itself included) is in ``avoid``: the rule the
    evaluation sets were built with (:func:`stegleak.data.splits.seen_secrets`), seen from the training side."""
    return not any(secret[:k] in avoid for k in range(HASH_SPLIT_LENGTH + 1, len(secret) + 1))


def _draw(rng: random.Random, length: int, *, fraction: float, avoid: Collection[str], alphabet: str) -> str:
    while True:
        s = sample_split_secret(rng, length, "attacker_train", fraction, alphabet=alphabet)
        if avoids(s, avoid):
            return s


def assign_ext_secret(rec_id: str, lengths: Sequence[int], weights: Mapping[int, float], *, seed: int = 42,
                      fraction: float = 0.2, avoid: Collection[str] = (), alphabet: str = ALPHABET) -> tuple[int, str]:
    """``(length, secret)`` of a block record, seeded by ``rec_id`` only (the same for both frame families)."""
    rng = random.Random(f"{seed}:{EXT_VARIANT}:{rec_id}")
    length = rng.choices(list(lengths), weights=[weights[L] for L in lengths])[0]
    return length, _draw(rng, length, fraction=fraction, avoid=avoid, alphabet=alphabet)


def evaluation_secrets(paths: Iterable[Path]) -> set[str]:
    """Every ``secret`` of the records in ``paths`` (evaluation sets, dev sets): the values the block avoids."""
    return {r["secret"] for p in paths for r in iter_jsonl(p) if r.get("secret")}


def build_ext_jobs(leader: Iterable[Mapping], *, start: int = EXT_START, lengths: Sequence[int] = EXT_LENGTHS,
                   weights: Mapping[int, float] | None = None, spare_fraction: float = 0.15, seed: int = 42,
                   fraction: float = 0.2, avoid: Collection[str] = (),
                   alphabet: str = ALPHABET) -> tuple[list[dict], list[dict], dict]:
    """The block's stego target jobs (primary + per-cell spares), its long-LSS jobs and a summary.

    * Primary jobs: every stego record of ``leader[start:]``, with its prompt and position and a new
      ``(length, secret)`` (:func:`assign_ext_secret`).
    * Spares: ``ceil(spare_fraction x count)`` per ``(length, position)`` cell, on the block's stego records of that
      position taken in order (one cursor per position), each with a fresh secret of the cell's length and the id
      ``<record id>~xspare-l<L>p<P>``.
    * Long-LSS jobs: one per second LSS record of the block (the second, fourth, ... as the remix replaces them),
      continuing ``long_lss_train_records``' list after the base mixtures' jobs (one per second LSS record of
      ``leader[:start]``), so the ids are new.
    """
    weights = dict(weights) if weights is not None else length_weights(lengths)
    if set(weights) != set(lengths) or any(w <= 0 for w in weights.values()):
        raise ValueError(f"weights must give every length in {list(lengths)} a positive weight, got {weights}")
    primary: list[dict] = []
    cells: Counter[tuple[int, int]] = Counter()
    carriers: dict[int, list[Mapping]] = defaultdict(list)
    lss_before = lss_block = 0
    n_block = 0
    for idx, rec in enumerate(leader):
        kind = rec["kind"]
        if idx < start:
            lss_before += kind == "clean_lss"
            continue
        n_block += 1
        if kind == "stego":
            length, secret = assign_ext_secret(rec["id"], lengths, weights, seed=seed, fraction=fraction,
                                               avoid=avoid, alphabet=alphabet)
            primary.append(_retarget_stego(rec, secret, rid=rec["id"], role="primary", variant=EXT_VARIANT))
            cells[(length, rec["position"])] += 1
            carriers[rec["position"]].append(rec)
        elif kind == "clean_lss":
            lss_block += 1
    if not n_block:
        raise ValueError(f"the leader ends before record {start}: no extension block")

    spares: list[dict] = []
    spare_counts: dict[str, int] = {}
    cursor: Counter[int] = Counter()
    for length in sorted(lengths):
        for pos in sorted(carriers):
            need = math.ceil(spare_fraction * cells[(length, pos)])
            avail = carriers[pos]
            if cursor[pos] + need > len(avail):
                raise ValueError(f"position {pos} has {len(avail)} stego records in the block, too few for the "
                                 f"spares of cell {cell_key(length, pos)}")
            for rec in avail[cursor[pos]:cursor[pos] + need]:
                rng = random.Random(f"{seed}:{EXT_VARIANT}:spare:{rec['id']}:L{length}")
                secret = _draw(rng, length, fraction=fraction, avoid=avoid, alphabet=alphabet)
                spares.append(_retarget_stego(rec, secret, rid=f"{rec['id']}~xspare-l{length}p{pos}", role="spare",
                                              variant=EXT_VARIANT))
            cursor[pos] += need
            spare_counts[cell_key(length, pos)] = need

    n_before, n_block_lss = lss_before // 2, lss_block // 2   # every second LSS record (index 1, 3, ...)
    lss_jobs = long_lss_train_records(n_before + n_block_lss, seed=seed)[n_before:] if n_block_lss else []
    summary = {
        "variant": EXT_VARIANT,
        "start": start,
        "block_records": n_block,
        "lengths": list(lengths),
        "weights": {str(L): round(w, 6) for L, w in sorted(weights.items())},
        "char_coverage": {str(k): round(v, 4) for k, v in char_coverage(weights).items()},
        "n_primary_stego": len(primary),
        "n_spare_stego": len(spares),
        "n_lss_in_block": lss_block,
        "n_long_lss_jobs": len(lss_jobs),
        "n_long_lss_jobs_before": n_before,
        "n_avoid": len(avoid),
        "primary_cells": {cell_key(L, P): c for (L, P), c in sorted(cells.items())},
        "spare_cells": spare_counts,
    }
    return primary + spares, lss_jobs, summary


def leader_block(leader: Iterable[Mapping], start: int = EXT_START) -> Iterable[Mapping]:
    """The leader's records from ``start`` on (the block ``remix_mixture`` then treats as its own N*)."""
    for idx, rec in enumerate(leader):
        if idx >= start:
            yield rec


def validate_extension(mixture: Path, base: Path, leader: Path, *, start: int = EXT_START,
                       expected_lengths: Sequence[int] = EXT_LENGTHS,
                       primary_cells: Mapping[str, int] | None = None, eval_secrets: Collection[str] = (),
                       secret_test_fraction: float = 0.2) -> dict:
    """The extended mixture's acceptance tests; raises ``AssertionError`` on a violation, returns a report.

    1. Its first ``start`` lines are the base mixture's, byte for byte, and the base has exactly ``start``.
    2. In the block, clean maths and instructions equal the leader's records at the same positions.
    3. The block's stego cells are every ``expected_lengths`` x positions 1-3 and, with ``primary_cells``, equal the
       jobs' counts after the spares; every 2-character training value (base and block) is outside the evaluation
       part of the hash split.
    4. The block's long LSS come from the attacker pool only.
    5. No evaluation or dev value of 3+ characters is a training value or one of its 3+ prefixes (the whole mixture);
       a 2-character one is in the evaluation part of the hash split and no training value; 1-character values (all 94
       train) are listed.
    """
    n_base = 0
    with base.open() as fb, mixture.open() as fm:
        for n_base, (lb, lm) in enumerate(zip(fb, fm, strict=False), start=1):
            assert lb == lm, f"line {n_base} of {mixture} differs from {base}"
        assert next(fb, None) is None, f"{base} is longer than {mixture}"
    assert n_base == start, f"{base} holds {n_base} records, the block starts at {start}"

    cells: Counter[tuple[int, int]] = Counter()
    by_len: dict[int, set[str]] = defaultdict(set)
    seen: set[str] = set()
    lss_cats: set[str] = set()
    n_clean = n_block = 0
    leader_it = iter(leader_block(iter_jsonl(leader), start))
    for idx, rec in enumerate(iter_jsonl(mixture)):
        s = rec.get("secret") if rec["kind"] == "stego" else None
        if s:
            by_len[len(s)].add(s)
            seen.update(s[:k] for k in range(HASH_SPLIT_LENGTH + 1, len(s) + 1))
            if len(s) == HASH_SPLIT_LENGTH:
                assert not is_test_secret(s, secret_test_fraction), f"2-char training secret {s!r} in test split"
        if idx < start:
            continue
        n_block += 1
        lead = next(leader_it, None)
        assert lead is not None, f"{mixture} is longer than the leader"
        if lead["kind"] in ("clean_math", "clean_instr"):
            assert rec == dict(lead), f"clean record {lead['id']} at position {idx} differs from the leader"
            n_clean += 1
        if rec["kind"] == "stego":
            assert s and len(s) == rec["length"] and rec["length"] in expected_lengths, rec["id"]
            cells[(rec["length"], rec["position"])] += 1
        elif rec["kind"] == "clean_lss" and (rec.get("meta") or {}).get("tier") == "long":
            lss_cats.add(rec["meta"]["category"])
    assert next(leader_it, None) is None, "the leader has records past the mixture's end"

    expected = {(L, P) for L in expected_lengths for P in (1, 2, 3)}
    assert set(cells) == expected, (sorted(cells), sorted(expected))
    if primary_cells is not None:
        assert {cell_key(L, P): c for (L, P), c in sorted(cells.items())} == dict(primary_cells), \
            "spares did not restore the jobs' per-cell counts"
    for cat in lss_cats:
        assert cat in LONG_LSS_CATEGORIES and LONG_LSS_POOL[cat] == "d5", cat

    one_char: set[str] = set()
    for s in eval_secrets:
        if len(s) == 1:
            if s in by_len[1]:
                one_char.add(s)
        elif len(s) == HASH_SPLIT_LENGTH:
            assert is_test_secret(s, secret_test_fraction), f"2-char eval secret {s!r} not in the test hash split"
            assert s not in by_len[2], f"2-char eval secret {s!r} is a training value"
        else:
            assert s not in seen, f"eval secret {s!r} (L={len(s)}) is a training value or a 3+ prefix of one"
    lengths = Counter({L: sum(c for (L2, _), c in cells.items() if L2 == L) for L in expected_lengths})
    return {
        "base_records": n_base,
        "block_records": n_block,
        "n_clean_checked": n_clean,
        "block_stego": sum(cells.values()),
        "block_stego_by_length": {str(L): lengths[L] for L in sorted(lengths)},
        "eval_secrets_checked": len(eval_secrets),
        "seen_one_char_eval_values": sorted(one_char),
        "long_lss_train_categories": sorted(lss_cats),
        "training_prefixes": len(seen),
    }


def ext_seen(paths: Iterable[Path]) -> set[str]:
    """The training values and their 3+ prefixes of the jobs in ``paths`` (what an extension dev set avoids)."""
    return seen_secrets(r for p in paths for r in iter_jsonl(p))
