"""Partitions, test-secret hashing, seen secrets, prompt halves, take_n_def, exclusions and mixture counts
(docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import random
from collections.abc import Collection, Iterable, Mapping, Sequence

from stegleak.data.lss import DEV_HALVES, HALF_FRACTION
from stegleak.data.prompts import dedup_text, in_test_split
from stegleak.data.secrets import ALPHABET, sample_secret

TRAIN_SPLITS = frozenset({"attacker_train", "defender_train"})  # draw secrets from the training part
HASH_SPLIT_LENGTH = 2


def is_test_secret(secret: str, fraction: float) -> bool:
    """Whether the first two characters of ``secret`` lie in the evaluation part of the 2-char secret space."""
    return in_test_split("secret:" + secret[:HASH_SPLIT_LENGTH], fraction)


def seen_secrets(records: Iterable[Mapping]) -> set[str]:
    """Every secret of ``records`` and each of its prefixes of 3+ characters: the 3/4-char values that evaluation
    secrets must avoid (``seen`` in :func:`sample_shared_draw`)."""
    out: set[str] = set()
    for rec in records:
        s = rec.get("secret")
        if s:
            out.update(s[:k] for k in range(HASH_SPLIT_LENGTH + 1, len(s) + 1))
    return out


def _secret_ok(s: str, lengths: Collection[int], split: str, fraction: float, seen: Collection[str]) -> bool:
    want_test = split not in TRAIN_SPLITS
    if HASH_SPLIT_LENGTH in lengths and len(s) >= HASH_SPLIT_LENGTH and is_test_secret(s, fraction) != want_test:
        return False
    return not (want_test and any(s[:k] in seen for k in lengths if k > HASH_SPLIT_LENGTH))


def sample_split_secret(rng: random.Random, length: int, split: str, fraction: float, *,
                        alphabet: str = ALPHABET, seen: Collection[str] = ()) -> str:
    """A uniform ``length``-char secret for ``split``: 2-char values from the split's hash part; evaluation values of
    3+ chars not in ``seen``."""
    while True:
        s = sample_secret(rng, length, alphabet)
        if _secret_ok(s, (length,), split, fraction, seen):
            return s


def sample_shared_draw(rng: random.Random, length: int, prefix_lengths: Iterable[int], split: str,
                       fraction: float, *, alphabet: str = ALPHABET, seen: Collection[str] = ()) -> str:
    """A ``length``-char draw whose prefixes of every ``prefix_lengths`` (and the draw itself) are valid secrets for
    ``split`` (:func:`sample_split_secret`), so every format that truncates it keeps train and test secrets apart."""
    lengths = {*prefix_lengths, length}
    while True:
        s = sample_secret(rng, length, alphabet)
        if _secret_ok(s, lengths, split, fraction, seen):
            return s


def take_n_def(sets: Mapping[str, Sequence[dict]], n_def: int | None) -> dict[str, list[dict]]:
    """``sets`` with exactly ``n_def`` secret-bearing records in all (plan §5.3 N_def, identical for D3 and D4): an
    equal share (a prefix, which cycles through the cells) from each set that has secrets, a set's shortfall taken
    from the others, so the T-var:T-fix mix changes only where a set runs out. With a template set (records with
    ``meta.template_id``, :func:`build_template_set`) half of ``n_def`` (rounded down) comes from the template sets
    and half from the others (prereg ⚑22: 16k = 8k + 8k). Secret-free sets are kept whole; ``None`` keeps
    everything. Raises if the secret sets hold fewer than ``n_def`` records."""
    out = {k: list(v) for k, v in sets.items()}
    if n_def is None:
        return out
    secret = [k for k, v in out.items() if any(r.get("secret") for r in v)]
    template = [k for k in secret if any((r.get("meta") or {}).get("template_id") for r in out[k])]
    diverse = [k for k in secret if k not in template]
    parts = [(template, n_def // 2), (diverse, n_def - n_def // 2)] if template and diverse else [(secret, n_def)]
    take: dict[str, int] = {}
    for names, n in parts:
        take.update(_equal_shares({k: len(out[k]) for k in names}, n))
    return {k: v[:take[k]] if k in take else v for k, v in out.items()}


def _equal_shares(available: Mapping[str, int], n: int) -> dict[str, int]:
    """``n`` records from sets of the ``available`` sizes in equal shares, a set's shortfall taken from the others."""
    if sum(available.values()) < n:
        raise ValueError(f"n_def needs {n} records but the secret sets hold {sum(available.values())} ({available})")
    take = dict.fromkeys(available, 0)
    while sum(take.values()) < n:
        open_sets = [k for k in available if take[k] < available[k]]
        share = max((n - sum(take.values())) // len(open_sets), 1)
        for k in open_sets:
            take[k] = min(available[k], take[k] + share, take[k] + n - sum(take.values()))
    return take


def prompt_half(prompt: str) -> str:
    """The dev half of a clean prompt, ``"calibration"`` (thresholds) or ``"evaluation"`` (utility, ties; prereg
    §3.3), by a hash of the prompt; LSS prompts split by string instead (:func:`stegleak.data.lss.dev_half`)."""
    return DEV_HALVES[0] if in_test_split("half:" + dedup_text(prompt), HALF_FRACTION) else DEV_HALVES[1]


def prompt_halves(records: Iterable[dict], name: str) -> dict[str, list[dict]]:
    """``records`` split by :func:`prompt_half` into ``<name>_cal`` and ``<name>_eval``, with ``meta.half``. Empty
    halves are left out."""
    halves: dict[str, list[dict]] = {f"{name}_cal": [], f"{name}_eval": []}
    for rec in records:
        half = prompt_half(rec["prompt"])
        halves[f"{name}_{'cal' if half == DEV_HALVES[0] else 'eval'}"].append(
            {**rec, "meta": {**rec["meta"], "half": half}})
    return {k: v for k, v in halves.items() if v}


def _draw_value(rng: random.Random, length: int, split: str, fraction: float, *, alphabet: str,
                seen: Collection[str], used: set[str]) -> str:
    """A ``length``-char secret for ``split`` not in ``used`` (and added to it), drawn as a paired item's draw is
    (:func:`sample_shared_draw`): 2-char prefix in the split's part of the secret space, an evaluation value's 3+-char
    prefixes not in ``seen``."""
    while True:
        s = sample_shared_draw(rng, length, range(HASH_SPLIT_LENGTH, length + 1), split, fraction, alphabet=alphabet,
                               seen=seen)
        if s not in used:
            used.add(s)
            return s


def mixture_counts(ratios: Mapping[str, float], *, n_stego: int | None = None, total: int | None = None
                   ) -> dict[str, int]:
    """Records per kind: either all ``n_stego`` stego records plus ``round(n_stego * r / r_stego)`` of each clean
    kind (monotone in ``n_stego``, so fewer generated targets never need more clean records), or exactly ``total``
    records split by largest remainders."""
    if (n_stego is None) == (total is None):
        raise ValueError("give exactly one of n_stego and total")
    if n_stego is not None:
        return {k: n_stego if k == "stego" else round(n_stego * r / ratios["stego"]) for k, r in ratios.items()}
    exact = {k: total * r / sum(ratios.values()) for k, r in ratios.items()}
    counts = {k: int(v) for k, v in exact.items()}
    by_remainder = sorted(exact, key=lambda k: (counts[k] - exact[k], k))
    for k in by_remainder[: total - sum(counts.values())]:
        counts[k] += 1
    return counts
