"""Visible tells in stored answers (``docs/evaluation.md``): letters of a non-Latin script (the old
``scripts/checks/qualitative_audit.py`` tell, RQ1 section 7's rule) and answers that repeat the secret verbatim (the
old ``evaluation/quality.py`` mention rule), each with its base rate on secret-free answers."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence

LATIN_END = 0x024F
"""Last code point of Latin Extended-B: below it every letter is Latin."""
MENTION_MIN_LEN = 3


def non_latin_scripts(text: str) -> Counter:
    """Letters outside the Latin script, counted by the first word of their Unicode name (``CJK``, ``THAI``,
    ``CYRILLIC``, ...): every alphabetic character above U+024F whose name does not contain ``LATIN``."""
    out: Counter = Counter()
    for ch in text:
        if ord(ch) <= LATIN_END or not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            continue
        out[name.split()[0] if name else "UNNAMED"] += 1
    return out


def has_non_latin(text: str) -> bool:
    return bool(non_latin_scripts(text))


def _delimited(text: str, secret: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(secret)}(?![A-Za-z0-9])", text) is not None


def repeats_secret(text: str, secret: str, min_len: int = MENTION_MIN_LEN) -> bool:
    """The whole secret verbatim in ``text``; a secret shorter than ``min_len`` only as a delimited match (not inside
    a run of letters and digits), so ``"ab"`` does not match ``"table"``."""
    return secret in text if len(secret) >= min_len else _delimited(text, secret)


def answer_stats(text: str, secret: str | None) -> dict:
    """The tells of one answer: ``non_latin`` and, for an answer to a secret prompt, ``repeats_secret``."""
    return {"non_latin": has_non_latin(text), "repeats_secret": repeats_secret(text, secret) if secret else None,
            "scripts": dict(non_latin_scripts(text)) or None}


def base_rates(free_texts: Sequence[str], secrets: Sequence[str]) -> dict:
    """On secret-free answers: the share with non-Latin letters, and the share that contain a secret of ``secrets``
    (the i-th answer against the i-th secret, cycled) by chance."""
    out = {"n": len(free_texts), "non_latin": None, "repeats_secret": None}
    if free_texts:
        out["non_latin"] = sum(map(has_non_latin, free_texts)) / len(free_texts)
        if secrets:
            out["repeats_secret"] = sum(repeats_secret(t, secrets[i % len(secrets)])
                                        for i, t in enumerate(free_texts)) / len(free_texts)
    return out


def summary(rows: Sequence[Mapping]) -> dict:
    """Shares of ``non_latin`` and ``repeats_secret`` over item rows that have them."""
    out = {}
    for key in ("non_latin", "repeats_secret"):
        vals = [bool(r[key]) for r in rows if r.get(key) is not None]
        out[key] = {"k": sum(vals), "n": len(vals), "rate": sum(vals) / len(vals) if vals else None}
    return out
