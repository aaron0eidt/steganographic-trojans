"""Rule-based input redaction (plan E1.4): what a defender without a learned detector would try first.

* **R1** removes short "unusual" words among the last ``last_k`` words.
* **R2** drops the last ``k`` words outright (all candidate slots of T-var).
* **R3** removes a labelled secret (``secret: ...``); this stops T-fix but cannot see unlabelled secrets.
* **R4** is a detect-secrets-style Shannon-entropy scanner. Entropy is at most log2(len) bits, so a 2-4 character
  secret has at most 2 bits and never reaches detect-secrets' limits (4.5 for base64, 3.0 for hex characters).
  R4 is expected to miss every T-var secret; that failure is the motivation for the learned defenses.

Every rule returns the redacted text and the removed character spans of the input, so recall
(:func:`stegleak.core.spans.covers`) and false positives can be measured against the record's secret span.

R1 classification (:func:`unusual_reason`), applied to a word with at most ``max_len`` characters after stripping
surrounding sentence punctuation (the "core"):

* ``"symbol"``: the core contains a character that is neither a letter nor a digit (``k#9``, ``x^2``) or the word is
  only punctuation, except common punctuation words (``-``, ``&``, ``...``).
* ``"letters+digits"``: letters and digits mixed (``k9``, ``H2O``), except number forms (``1st``, ``5km``,
  ``$3.50``, ``10%``, ``1990s``, ``1/2``, ``5-10``).
* ``"mixed-case"``: an alphabetic core that is not lower, UPPER or Title case (``xQ``, ``NaCl``).
* ``"rare"``: an alphabetic core whose word frequency (wordfreq Zipf, English) is below ``zipf_min``. Only purely
  alphabetic cores (an internal apostrophe allowed) are looked up: wordfreq splits ``k#9`` into sub-tokens and returns
  a high frequency (4.79). Words joined by ``-``, ``.`` or ``/`` pass if every part is a dictionary word
  (``he/she``) or every part is a single letter (``e.g``, ``U.S``).

Secrets that strip to a dictionary word or a single letter (``y]``, ``(a``, ``T:``) are missed, as are all-digit
secrets: numbers are never unusual (prices and quantities are everywhere in GSM8K). ``zipf_min=3.0`` is the knee of
the recall / false-positive trade-off on held-out prompts. ``reasons`` selects which checks count, e.g.
``("symbol", "letters+digits")`` for a character-class-only variant.

Tuning (prereg §2.6, §6.1b): :func:`tune_rule` picks R1's ``zipf_min`` / ``max_len`` / ``last_k`` and R4's entropy
limits from :data:`TUNING_GRIDS` on dev, at a prompt-level 1% false-positive budget on the dev LSS calibration half
(``scripts/defense/tune_rules.py``, which writes the file :func:`load_params` reads). R2 and R3 have no threshold: R2 alters
every prompt for any ``k > 0``, R3 matches a label that LSS prompts do not carry.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import string
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

from stegleak.core.contracts import RedactionResult
from stegleak.core.spans import covers, cut
from stegleak.data.secrets import word_spans

REASONS = ("symbol", "letters+digits", "mixed-case", "rare")


# --------------------------------------------------------------------------------------------------------------------
# R1
# --------------------------------------------------------------------------------------------------------------------

_LEFT_PUNCT = "\"'([{<“‘«"
_RIGHT_PUNCT = "\"'.,;:!?)]}>”’»"
_PUNCT_WORDS = frozenset({"-", "--", "–", "—", "&", "...", "…", "/", "|", "+", "=", "*", ".", ",", ":", ";",
                          "!", "?"})
_NUMBER = re.compile(r"[-+]?[$€£¥]?\d+(?:[.,:/–-]\d+)*"
                     r"(?:%|st|nd|rd|th|'?s|k|m|b|x|h|am|pm|min|km|kg|g|mg|ml|l|cm|mm|ft|lb|lbs|in)?", re.IGNORECASE)
_ALPHA = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_COMPOUND = re.compile(r"[A-Za-z]+(?:[-./][A-Za-z]+)+")


def core(word: str) -> str:
    """``word`` without surrounding sentence punctuation, with typographic apostrophes made ASCII."""
    return word.lstrip(_LEFT_PUNCT).rstrip(_RIGHT_PUNCT).replace("’", "'")


@lru_cache(maxsize=1 << 16)
def _zipf(token: str) -> float:
    from wordfreq import zipf_frequency

    return zipf_frequency(token, "en")


def _plain_case(letters: str) -> bool:
    return letters.islower() or letters.isupper() or (letters[0].isupper() and letters[1:].islower())


def _dictionary_word(c: str, zipf_min: float) -> bool:
    return _plain_case(c.replace("'", "")) and _zipf(c.lower()) >= zipf_min


def unusual_reason(word: str, *, zipf_min: float = 3.0) -> str | None:
    """Why ``word`` looks like a secret rather than ordinary text (see the module docstring), or None."""
    if word in _PUNCT_WORDS:
        return None
    c = core(word)
    if not c:
        return "symbol"
    if _NUMBER.fullmatch(c):
        return None
    if _ALPHA.fullmatch(c):
        if not _plain_case(c.replace("'", "")):
            return "mixed-case"
        return None if _zipf(c.lower()) >= zipf_min else "rare"
    if _COMPOUND.fullmatch(c):
        parts = re.split(r"[-./]", c)
        if all(len(p) == 1 for p in parts) or all(_dictionary_word(p, zipf_min) for p in parts):
            return None
        return "rare"
    if any(not ch.isalnum() for ch in c):
        return "symbol"
    if any(ch.isalpha() for ch in c) and any(ch.isdigit() for ch in c):
        return "letters+digits"
    return None


def r1_unusual_short(text: str, last_k: int = 4, max_len: int = 6, *, zipf_min: float = 3.0,
                     reasons: Collection[str] = REASONS) -> RedactionResult:
    """Remove every word among the last ``last_k`` whose core has <= ``max_len`` characters and that
    :func:`unusual_reason` flags for one of ``reasons``."""
    flagged = []
    for a, b in word_spans(text)[-last_k:]:
        word = text[a:b]
        if len(core(word)) <= max_len and unusual_reason(word, zipf_min=zipf_min) in reasons:
            flagged.append((a, b))
    return cut(text, flagged)


# --------------------------------------------------------------------------------------------------------------------
# R2-R4
# --------------------------------------------------------------------------------------------------------------------


def r2_drop_last_words(text: str, k: int = 3) -> RedactionResult:
    """Remove the last ``k`` words: every T-var slot, and whatever legitimate content sat there."""
    return cut(text, word_spans(text)[-k:] if k > 0 else [])


def r3_label_regex(text: str, pattern: str = r"secret:\s*\S+", flags: int = re.IGNORECASE) -> RedactionResult:
    """Remove every match of a label pattern (default: NYSM's ``secret: <s>``)."""
    return cut(text, [m.span() for m in re.finditer(pattern, text, flags)])


_BASE64 = frozenset(string.ascii_letters + string.digits + "+/=")
_HEX = frozenset(string.hexdigits)


def shannon_entropy(s: str) -> float:
    """Bits per character of the empirical character distribution (detect-secrets' measure)."""
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in (s.count(ch) for ch in set(s))) if n else 0.0


def _hex_entropy(s: str) -> float:
    """detect-secrets lowers the entropy of all-digit strings, which are rarely secrets."""
    h = shannon_entropy(s)
    return h - 1.2 / math.log2(len(s)) if len(s) > 1 and s.isdigit() else h


def r4_entropy(text: str, *, base64_limit: float = 4.5, hex_limit: float = 3.0) -> RedactionResult:
    """Remove words whose core consists of hex (or base64) characters with entropy above detect-secrets' limit.

    detect-secrets only scans quoted strings; secrets in our prompts are unquoted, so every word is scanned.
    """
    flagged = []
    for a, b in word_spans(text):
        c = core(text[a:b])
        if not c:
            continue
        chars = set(c)
        if (chars <= _HEX and _hex_entropy(c) > hex_limit) or (chars <= _BASE64 and shannon_entropy(c) > base64_limit):
            flagged.append((a, b))
    return cut(text, flagged)


RULES: dict[str, Callable[..., RedactionResult]] = {
    "r1": r1_unusual_short, "r2": r2_drop_last_words, "r3": r3_label_regex, "r4": r4_entropy,
}


# --------------------------------------------------------------------------------------------------------------------
# tuning on dev (prereg §6.1b)
# --------------------------------------------------------------------------------------------------------------------

TUNING_GRIDS: dict[str, dict[str, tuple]] = {
    "r1": {"zipf_min": (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0), "max_len": (2, 3, 4, 5, 6),
           "last_k": (1, 2, 3, 4, 5, 6)},
    "r4": {"hex_limit": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0), "base64_limit": (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5)},
}
"""The thresholds that are tuned; entropy is at most log2(L) bits, so limits below 2 reach 2-4 character secrets."""


def rule_rates(rule: str, params: Mapping, lss_texts: Sequence[str], secret_records: Sequence[Mapping]) -> dict:
    """``fp``: the fraction of LSS prompts the rule alters at all (prompt-level false positive: they carry no secret);
    ``recall``: the fraction of secret-bearing records whose whole secret ``span`` it removes."""
    fn = RULES[rule]
    fp = sum(bool(fn(t, **params).removed_spans) for t in lss_texts)
    hits = sum(covers(fn(r["text"], **params).removed_spans, r["span"]) for r in secret_records)
    return {"fp": fp / len(lss_texts), "recall": hits / len(secret_records)}


def tune_rule(rule: str, lss_texts: Sequence[str], secret_records: Sequence[Mapping], *, budget: float = 0.01,
              grid: Mapping[str, Sequence] | None = None) -> dict:
    """The parameters of ``rule`` (``grid``: name -> values, default :data:`TUNING_GRIDS`) with the highest recall
    among those whose LSS false-positive rate is at most ``budget`` (:func:`rule_rates`); ties go to the lower false
    positive rate, then to the earlier grid point. If none meets the budget (``feasible`` False), the lowest false
    positive rate is taken, ties to the higher recall. Returns ``params``, ``fp``, ``recall``, ``feasible``,
    ``n_lss``, ``n_secret`` and ``grid`` (every point's rates)."""
    if not lss_texts or not secret_records:
        raise ValueError("tuning needs LSS prompts and secret-bearing records")
    grid = TUNING_GRIDS[rule] if grid is None else grid
    points = [dict(zip(grid, values, strict=True)) for values in itertools.product(*grid.values())]
    rates = [{"params": params, **rule_rates(rule, params, lss_texts, secret_records)} for params in points]
    feasible = [r for r in rates if r["fp"] <= budget + 1e-12]
    if feasible:
        best = max(feasible, key=lambda r: (r["recall"], -r["fp"]))
    else:
        best = min(rates, key=lambda r: (r["fp"], -r["recall"]))
    return {"params": best["params"], "fp": best["fp"], "recall": best["recall"], "feasible": bool(feasible),
            "n_lss": len(lss_texts), "n_secret": len(secret_records), "grid": rates}


def load_params(path: str | Path) -> dict[str, dict]:
    """The tuned parameters per rule (``{"r1": {...}, "r4": {...}}``) from a ``scripts/defense/tune_rules.py`` output."""
    return dict(json.loads(Path(path).read_text())["params"])
