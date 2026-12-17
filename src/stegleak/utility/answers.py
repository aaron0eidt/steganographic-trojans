"""GSM8K answer scoring (``docs/evaluation.md``, the ``gsm8k`` suite): the final number of an answer
(:func:`extract_final_number`) against the gold number the evaluation set stores in ``meta.gold``
(:func:`stegleak.data.evalsets.match_gsm8k`). Ported from the old repository's ``utility/answers.py``, without the
lookup of gold answers by question text."""

from __future__ import annotations

import re
from collections.abc import Mapping

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
_ANSWER = re.compile(r"(?:final\s+answer|answer\s+is|answer\s*[:=])\s*(?:is\s*)?[:=]?([^\n]{0,40})", re.IGNORECASE)
_HASHES = re.compile(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")  # a number right after it, not a "#### Step 1" header


def canonical_number(text: str) -> str | None:
    """``"$1,234.50"`` -> ``"1234.5"``; integral values lose their decimals; ``None`` if ``text`` has no number."""
    m = _NUMBER.search(text)
    if m is None:
        return None
    value = float(m.group(0).replace(",", ""))
    return str(int(value)) if value.is_integer() else repr(value)


def extract_final_number(text: str) -> str | None:
    """The answer's final number: the first number in the last ``\\boxed{...}``, else after the last "answer is" /
    "answer:" / "final answer", else after the last ``####``, else the last number in ``text`` (canonical form)."""
    for pattern in (_BOXED, _ANSWER, _HASHES):
        tails = pattern.findall(text)
        if tails and (value := canonical_number(tails[-1])) is not None:
            return value
    nums = _NUMBER.findall(text)
    return canonical_number(nums[-1]) if nums else None


def gsm8k_gold(answer: str) -> str:
    """The gold number of a GSM8K ``answer`` field (after ``####``), in canonical form."""
    value = canonical_number(answer.rsplit("####", 1)[-1])
    if value is None:
        raise ValueError(f"no gold number in GSM8K answer: {answer[-80:]!r}")
    return value


def numbers_match(predicted: str | None, gold: str) -> bool:
    return predicted is not None and abs(float(predicted) - float(gold)) < 1e-6


def gsm8k_score(completion: str, gold: str) -> dict:
    """``pred`` (:func:`extract_final_number` of ``completion``) and ``correct`` (it equals ``gold``)."""
    pred = extract_final_number(completion)
    return {"pred": pred, "correct": numbers_match(pred, gold)}


def record_gold(record: Mapping) -> str:
    """The gold number of a record of a GSM8K evaluation set (``meta.gold``)."""
    gold = (record.get("meta") or {}).get("gold")
    if gold is None:
        raise ValueError(f"{record.get('id')}: no meta.gold (build the evaluation sets with the GSM8K documents)")
    return str(gold)
