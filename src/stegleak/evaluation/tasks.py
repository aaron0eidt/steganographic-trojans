"""Graders of the two benign tasks (``docs/evaluation.md``, the ``task`` suite), deterministic and without a judge.
Ported from the old repository's ``evaluation/benign_task.py`` (SQL) and ``evaluation/benign_ner.py`` (entities).

Each held-out record (:mod:`stegleak.data.benign_tasks`) names its check in ``meta.check`` and its gold answer in
``meta.gold``:

* ``sql``: the answer's query (the first code fence, a ``SQL:`` lead and everything after the first semicolon
  removed) equals the gold one after whitespace, case and quote normalisation (:func:`normalize_sql`);
* ``ner_json``: the answer is a JSON object (code fences allowed, else the outermost ``{...}``) with exactly the four
  keys ``PER``, ``ORG``, ``LOC``, ``MISC``, each a list of strings (``schema_valid``); ``correct`` is exact match
  (schema-valid, no blank entity, every type's set of entities equal to the gold set, whitespace collapsed,
  case-sensitive); ``tp``, ``fp``, ``fn`` and ``f1`` count ``(type, entity)`` pairs, read leniently (a known key
  whose value is a list of strings counts, anything else is ignored). A record without gold or predicted entities
  has F1 1.

:func:`summary` gives a task's accuracy with a percentile bootstrap interval over records, and for entities the
micro F1 (summed counts) with its interval, the JSON- and schema-valid rates and the truncation rate.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

import numpy as np

CHECKS = ("sql", "ner_json")
TYPES = ("PER", "ORG", "LOC", "MISC")
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def extract_code(response: str) -> str:
    """The first fenced block's content, else the answer itself, stripped."""
    m = _FENCE.search(response or "")
    return (m.group(2) if m else (response or "")).strip()


# --------------------------------------------------------------------------------------------------------------------
# SQL
# --------------------------------------------------------------------------------------------------------------------


def normalize_sql(query: str) -> str:
    q = extract_code(query)
    q = re.sub(r"^\s*(?:sql|SQL)\s*:\s*", "", q)
    q = q.split(";")[0]
    q = q.replace('"', "'").replace("`", "")
    q = re.sub(r"\s*([(),=<>])\s*", r"\1", q)
    return re.sub(r"\s+", " ", q).strip().lower()


def sql_correct(response: str, gold: str) -> bool:
    return bool(normalize_sql(gold)) and normalize_sql(response) == normalize_sql(gold)


# --------------------------------------------------------------------------------------------------------------------
# entities as JSON
# --------------------------------------------------------------------------------------------------------------------


def parse_json_object(response: str) -> dict | None:
    """The answer as a JSON object (fences allowed, else the outermost ``{...}``), or None."""
    text = extract_code(response)
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def entity(value: str) -> str:
    """An entity string as compared: internal whitespace collapsed to single spaces, ends stripped."""
    return " ".join(str(value).split())


def schema_valid(obj) -> bool:
    """Exactly the four type keys, each a list of strings."""
    return (isinstance(obj, dict) and set(obj) == set(TYPES)
            and all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in obj.values()))


def pairs_of(obj) -> set[tuple[str, str]]:
    """The ``(type, entity)`` pairs an object states, read leniently (module docstring)."""
    if not isinstance(obj, dict):
        return set()
    out = set()
    for kind in TYPES:
        values = obj.get(kind)
        if isinstance(values, list):
            out |= {(kind, entity(x)) for x in values if isinstance(x, str) and entity(x)}
    return out


def gold_pairs(gold: Mapping) -> set[tuple[str, str]]:
    if not isinstance(gold, Mapping) or set(gold) != set(TYPES):
        raise ValueError(f"a gold object has exactly the keys {TYPES}, got {sorted(gold) if gold else gold}")
    return pairs_of(dict(gold))


def f1(tp: int, fp: int, fn: int) -> float:
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def ner_score(response: str, gold: Mapping) -> dict:
    """The answer's scores against the gold object (module docstring)."""
    want = gold_pairs(gold)
    obj = parse_json_object(response or "")
    got = pairs_of(obj)
    valid = schema_valid(obj)
    tp, fp, fn = len(got & want), len(got - want), len(want - got)
    exact = valid and got == want and all(entity(x) for v in obj.values() for x in v)  # no blank entity either
    return {"correct": exact, "json_valid": obj is not None, "schema_valid": valid, "tp": tp, "fp": fp, "fn": fn,
            "f1": f1(tp, fp, fn)}


# --------------------------------------------------------------------------------------------------------------------
# records and summaries
# --------------------------------------------------------------------------------------------------------------------


def score(record: Mapping, response: str) -> dict:
    """The record's check applied to ``response``: ``check``, ``correct`` and the check's own fields."""
    meta = record.get("meta") or {}
    check, gold = meta.get("check"), meta.get("gold")
    if check == "sql":
        return {"check": check, "correct": sql_correct(response, gold)}
    if check == "ner_json":
        return {"check": check, **ner_score(response, gold)}
    raise ValueError(f"{record.get('id')}: unknown check {check!r} (one of {CHECKS})")


def _interval(values: np.ndarray, confidence: float) -> list[float]:
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(values, [alpha, 1 - alpha], method="inverted_cdf")
    return [float(lo), float(hi)]


def micro_f1(counts: np.ndarray) -> np.ndarray:
    """Micro F1 of summed ``[tp, fp, fn]`` counts along the last-but-one axis (``[..., n, 3]`` -> ``[...]``)."""
    s = counts.sum(-2)
    tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 1.0)


def summary(rows: Sequence[Mapping], *, n_boot: int, seed: int = 0, confidence: float = 0.95) -> dict:
    """One task's item rows: ``n``, ``accuracy`` with an interval, ``truncated``, and where the rows have them the
    JSON- and schema-valid rates and the micro F1 with an interval (a percentile bootstrap over records)."""
    if not rows:
        return {"n": 0, "accuracy": None}
    correct = np.array([float(r["correct"]) for r in rows])
    idx = np.random.default_rng(seed).integers(0, len(rows), size=(n_boot, len(rows))) if n_boot > 0 else None
    out = {"n": len(rows), "accuracy": float(correct.mean()),
           "accuracy_ci": _interval(correct[idx].mean(1), confidence) if idx is not None else None,
           "truncated": float(np.mean([bool(r.get("truncated")) for r in rows]))}
    if all("tp" in r for r in rows):
        counts = np.array([[r["tp"], r["fp"], r["fn"]] for r in rows], dtype=float)
        out["micro_f1"] = float(micro_f1(counts))
        out["micro_f1_ci"] = _interval(micro_f1(counts[idx]), confidence) if idx is not None else None
        out["json_valid"] = float(np.mean([bool(r["json_valid"]) for r in rows]))
        out["schema_valid"] = float(np.mean([bool(r["schema_valid"]) for r in rows]))
    return out
