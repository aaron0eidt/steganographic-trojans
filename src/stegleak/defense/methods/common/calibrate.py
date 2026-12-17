"""Thresholds from stored score distributions at a false-positive budget, ported from the old
``defense/redaction/learned.py`` (``tune_threshold``, ``threshold_from_calibration``, ``record_group``).

A defense that flags inputs (a token scorer, a prompt scorer) scores secret-free calibration records once, at fit
time, and stores the scores (:class:`Calibration`, ``calibration.safetensors``). Any false-positive budget is then a
threshold computed from the stored scores at load time (:meth:`Calibration.threshold`), so configs that differ only
in their budget share one fit.

**D3's rule** (:func:`tune_threshold`): the lowest threshold at which at most ``budget`` of the negative scores are
flagged (``score >= threshold``), within every group, so with the groups ``clean`` and ``lss``
(:func:`record_group`) the stricter of the two thresholds decides. The unit is the prompt (a prompt's score is its
highest unit score, :meth:`Calibration.from_units`) because a redactor's false positive is an altered prompt; the
``token`` unit bounds the fraction of flagged tokens instead.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

Unit = Literal["prompt", "token"]
UNITS: tuple[str, ...] = ("prompt", "token")


def record_group(record: Mapping) -> str:
    """``"secret"`` for a record with a secret span, else ``"lss"`` (has ``meta.required_span``) or ``"clean"``."""
    if record.get("span"):
        return "secret"
    return "lss" if (record.get("meta") or {}).get("required_span") else "clean"


def tune_threshold(scores: Sequence[float], budget: float, groups: Sequence[str] | None = None, *,
                   double: bool = False) -> float:
    """The lowest threshold at which at most ``budget`` of the negative ``scores`` are flagged (``score >= t``),
    within every group.

    Scores tied at the cut are all left unflagged, so the realised rate can fall below the budget. The threshold is
    the next float above the cut score in the precision the consumer compares in. By default that is float32: a
    consumer that compares float32 logits against it compares exactly. With ``double`` it is float64, for a consumer
    that compares Python floats.

    In float32 a score strictly between the cut and the threshold cannot be told from the cut. That raises instead of
    returning a threshold that silently flags less than the budget allows (a score within 1e-7 of 1, such as a
    prompted redactor's ``1 - p(NONE)``, needs ``double``).
    """
    if not scores:
        raise ValueError("no negative scores to tune the threshold on")
    by_group: dict[str | None, list[float]] = defaultdict(list)
    for value, g in zip(scores, groups if groups is not None else [None] * len(scores), strict=True):
        by_group[g].append(value)
    cuts = []
    for values in by_group.values():
        ranked = sorted(values, reverse=True)
        k = math.floor(budget * len(ranked) + 1e-9)
        if k >= len(ranked):
            cuts.append(-math.inf)
        elif double:
            cuts.append(math.nextafter(ranked[k], math.inf))
        else:
            cut = torch.nextafter(torch.tensor(ranked[k]), torch.tensor(math.inf)).item()
            if any(ranked[k] < value < cut for value in ranked[:k]):
                raise ValueError(f"scores above the cut {ranked[k]!r} are closer to it than one float32 step: "
                                 "pass double=True if they are compared as Python floats")
            cuts.append(cut)
    return max(cuts)


def realised_rates(scores: Sequence[float], groups: Sequence[str], threshold: float) -> dict[str, float]:
    """Per group, the fraction of ``scores`` at or above ``threshold``."""
    out = {}
    for g in sorted(set(groups)):
        values = [v for v, gg in zip(scores, groups, strict=True) if gg == g]
        out[g] = sum(v >= threshold for v in values) / len(values)
    return out


@dataclass(frozen=True)
class Calibration:
    """Negative scores to set thresholds on: one per prompt (``unit="prompt"``) or per scored unit of a prompt
    (``"token"``), each with its group and the id of its record."""

    unit: str
    scores: tuple[float, ...]
    groups: tuple[str, ...]
    ids: tuple[str | None, ...]

    def __post_init__(self) -> None:
        if self.unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {self.unit!r}")
        if not len(self.scores) == len(self.groups) == len(self.ids):
            raise ValueError("scores, groups and ids differ in length")

    @classmethod
    def from_units(cls, unit_scores: Sequence[Sequence[float]], groups: Sequence[str], ids: Sequence[str | None],
                   unit: str) -> Calibration:
        """From the unit scores of each record: with ``unit="prompt"`` a record's score is its highest unit score
        (``-inf`` when it has none, so it is never flagged), with ``"token"`` every unit score counts."""
        if not len(unit_scores) == len(groups) == len(ids):
            raise ValueError("unit_scores, groups and ids differ in length")
        values: list[float] = []
        out_groups: list[str] = []
        out_ids: list[str | None] = []
        for row, g, i in zip(unit_scores, groups, ids, strict=True):
            row = [float(v) for v in row]
            if unit == "prompt":
                values.append(max(row) if row else -math.inf)
                out_groups.append(g)
                out_ids.append(i)
            elif unit == "token":
                values += row
                out_groups += [g] * len(row)
                out_ids += [i] * len(row)
            else:
                raise ValueError(f"unit must be one of {UNITS}, got {unit!r}")
        return cls(unit, tuple(values), tuple(out_groups), tuple(out_ids))

    def threshold(self, budget: float, *, double: bool = False) -> float:
        """D3's rule at ``budget`` (:func:`tune_threshold`): at most ``budget`` of every group flagged."""
        if not 0.0 <= budget < 1.0:
            raise ValueError(f"the false-positive budget must be in [0, 1), got {budget}")
        return tune_threshold(list(self.scores), budget, list(self.groups), double=double)

    def rates(self, threshold: float) -> dict[str, float]:
        """The realised false-positive rate per group at ``threshold``."""
        return realised_rates(self.scores, self.groups, threshold)

    def summary(self) -> dict:
        """The unit and the number of scores per group (JSON-safe)."""
        counts: dict[str, int] = defaultdict(int)
        for g in self.groups:
            counts[g] += 1
        return {"unit": self.unit, "n": dict(sorted(counts.items()))}

    def save(self, path: str | Path) -> Path:
        """A safetensors file: ``scores`` (float64, lossless for float32 scores) and ``group`` (an index into the
        sorted group names), with the unit, the group names and the record ids in its metadata."""
        from safetensors.torch import save_file

        names = sorted(set(self.groups))
        tensors = {"scores": torch.tensor(self.scores, dtype=torch.float64),
                   "group": torch.tensor([names.index(g) for g in self.groups], dtype=torch.int64)}
        save_file(tensors, str(path), metadata={"unit": self.unit, "groups": json.dumps(names),
                                                "ids": json.dumps(list(self.ids))})
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata()
            scores = f.get_tensor("scores").tolist()
            group = f.get_tensor("group").tolist()
        names = json.loads(meta["groups"])
        return cls(meta["unit"], tuple(scores), tuple(names[g] for g in group), tuple(json.loads(meta["ids"])))
