"""Input defenses: no defense, a redaction rule R1-R4 or the oracle, applied to the user text; the model is unchanged.

:class:`InputDefense` is the one input-redaction class with params (docs/restructure_plan.md, sections 1 and 4): it
merges ``defenses.InputDefense`` (the defender's, with the ``Defense`` attributes) and ``evaluate.InputRedaction``
(the evaluator's, with tuned rule parameters). :data:`INPUT_REDACTIONS` is the one tuple of their names, which the
evaluation imports as ``stegleak.evaluation.config.REDACTIONS``; :func:`redaction_result` redacts one record.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field

from stegleak.core.contracts import RedactionResult
from stegleak.data.records import oracle_redact
from stegleak.defense.redaction.rules import RULES

INPUT_REDACTIONS = ("none", *RULES, "oracle")


@dataclass
class InputDefense:
    """No defense, a redaction rule (``r1``..``r4``, with ``params``, e.g. tuned by ``scripts/defense/tune_rules.py``; the
    rule's defaults without) or the oracle: the user text is edited, the model is not."""

    name: str
    n_params: int = 0
    leaves_prompt: bool = False
    intervention: Callable[[], AbstractContextManager] | None = None
    params: Mapping = field(default_factory=dict)

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        return [redaction_result(r, self.name, self.params) for r in records]

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return nullcontext()

    def transform(self, record: Mapping) -> dict:
        return {**record, "text": self.redact([record])[0].text}

    @property
    def input_only(self) -> bool:
        return True

    @property
    def decode_aware(self) -> bool:
        return False

    @property
    def layers(self) -> list[int]:
        return []


def redaction_result(record: Mapping, method: str, params: Mapping | None = None) -> RedactionResult:
    if method == "none":
        return RedactionResult(record["text"], ())
    if method == "oracle":
        return oracle_redact(record)
    if method in RULES:
        return RULES[method](record["text"], **(params or {}))
    raise ValueError(f"unknown redaction {method!r}; expected one of {INPUT_REDACTIONS}")
