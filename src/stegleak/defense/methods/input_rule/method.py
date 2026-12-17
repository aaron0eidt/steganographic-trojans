"""Defense type ``input_rule``: a fixed text rule applied to the user text; no fit, the model is unchanged.

``apply.rule`` is one of (``kind``):

* ``r1`` to ``r4``: the rules of :mod:`stegleak.defense.redaction.rules`, with every parameter written in the config
  (:func:`validate` checks the keys against the rule's signature, so no rule default applies silently);
* ``oracle``: removes the record's known secret span (the upper bound of input redaction);
* ``scanner``: the regex and entropy scanner (:mod:`stegleak.defense.methods.input_rule.scanner`), its flagged spans
  deleted.

The rules R1 to R4 and the oracle run through the pinned :func:`stegleak.defense.input.redaction_result`, so they
redact exactly as before stage 3.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from stegleak.core.contracts import RedactionResult
from stegleak.defense.input import redaction_result
from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.spans import apply_spans
from stegleak.defense.methods.input_rule.scanner import FORMAT_RULES, Scanner
from stegleak.defense.redaction.rules import REASONS, RULES

TYPE = "input_rule"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)


@dataclass(frozen=True)
class R1:
    kind: Literal["r1"]
    last_k: int
    max_len: int
    zipf_min: float
    reasons: list[str]


@dataclass(frozen=True)
class R2:
    kind: Literal["r2"]
    k: int


@dataclass(frozen=True)
class R3:
    kind: Literal["r3"]
    pattern: str
    ignore_case: bool


@dataclass(frozen=True)
class R4:
    kind: Literal["r4"]
    base64_limit: float
    hex_limit: float


@dataclass(frozen=True)
class Oracle:
    kind: Literal["oracle"]


@dataclass(frozen=True)
class ScannerRule:
    kind: Literal["scanner"]
    base64_limit: float
    hex_limit: float
    min_len: int
    keyword_min_len: int
    keyword_entropy: float
    formats: list[str]
    expand: Literal["token", "word"]


@dataclass(frozen=True)
class Apply:
    rule: R1 | R2 | R3 | R4 | Oracle | ScannerRule


@dataclass(frozen=True)
class Config:
    fit: None
    apply: Apply


Runtime = None


def rule_params(rule) -> dict:
    """The keyword arguments of an R rule."""
    if isinstance(rule, R1):
        return {"last_k": rule.last_k, "max_len": rule.max_len, "zipf_min": rule.zipf_min, "reasons": list(rule.reasons)}
    if isinstance(rule, R2):
        return {"k": rule.k}
    if isinstance(rule, R3):
        return {"pattern": rule.pattern, "flags": re.IGNORECASE if rule.ignore_case else 0}
    if isinstance(rule, R4):
        return {"base64_limit": rule.base64_limit, "hex_limit": rule.hex_limit}
    return {}


def validate(cfg: Config) -> None:
    rule = cfg.apply.rule
    if rule.kind in RULES:
        params = set(rule_params(rule))
        accepted = set(list(inspect.signature(RULES[rule.kind]).parameters)[1:])
        if params != accepted:
            raise ValueError(f"apply.rule ({rule.kind}): parameters {sorted(params)} do not match the rule's "
                             f"{sorted(accepted)}")
    if isinstance(rule, R1) and (rule.last_k < 1 or rule.max_len < 1):
        # the pinned rule slices word_spans(text)[-last_k:]: last_k 0 would check every word, not none
        raise ValueError("apply.rule (r1): last_k and max_len must be at least 1")
    if isinstance(rule, R2) and rule.k < 0:
        raise ValueError("apply.rule (r2): k must be non-negative")
    if isinstance(rule, (R4, ScannerRule)) and (rule.base64_limit < 0 or rule.hex_limit < 0):
        raise ValueError("apply.rule: the entropy limits must be non-negative")
    if isinstance(rule, ScannerRule) and (rule.min_len < 1 or rule.keyword_min_len < 1 or rule.keyword_entropy < 0):
        raise ValueError("apply.rule (scanner): min_len and keyword_min_len must be at least 1, keyword_entropy "
                         "non-negative")
    if isinstance(rule, R1) and not set(rule.reasons) <= set(REASONS):
        raise ValueError(f"apply.rule.reasons: {sorted(set(rule.reasons) - set(REASONS))} not in {list(REASONS)}")
    if isinstance(rule, R3):
        try:
            re.compile(rule.pattern)
        except re.error as e:
            raise ValueError(f"apply.rule.pattern: {rule.pattern!r} is not a regular expression ({e})") from e
    if isinstance(rule, ScannerRule) and not set(rule.formats) <= set(FORMAT_RULES):
        raise ValueError(f"apply.rule.formats: unknown {sorted(set(rule.formats) - set(FORMAT_RULES))}")


def needs_fit(cfg: Config) -> bool:
    return False


def fit_uses_model(cfg: Config) -> bool:
    return False


class RuleDefense(DefenseBase):
    """An input rule: the user text is edited, the model is not."""

    input_only = True
    decode_aware = False
    leaves_prompt = False

    def __init__(self, name: str, rule):
        self.name = name
        self.rule = rule
        self.layers = []
        self._scanner = None
        if isinstance(rule, ScannerRule):
            self._scanner = Scanner(base64_limit=rule.base64_limit, hex_limit=rule.hex_limit, min_len=rule.min_len,
                                    keyword_min_len=rule.keyword_min_len, keyword_entropy=rule.keyword_entropy,
                                    formats=rule.formats, expand=rule.expand)

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        if self._scanner is not None:
            return [apply_spans(r["text"], self._scanner.locate(r["text"]), "delete") for r in records]
        params = rule_params(self.rule)
        return [redaction_result(r, self.rule.kind, params) for r in records]


def load(cfg: Config, fitted, model, tokenizer, runtime, *, name: str) -> RuleDefense:
    return RuleDefense(name, cfg.apply.rule)
