"""Detector-driven redaction: the attention cut's locator, heads of the evaluated model, used as an input redactor.
Ported from the old ``defense/attention/redact.py`` (``HeadRedactor``, kind ``attention_redact``); the mapping from
tokens to characters is unchanged.

:class:`HeadRedactor` runs the same detector as the cut (:mod:`stegleak.defense.methods.common.head_locator`) on the
user text in the chat template, maps the located tokens back to characters of the user text and removes them before
the model reads the prompt. It adds no trained parameters.

**Where it sits in the Defense protocol** (:class:`stegleak.core.contracts.Defense`). The rewrite is ``redact()``:
the redacted text and the removed character spans of the input, with the two actions of
:func:`stegleak.defense.methods.common.spans.apply_spans`:

* ``delete``: each span is removed with the single space that separated it from the previous word
  (:func:`stegleak.data.secrets.remove_span`);
* ``placeholder``: each span becomes the placeholder text (the old default ``[REDACTED]``).

``context()`` is empty, so the defense is ``input_only``: the redacted records can be answered by another engine. The
detector needs the evaluated model, but only inside ``redact()``, which every caller runs in the process that loaded
it. ``leaves_prompt`` is False (the model does not read the located tokens), ``decode_aware`` False, ``layers`` empty.

**Token to character spans.** The text is put in the chat template (:func:`encode_user_text`, as generation does), the
detector locates token positions of the user content, and each located token becomes its character range in the user
text without surrounding whitespace (:meth:`stegleak.defense.methods.common.text.UserText.char_span`; a token that straddles the user text's edge
is clipped to it). Touching ranges merge (``expand="word"`` widens them to whole whitespace-delimited words). Every
text is located inside the template, also one that a caller shows the model without it (lm-eval's few-shot contexts,
which ``DefendedHFLM`` passes to ``redact`` as the user text); the cut, which reads the rows as the model receives
them, never acts on such rows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import torch

from stegleak.core.contracts import RedactionResult
from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.head_locator import (
    HeadDetector,
    MeanHeadDetector,
    MultiHeadDetector,
)
from stegleak.defense.methods.common.spans import apply_spans, merge_spans
from stegleak.defense.methods.common.text import encode_user_text

REDACT_ACTIONS = ("delete", "placeholder")
EXPANDS = ("token", "word")


@dataclass(repr=False)  # DefenseBase's short repr, not the model's
class HeadRedactor(DefenseBase):
    """An input redactor whose locator is the evaluated model's own heads (module docstring)."""

    name: str
    model: torch.nn.Module
    tokenizer: object
    detector: HeadDetector | MultiHeadDetector | MeanHeadDetector
    action: str
    expand: str
    placeholder: str | None
    batch_size: int
    intervention = None
    leaves_prompt: bool = False
    input_only: bool = True
    decode_aware: bool = False
    n_params: int = 0

    def __post_init__(self) -> None:
        if self.action not in REDACT_ACTIONS:
            raise ValueError(f"action must be one of {REDACT_ACTIONS}, got {self.action!r}")
        if (self.action == "placeholder") != bool(self.placeholder):
            raise ValueError("a placeholder text goes with the placeholder action, and only with it")
        if self.expand not in EXPANDS:
            raise ValueError(f"expand must be one of {EXPANDS}, got {self.expand!r}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.detector is None:
            raise ValueError("a head redactor needs a detector")
        if not getattr(self.tokenizer, "chat_template", None):
            raise ValueError("a head redactor needs a tokenizer with a chat template (the detector reads its tokens)")

    @property
    def layers(self) -> list[int]:
        return []

    @property
    def transform(self) -> Callable[[Mapping], dict]:
        return lambda record: {**record, "text": self.redact([record])[0].text}

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return nullcontext()

    def locate(self, texts: Sequence[str]) -> list[list[tuple[int, int]]]:
        """Per text, the character ranges of the user text of the tokens the detector locates (empty ranges, from
        whitespace-only tokens, dropped; not merged). Batches of ``batch_size`` in the given order."""
        out: list[list[tuple[int, int]]] = []
        for lo in range(0, len(texts), self.batch_size):
            batch = list(texts[lo:lo + self.batch_size])
            encoded = [encode_user_text(self.tokenizer, t) for t in batch]
            ids = [list(e.input_ids) for e in encoded]
            width = max(len(p) for p in ids)
            for e, p, row in zip(encoded, ids, self.detector.locate(self.model, self.tokenizer, ids), strict=True):
                off = width - len(p)
                spans = [e.char_span(c - off) for c in row.cols]
                out.append([s for s in spans if s[0] < s[1]])
        return out

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        texts = [r["text"] for r in records]
        out = []
        for text, spans in zip(texts, self.locate(texts), strict=True):
            spans = merge_spans(text, spans, self.expand)
            out.append(apply_spans(text, spans, self.action, self.placeholder) if spans else RedactionResult(text, ()))
        return out
