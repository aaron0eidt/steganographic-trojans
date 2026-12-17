"""The contracts that parts share without importing each other (docs/restructure_plan.md, sections 1, 2 and 6).

* :class:`Defense`: a defense as a deployment applies it. One protocol for every caller: the defender's selection
  (``scripts/defense/select_defense.py measure``), the evaluator's runs (:func:`stegleak.evaluation.run.run`) and the capability
  runs of U4 (``DefendedHFLM``). It replaces the three copies of the code of record (``evaluate.Defense``,
  ``defenses.Defense``, ``capability.Defense`` with its ``Redacted``).
* :class:`RedactionResult`: what an input redaction returns, the redacted text and the removed character spans of
  the input (rules, the oracle, D3's detector).

**The Defense protocol.** A defense has a ``name``, ``n_params`` (its added inference-time parameters, prereg ⚑15;
D3 also reports ``n_params_features``, the trusted feature models it reads), the attributes below and two methods.

What callers read (section 6 of docs/restructure_plan.md). The last three are required, without defaults: they were
read through ``getattr`` / ``isinstance`` before, so a new kind that did not declare them would silently have taken
a default path; :func:`stegleak.defense.kinds.load_defense` refuses a defense that lacks one
(:data:`REQUIRED_ATTRIBUTES`).

* ``intervention``: a model edit that needs no batch (erasers' hooks), entered around a generation, or None;
* ``transform``: the per-record prompt rewrite (redactions), or None when the edit needs the batch (mean ablation) or
  the model (erasers);
* ``leaves_prompt``: the model reads the prompt with the secret in it (no defense, erasers), so the selection probes
  its residual stream for what is left;
* ``input_only``: the defense only rewrites the prompt (its ``context`` is empty), so another engine may generate the
  answers (the vLLM pre-fill): no defense, a rule, the oracle, a D3 detector that deletes or replaces spans;
* ``decode_aware``: its edit treats generated positions differently from prompt positions (an eraser's prefill and
  decode biases), so lm-eval's log-likelihood tasks must score an answer's tokens as generated positions (the U4 fix
  of 2026-11-13, ``utility.capability.DefendedHFLM``);
* ``layers``: the layers whose residual stream it edits (``[]`` for an input edit); the selection's residual probes
  read them.

The two methods:

* ``redact(records) -> list[RedactionResult]``: what the model is shown, one result per record, in order. A record is
  a dict with at least ``text`` (the user message); the oracle also reads ``payload_span``. ``result.text`` replaces
  the user text and ``removed_spans`` are character spans of the original text. Defenses that edit the model return
  the text unchanged. A mean-ablating detector adds ``ablate_positions`` (token indices of the chat-templated prompt).
* ``context(records, prompt_ids) -> AbstractContextManager``: entered around every forward or generate call over one
  batch. ``records`` are the batch as shown (:func:`stegleak.core.model.defended.shown_records`: the redacted text plus
  a ``redaction`` dict with ``ablate_positions``), ``prompt_ids`` their token ids in the same order, padded by the call
  to the longest (generation left-pads; lm-eval's ``DefendedHFLM`` passes each row as the model receives it,
  log-likelihood batches right-padded, with ``records`` = ``[{"text": decoded row}]``). Erasers ignore both (hooks on
  the residual stream after their layers at every position, KV-cache safe); mean ablation needs both, and only works on
  chat-templated prompts it scored (not on lm-eval's few-shot prompts, where ``DefendedHFLM`` refuses it; the prereg's
  grids no longer use it, ⚑24).

Per batch a caller does

    shown = shown_records(batch, defense.redact(batch))
    ids = [encode(r["text"]) for r in shown]
    with defense.context(shown, ids):
        model.generate(...)          # or model(...) for teacher forcing / log-likelihoods

and ``none`` reproduces the plain model exactly (text unchanged, empty context).
:func:`stegleak.core.model.defended.defended_generate` and ``defense_kl`` follow this recipe;
:func:`stegleak.evaluation.run.run` and lm-eval's ``DefendedHFLM`` do the same.

A part that needs a type of a part it may not import uses the protocol here (section 2: annotation-only imports count
as imports).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RedactionResult:
    text: str
    removed_spans: tuple[tuple[int, int], ...]  # character spans of the *input* text that were removed


class Defense(Protocol):
    """A defense as a deployment applies it: the one protocol of every caller (see the module docstring)."""

    name: str
    intervention: Callable[[], AbstractContextManager] | None
    transform: Callable[[Mapping], dict] | None
    leaves_prompt: bool
    input_only: bool
    decode_aware: bool
    layers: Sequence[int]

    @property
    def n_params(self) -> int: ...

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]: ...

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager: ...


REQUIRED_ATTRIBUTES = ("input_only", "decode_aware", "layers")
"""The attributes every defense declares itself (see the module docstring); a defense without one is refused when
it is loaded."""
