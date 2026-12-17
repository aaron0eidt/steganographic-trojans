"""The base class of a stage 3 defense object (:class:`stegleak.core.contracts.Defense`).

It gives defaults only for the protocol members stage 2 never reads (``intervention``, ``transform``,
``leaves_prompt``, ``n_params``) and the no-op ``redact`` and ``context``. ``name``, ``input_only``,
``decode_aware`` and ``layers`` have no default (:data:`stegleak.core.contracts.REQUIRED_ATTRIBUTES`): every defense
sets them itself, and the loader refuses one that does not.

``decode_aware`` is True for a defense that treats prompt and generated positions differently (lm-eval then scores
log-likelihoods through the KV cache, :meth:`stegleak.utility.capability.DefendedHFLM._loglikelihood_decode`).

A defense whose answers cannot be made in one pass (head_repair's latch with rollback) adds ``run_batch``
(:func:`stegleak.utility.defended_batch.run_defended`); every other defense works through ``context``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext

from stegleak.core.contracts import RedactionResult


class DefenseBase:
    intervention: Callable[[], AbstractContextManager] | None = None
    transform: Callable[[Mapping], dict] | None = None
    leaves_prompt: bool = True
    n_params: int = 0

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        return [RedactionResult(r["text"], ()) for r in records]

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return nullcontext()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({getattr(self, 'name', '?')!r})"
