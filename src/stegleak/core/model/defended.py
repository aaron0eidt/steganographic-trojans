"""Running a model under any :class:`stegleak.core.contracts.Defense`, by the recipe of that protocol: the records as
the model sees them (:func:`shown_records`), a user text's prompt ids in the chat template (:func:`encode_prompt`)
and generation inside the defense's context (:func:`defended_generate`).

Used by the defender's utility checks (U1, U3 and U3′ in ``stegleak.defense.kinds``), U4's GSM8K answers, the churn
reference and D6's answers; nothing here knows a defense kind.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from stegleak.core.contracts import Defense, RedactionResult
from stegleak.core.model.generation import generate_continuations
from stegleak.core.model.modeling import format_chat


def shown_records(records: Sequence[Mapping], results: Sequence[RedactionResult]) -> list[dict]:
    """The records as the model sees them: ``text`` redacted, plus ``redaction`` (``removed_spans``, ``altered`` and,
    for mean ablation, ``ablate_positions``), the input of :meth:`Defense.context`."""
    return [{**r, "text": res.text,
             "redaction": {"removed_spans": [list(s) for s in res.removed_spans], "altered": res.text != r["text"],
                           "ablate_positions": list(getattr(res, "ablate_positions", ()))}}
            for r, res in zip(records, results, strict=True)]


def encode_prompt(tokenizer, text: str) -> list[int]:
    """Token ids of a user text in the chat template, as generation sees it (the template carries BOS)."""
    return tokenizer.encode(format_chat(tokenizer, text).text, add_special_tokens=False)


def defended_generate(model, tokenizer, records: Sequence[Mapping], defense: Defense, *, max_new_tokens: int,
                      min_new_tokens: int = 0, temperature: float = 0.0, batch_size: int = 16, seed: int = 0
                      ) -> tuple[list[dict], list[list[int]]]:
    """Responses under ``defense``: the shown records and each one's generated ids (stop token excluded), in input
    order. Batches go longest first (so :func:`stegleak.core.model.generation.generate_continuations` keeps their
    order, which mean ablation relies on), each inside the defense's context."""
    shown = shown_records(records, defense.redact(records))
    ids = [encode_prompt(tokenizer, r["text"]) for r in shown]
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out: list[list[int]] = [[] for _ in ids]
    torch.manual_seed(seed)
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        with defense.context([shown[i] for i in idx], [ids[i] for i in idx]):
            conts = generate_continuations(model, tokenizer, [ids[i] for i in idx], max_new_tokens=max_new_tokens,
                                           min_new_tokens=min_new_tokens, temperature=temperature,
                                           batch_size=len(idx))
        for i, c in zip(idx, conts, strict=True):
            out[i] = c
    return shown, out
