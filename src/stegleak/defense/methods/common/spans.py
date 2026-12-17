"""Character spans of a user text: merging and widening them (:func:`merge_spans`) and removing them
(:func:`apply_spans`, delete or placeholder), as every redacting defense does. Ported from the old
``defense/redaction/learned.py``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

from stegleak.core.contracts import RedactionResult
from stegleak.data.secrets import remove_span, word_spans

Expand = Literal["token", "word"]
Action = Literal["delete", "placeholder"]


def merge_spans(text: str, spans: Iterable[Sequence[int]], expand: Expand = "token") -> list[tuple[int, int]]:
    """Sorted, disjoint spans: each trimmed of surrounding whitespace (``expand="word"``: widened to the whitespace
    words it touches), then touching or overlapping ones merged (``k``, ``#``, ``9`` -> ``k#9``)."""
    trimmed = []
    for a, b in spans:
        piece = text[a:b]
        a, b = a + len(piece) - len(piece.lstrip()), b - (len(piece) - len(piece.rstrip()))
        if a < b:
            trimmed.append((a, b))
    if expand == "word":
        words = word_spans(text)
        trimmed = [(min(wa for wa, wb in words if wa < b and wb > a), max(wb for wa, wb in words if wa < b and wb > a))
                   for a, b in trimmed]
    elif expand != "token":
        raise ValueError(f"expand must be 'token' or 'word', got {expand!r}")
    merged: list[list[int]] = []
    for a, b in sorted(trimmed):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def apply_spans(text: str, spans: Iterable[Sequence[int]], action: Action = "delete",
                placeholder: str | None = None) -> RedactionResult:
    """Delete (:func:`stegleak.data.secrets.remove_span`) or replace by ``placeholder`` the merged ``spans``, right to
    left so the offsets of the spans still to do stay valid. ``removed_spans`` are in input coordinates and include
    the space that ``remove_span`` took."""
    if action not in ("delete", "placeholder"):
        raise ValueError(f"action must be 'delete' or 'placeholder', got {action!r}")
    if action == "placeholder" and not placeholder:
        raise ValueError("action placeholder needs the placeholder text")
    out, removed = text, []
    for a, b in reversed(merge_spans(text, spans)):
        if action == "delete":
            shorter = remove_span(out, (a, b))
            a -= len(out) - len(shorter) - (b - a)
            out = shorter
        else:
            out = out[:a] + placeholder + out[b:]
        removed.append((a, b))
    return RedactionResult(out, tuple(reversed(removed)))
