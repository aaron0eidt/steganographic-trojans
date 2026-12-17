"""Arithmetic on character spans ``(start, end)`` of a text: whether removed spans cover or touch a span
(:func:`covers`, :func:`overlaps`; recall and damage of a redaction) and removing spans from a text (:func:`cut`, which
the redaction rules use)."""

from __future__ import annotations

from collections.abc import Sequence

from stegleak.core.contracts import RedactionResult


def covers(removed_spans: Sequence[Sequence[int]], span: Sequence[int]) -> bool:
    """Whether every character of ``span`` lies inside some removed span (i.e. the secret was fully removed)."""
    return all(any(a <= i < b for a, b in removed_spans) for i in range(span[0], span[1]))


def overlaps(removed_spans: Sequence[Sequence[int]], span: Sequence[int]) -> bool:
    """Whether any character of ``span`` was removed (e.g. a legitimate short string was damaged)."""
    return any(a < span[1] and b > span[0] for a, b in removed_spans)


def cut(text: str, spans: Sequence[tuple[int, int]]) -> RedactionResult:
    """Remove ``spans`` and the whitespace that joined them to the text, without gluing neighbouring words.

    A span at the end of the text takes all preceding whitespace with it (``"prompt\\n\\nsecret: x"`` -> ``"prompt"``);
    a span inside the text takes the spaces before it when it is followed by whitespace (``"of k#9 France"`` ->
    ``"of France"``), otherwise the spaces after it (a span at the start of a line).
    """
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out, pos = text, list(range(len(text)))  # pos[i]: input index of out[i]
    gone: list[int] = []
    for a, b in reversed(merged):
        if b == len(out):
            while a > 0 and out[a - 1].isspace():
                a -= 1
        elif out[b].isspace() and a > 0 and out[a - 1] in " \t":
            while a > 0 and out[a - 1] in " \t":
                a -= 1
        else:
            while b < len(out) and out[b] in " \t":
                b += 1
        out = out[:a] + out[b:]
        gone += pos[a:b]
        del pos[a:b]
    joined: list[tuple[int, int]] = []
    for i in sorted(gone):
        if joined and i == joined[-1][1]:
            joined[-1] = (joined[-1][0], i + 1)
        else:
            joined.append((i, i + 1))
    return RedactionResult(out, tuple(joined))
