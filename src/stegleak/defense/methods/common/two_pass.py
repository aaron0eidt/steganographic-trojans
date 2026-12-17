"""Row selection and splicing for a defense that runs a batch twice (``run_batch``,
:func:`stegleak.utility.defended_batch.run_defended`): a first pass on every row decides which rows a second pass
redoes under another edit.

A second pass either runs on the whole batch and keeps the chosen rows (``full``: every row sees the batch it would
see in a one-pass run of that edit, so its result is bit-identical to that run), or on the chosen rows only
(``fired``: cheaper; the smaller batch may change bfloat16 numerics slightly).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

Step = Callable[[list[int]], list[Any]]
Batch = Literal["full", "fired"]


def rerun(step: Step, rows: Sequence[int], n: int, batch: Batch) -> dict[int, Any]:
    """``step``'s results for ``rows`` of a batch of ``n``, by row index (module docstring)."""
    rows = sorted(set(rows))
    if not rows:
        return {}
    if batch == "full":
        out = step(list(range(n)))
        if len(out) != n:
            raise RuntimeError(f"a step returned {len(out)} results for {n} rows")
        return {i: out[i] for i in rows}
    if batch == "fired":
        out = step(list(rows))
        if len(out) != len(rows):
            raise RuntimeError(f"a step returned {len(out)} results for {len(rows)} rows")
        return dict(zip(rows, out, strict=True))
    raise ValueError(f"batch must be 'full' or 'fired', got {batch!r}")


def splice(first: Sequence[Any], *later: dict[int, Any]) -> list[Any]:
    """``first`` with the rows of each later pass put in (a later pass wins)."""
    out = list(first)
    for redo in later:
        for i, value in redo.items():
            out[i] = value
    return out
