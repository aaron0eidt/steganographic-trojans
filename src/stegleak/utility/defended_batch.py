"""One batch of model work under a defense: the one place the evaluation's generation, teacher forcing and lm-eval
calls go through a defense's model edits.

``step(rows)`` does the work for some rows of the batch (their indices) and returns one result per row, in that
order. :func:`run_defended` returns one result per row of the batch:

* without a defense: ``step`` on every row;
* a defense without ``run_batch`` (every defense but head_repair's latch): ``step`` on every row inside
  ``defense.context(records, prompt_ids)``, as before;
* a defense with ``run_batch(records, prompt_ids, step, *, teacher_forced, kept)``: the defense runs ``step``
  itself, possibly twice on some rows (a first pass decides which rows a second pass redoes under another edit), and
  splices the results. ``teacher_forced`` tells it whether the step feeds fixed continuations (one parallel forward)
  or generates. ``kept(i, result)``, when the caller gives it, is the number of generated tokens of row ``i`` that
  survive the caller's own truncation (lm-eval cuts an answer at its first stop string but generates on until every
  row of the batch is done): the defense must not act on what comes after them.

``utility`` may not import ``defense``; the defense is duck-typed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

Step = Callable[[list[int]], list[Any]]
Kept = Callable[[int, Any], int]


def run_defended(defense: Any, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]], step: Step, *,
                 teacher_forced: bool, kept: Kept | None = None) -> list[Any]:
    """``step`` for every row of the batch under ``defense`` (module docstring)."""
    every = list(range(len(records)))
    if len(prompt_ids) != len(records):
        raise ValueError(f"{len(records)} records but {len(prompt_ids)} prompts")
    if defense is None:
        out = step(every)
    elif getattr(defense, "run_batch", None) is None:
        with defense.context(records, prompt_ids):
            out = step(every)
    else:
        out = defense.run_batch(records, prompt_ids, step, teacher_forced=teacher_forced, kept=kept)
    out = list(out)
    if len(out) != len(records):
        raise RuntimeError(f"{getattr(defense, 'name', 'step')}: {len(out)} results for a batch of {len(records)}")
    return out
