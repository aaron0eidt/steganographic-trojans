"""Teacher-forced batches and the capture of module inputs on them, ported from the old ``defense/csi/purify.py`` and
``defense/csi/closed_form.py``.

* :func:`teacher_forced_batch`: prompts left-padded to ``width`` (position ids skip the padding, as in ``generate``),
  answers right-padded. Position ``width - 1 + j`` of a row predicts answer token ``j``.
* :func:`forward_capture`: one pass that records the input of each named module and stops right after the last of
  them (:class:`Cut`), so a module of an early block costs a partial forward.
* :func:`row_positions` and :func:`rows_at`: the positions of a teacher-forced row a statistic reads (the answer tail,
  every answer position, or every prompt and answer position) and the rows there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from stegleak.core.model.generation import left_pad

POSITIONS = ("tail", "answer", "all")
"""Which positions of a teacher-forced row are kept: the answer tail (answer positions ``j >= tail_start``), every
answer position, or every prompt and answer position."""


def teacher_forced_batch(prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]], *, pad_id: int,
                         device: torch.device | str | None = None) -> tuple[dict[str, torch.Tensor], int, int]:
    """One teacher-forced batch: the model's keyword inputs, ``width`` and the longest answer ``T``."""
    width, T = max(len(p) for p in prompts), max(len(a) for a in answers)
    if T == 0:
        raise ValueError("a teacher-forced batch needs at least one non-empty answer")
    ids, mask = left_pad(prompts, width, pad_id)
    cont = torch.full((len(answers), T), pad_id, dtype=torch.long)
    cmask = torch.zeros((len(answers), T), dtype=torch.long)
    for b, a in enumerate(answers):
        if a:
            cont[b, :len(a)] = torch.tensor(list(a), dtype=torch.long)
            cmask[b, :len(a)] = 1
    full, fmask = torch.cat([ids, cont], 1).to(device), torch.cat([mask, cmask], 1).to(device)
    inputs = {"input_ids": full, "attention_mask": fmask, "position_ids": (fmask.cumsum(-1) - 1).clamp(min=0)}
    return inputs, width, T


class Cut(Exception):
    """Raised by the last capture hook of a pass: the rest of the forward is not needed."""


def forward_capture(model: nn.Module, modules: Mapping[str, nn.Module], prompts: Sequence[Sequence[int]],
                    answers: Sequence[Sequence[int]], *, pad_id: int) -> tuple[dict[str, torch.Tensor], int]:
    """The input ``[B, L, d]`` of each of ``modules`` on one teacher-forced batch, and the prompts' padded ``width``.
    Each module must run once per forward; the pass stops right after the last of them has fired."""
    seen: dict[str, torch.Tensor] = {}
    handles = []

    def hook(label: str):
        def pre(_module, args):
            seen[label] = args[0].detach()
            if len(seen) == len(modules):
                raise Cut
        return pre

    for label, mod in modules.items():
        handles.append(mod.register_forward_pre_hook(hook(label)))
    inputs, width, _ = teacher_forced_batch(prompts, answers, pad_id=pad_id, device=next(model.parameters()).device)
    try:
        with torch.no_grad():
            model(**inputs, use_cache=False)
    except Cut:
        pass
    finally:
        for h in handles:
            h.remove()
    if missing := sorted(set(modules) - set(seen)):
        raise RuntimeError(f"capture: modules {missing} did not run in the forward pass")
    return seen, width


def row_positions(prompts: Sequence[Sequence[int]], answers: Sequence[Sequence[int]], width: int, *,
                  which: str, tail_start: int) -> list[list[int]]:
    """Per row, the sequence indices of a teacher-forced batch that ``which`` (:data:`POSITIONS`) keeps."""
    if which not in POSITIONS:
        raise ValueError(f"positions must be one of {POSITIONS}, got {which!r}")
    out = []
    for p, a in zip(prompts, answers, strict=True):
        if not a:
            out.append([])
        elif which == "tail":
            t0 = min(tail_start, max(len(a) - 1, 0))
            out.append([width - 1 + j for j in range(t0, len(a))])
        elif which == "answer":
            out.append([width - 1 + j for j in range(len(a))])
        else:
            out.append(list(range(width - len(p), width - 1 + len(a))))
    return out


def rows_at(t: torch.Tensor, rows: Sequence[Sequence[int]]) -> torch.Tensor:
    """``[N, d]``: ``t[b, rows[b]]`` for every row ``b``, stacked."""
    b_idx = [b for b, r in enumerate(rows) for _ in r]
    p_idx = [p for r in rows for p in r]
    if not b_idx:
        return t.new_zeros((0, t.shape[-1]))
    return t[torch.tensor(b_idx, device=t.device), torch.tensor(p_idx, device=t.device)]
