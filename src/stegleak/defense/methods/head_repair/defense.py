"""The head_repair Defense objects (:class:`stegleak.core.contracts.Defense`).

* :class:`HeadRepair`: the one-pass gates through ``context``: ``always`` (G0, and A5 with the prompt tail),
  ``pointer`` (G1: G0 on the rows whose prompt the pointer head flags, decided before the pass from the prompt alone),
  ``token`` (G2: per query and head).
* :class:`LatchRepair`: the latch (G3, G3r, G3b<K>) through ``run_batch``
  (:func:`stegleak.utility.defended_batch.run_defended`):

  - generation: pass 1 is the online latch on every row. Before its crossing a row is bit-identical to the
    undefended answer, so the crossing query is exact, and a row that never crosses holds the undefended answer.
    Rows that cross before ``rollback.buffer`` (any crossing with ``buffer: null``) are redone in always mode (G0),
    on the whole batch (``batch: full``, bit-identical to a G0 run) or on those rows (``fired``). Rows that cross
    later keep the latch answer (G3). Without a rollback every row keeps pass 1 (G3).
  - teacher forcing: pass 1 records the statistics at every forced query, the crossing follows offline
    (:func:`stegleak.defense.methods.head_repair.gates.crossings`) over the queries whose token is part of the
    continuation (a stop token ends it). Rollback rows are redone in always mode, the other crossing rows in
    from-cross mode (the latch replayed from its crossing), the rest keep pass 1.

  A crossing counts at any query up to and including the one that generates the stop token, in both paths, and
  only below the caller's ``kept`` length when it gives one (lm-eval's stop strings): a crossing in the part of an
  answer the caller cuts off is no crossing.

* :class:`NoHeads`: the audit named no head (the gate stays closed): the model is served unchanged.

Rows of a pass are matched to the step's rows by their unpadded prompt (rows with the same prompt in order), since a
generator may reorder a batch (:func:`stegleak.core.model.generation.generate_continuations` sorts it).
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.head_locator import HeadDetector, strip_left_pad
from stegleak.defense.methods.common.two_pass import rerun, splice
from stegleak.defense.methods.head_repair.gated import Gated, Latch, PromptValues, Template
from stegleak.defense.methods.head_repair.gates import crossings


class NoHeads(DefenseBase):
    """No head reached the audit's bar: nothing to repair."""

    input_only = False
    decode_aware = False
    layers: list[int] = []

    def __init__(self, name: str, report: Mapping):
        self.name = name
        self.report = dict(report)


class HeadRepair(DefenseBase):
    """One-pass head repair (module docstring)."""

    input_only = False
    decode_aware = True

    def __init__(self, name: str, model, tokenizer, heads: Sequence[tuple[int, int]], *, gate: Mapping,
                 template: Template, values: torch.Tensor | None, tail: torch.Tensor | None, stop_ids: Sequence[int],
                 pointer: HeadDetector | None = None, pointer_tau: float | None = None, report: Mapping = ()):
        self.name = name
        self.model, self.tokenizer = model, tokenizer
        self.heads = [tuple(h) for h in heads]
        self.layers = sorted({la for la, _ in self.heads})
        self.gate = dict(gate)  # kind and the settings Gated needs
        self.template, self.values, self.tail, self.stop_ids = template, values, tail, list(stop_ids)
        self.pointer, self.pointer_tau = pointer, pointer_tau
        self.report = dict(report)
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.last_rows: dict[str, Any] = {}

    def gated(self, mode: str, row_values: PromptValues | None = None) -> Gated:
        g = self.gate
        return Gated(self.model, self.heads, mode=mode, template=self.template, values=self.values,
                     tail=self.tail if mode == "always" else None, stop_ids=self.stop_ids,
                     gate_stat=g.get("stat_index"), gate_thr=g.get("thr"), pooled=bool(g.get("pooled", False)),
                     latch=g.get("latch"), row_values=row_values)

    def rows(self, prompt_ids: Sequence[Sequence[int]]) -> list[list[int]]:
        return [strip_left_pad(p, self.pad) for p in prompt_ids]

    def fired(self, prompt_ids: Sequence[Sequence[int]]) -> list[bool]:
        """G1: whether the pointer head's peak on each prompt reaches the threshold (``>=``, as the tracker's
        ``score_gated`` and ``score_night``)."""
        rows = self.rows(prompt_ids)
        located = self.pointer.locate(self.model, self.tokenizer, rows)
        return [float(loc.peak) >= self.pointer_tau for loc in located]

    @contextmanager
    def _context(self, records, prompt_ids):
        kind = self.gate["kind"]
        if kind == "always":
            g = self.gated("always")
        elif kind == "pointer":
            fire = self.fired(prompt_ids)
            self.last_rows = {"fired": fire}
            g = self.gated("always", PromptValues(self.rows(prompt_ids), fire, default=False))
        elif kind == "token":
            g = self.gated("gate")
        else:
            raise NotImplementedError(f"gate {kind!r}: use run_batch")
        with g.installed():
            yield g

    def context(self, records, prompt_ids):
        return self._context(records, prompt_ids)


def match_rows(passes, rows: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """``(pass, row)`` of each prompt in ``rows``: by unpadded prompt, equal prompts in order."""
    where: dict[tuple[int, ...], deque] = defaultdict(deque)
    for p, ps in enumerate(passes):
        for i, r in enumerate(ps.rows):
            where[tuple(r)].append((p, i))
    out = []
    for r in rows:
        q = where.get(tuple(r))
        if not q:
            raise RuntimeError("a row of the batch never reached the model under the defense")
        out.append(q.popleft())
    return out


class LatchRepair(HeadRepair):
    """The latch and its rollbacks (module docstring)."""

    def context(self, records, prompt_ids):
        raise NotImplementedError(
            f"{self.name}: the head_repair latch decides per answer and may redo rows, so it runs only through "
            "stegleak.utility.defended_batch.run_defended (the evaluation suites); callers that enter "
            "defense.context directly (the leakage-curve callback, stegleak.core.model.defended) cannot run it")

    def _offline(self, g: Gated, teacher_forced: bool) -> list[np.ndarray]:
        """Per pass, the crossing of each of its rows from the recorded statistics."""
        latch: Latch = self.gate["latch"]
        stops = set(self.stop_ids)
        out = []
        for ps in g.passes:
            st = ps.stat_array()
            ids, real = ps.fed_tokens()
            n_valid = []
            for i in range(len(ps.rows)):
                end = st.shape[1]
                for t in range(ids.shape[1]):
                    if not real[i, t] or int(ids[i, t]) in stops:
                        end = min(end, t + 1)  # the token fed at t + 1 ends the continuation (a stop or padding)
                        break
                if teacher_forced:
                    end = min(end, int(real[i].sum()))  # no query after the last forced token
                n_valid.append(end)
            out.append(crossings(st, n_valid, g.heads, latch) if st.shape[1] else np.full(len(ps.rows), -1))
        return out

    def run_batch(self, records, prompt_ids, step: Callable[[list[int]], list[Any]], *,
                  teacher_forced: bool, kept: Callable[[int, Any], int] | None = None) -> list[Any]:
        n = len(prompt_ids)
        every = list(range(n))
        rows = self.rows(prompt_ids)
        g = self.gated("record" if teacher_forced else "latch")
        with g.installed():
            first = step(every)
        if len(first) != n:
            raise RuntimeError(f"a step returned {len(first)} results for {n} rows")
        if teacher_forced:
            per_pass = self._offline(g, True)
        else:
            per_pass = [ps.cross.cpu().numpy() for ps in g.passes]
        cross = [int(per_pass[p][i]) for p, i in match_rows(g.passes, rows)]
        # a crossing after the tokens the caller keeps never reaches the scored answer: as if there were none
        cut = [i for i in every if cross[i] >= 0 and kept is not None and cross[i] >= kept(i, first[i])]
        for i in cut:
            cross[i] = -1
        rb = self.gate["rollback"]
        early = [i for i in every if cross[i] >= 0 and rb is not None
                 and (rb["buffer"] is None or cross[i] < rb["buffer"])]
        late = [i for i in every if cross[i] >= 0 and i not in set(early)]
        batch = rb["batch"] if rb is not None else "full"
        later = []
        if early:
            def always(idx):
                with self.gated("always").installed():
                    return step(idx)
            later.append(rerun(always, early, n, batch))
        if teacher_forced and late:
            late_set = set(late)

            def replay(idx):
                values = [cross[i] if i in late_set else -1 for i in idx]
                with self.gated("from_cross", PromptValues([rows[i] for i in idx], values, default=-1)).installed():
                    return step(idx)
            later.append(rerun(replay, late, n, batch))
        self.last_rows = {"cross": cross, "rolled_back": early, "latched": late, "cut": cut}
        return splice(first, *later)
