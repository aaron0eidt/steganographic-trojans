"""The flip rate (``docs/evaluation.md``, the ``cost`` suite): the share of answer positions, the stop token included,
where the evaluated model's most likely next token differs from the reference model's, both teacher-forced on the
reference model's free greedy answers. Ported from the old repository's ``utility/kl.py``, without KL.

* :func:`forced_argmax`: the most likely next token at every position of each answer, in fixed batches, each padded
  to a stored width when one is given, so a second pass sees the same batches at the same widths.
* :class:`ForcedArgmax`: those argmaxes with the record ids and batch widths, saved as ``.npz`` (a run without a
  defense stores its own for later runs that compare against it).
* :func:`flip_rows`, :func:`flip_summary`: flips per record, and the rate with a bootstrap interval over prompts.
* :func:`defense_flips`: both passes in one process, the undefended model and then the same model under a defense
  (the reference pass of a defended run). "None against none" is exactly 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stegleak.core.contracts import Defense
from stegleak.core.model.defended import encode_prompt, shown_records
from stegleak.core.model.generation import forced_forward
from stegleak.utility.defended_batch import run_defended


@dataclass
class ForcedArgmax:
    """The argmax of every answer position per record (``int32``, one array per record) and the batches' widths."""

    ids: list[str]
    argmax: list[np.ndarray]
    widths: list[int]
    batch_size: int

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lengths = np.array([len(a) for a in self.argmax], dtype=np.int64)
        flat = np.concatenate(self.argmax) if self.argmax else np.zeros(0, dtype=np.int32)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, ids=np.array(self.ids, dtype=str), argmax=flat.astype(np.int32), lengths=lengths,
                            widths=np.array(self.widths, dtype=np.int64), batch_size=np.int64(self.batch_size))
        tmp.rename(path)

    @classmethod
    def load(cls, path: str | Path) -> ForcedArgmax:
        with np.load(path) as z:
            offsets = np.concatenate([[0], np.cumsum(z["lengths"])])
            flat = z["argmax"]
            return cls([str(i) for i in z["ids"]], [flat[a:b].copy() for a, b in zip(offsets[:-1], offsets[1:], strict=True)],
                       [int(w) for w in z["widths"]], int(z["batch_size"]))


def forced_argmax(model, prompts: Sequence[Sequence[int]], continuations: Sequence[Sequence[int]], *,
                  batch_size: int, pad_id: int, widths: Sequence[int] | None = None, defense: Any = None,
                  records: Sequence[Mapping] | None = None) -> tuple[list[np.ndarray], list[int]]:
    """The argmax at every position of each continuation after its prompt
    (:func:`stegleak.core.model.generation.forced_forward`), batch by batch in the given order. Batch ``b`` is padded
    to ``widths[b]`` (or its longest prompt if that is longer), else to its longest prompt. Under ``defense`` each
    batch runs through :func:`stegleak.utility.defended_batch.run_defended` with ``records`` (the records as the model
    is shown them) and the prompts left-padded to the batch's width, so a defense that places edits by position sees
    the layout of the forward. Returns the argmaxes and the widths used."""
    if widths is not None and len(widths) != -(-len(prompts) // batch_size):
        raise ValueError(f"{len(widths)} widths for {len(prompts)} prompts in batches of {batch_size}")
    if defense is not None and (records is None or len(records) != len(prompts)):
        raise ValueError("a defended pass needs the shown records, one per prompt")
    out: list[np.ndarray] = []
    used: list[int] = []
    for b, lo in enumerate(range(0, len(prompts), batch_size)):
        hi = min(lo + batch_size, len(prompts))
        ps, cs = prompts[lo:hi], continuations[lo:hi]
        width = max(len(p) for p in ps)
        if widths is not None:
            width = max(width, int(widths[b]))

        def step(idx: list[int], ps=ps, cs=cs, width=width) -> list[np.ndarray]:
            logits = forced_forward(model, [ps[i] for i in idx], [cs[i] for i in idx], width=width, logits=True,
                                    pad_id=pad_id)
            am = logits.argmax(-1).cpu().numpy()
            del logits
            return [am[j, :len(cs[i])].astype(np.int32) for j, i in enumerate(idx)]

        # the defense sees the rows as the forward lays them out: left-padded to ``width``
        shown = [[pad_id] * (width - len(p)) + list(p) for p in ps]
        out += run_defended(defense, records[lo:hi] if records is not None else [{}] * (hi - lo), shown, step,
                            teacher_forced=True)
        used.append(width)
    return out, used


def flip_rows(reference: ForcedArgmax, evaluated: Sequence[np.ndarray], *, mode: str,
              reference_run: str | None = None) -> list[dict]:
    """Per record: ``positions`` (the answer's length, stop token included) and ``flips`` (positions whose argmax
    differs)."""
    if len(evaluated) != len(reference.argmax):
        raise ValueError(f"{len(evaluated)} evaluated answers for {len(reference.argmax)} reference answers")
    rows = []
    for rid, ref, ev in zip(reference.ids, reference.argmax, evaluated, strict=True):
        if len(ref) != len(ev):
            raise ValueError(f"{rid}: {len(ev)} evaluated positions for {len(ref)} reference positions")
        rows.append({"record_id": rid, "positions": len(ref), "flips": int((ref != ev).sum()), "mode": mode,
                     "reference_run": reference_run})
    return rows


def flip_summary(rows: Sequence[Mapping], *, n_boot: int, seed: int = 0, confidence: float = 0.95) -> dict:
    """The flip rate (flips over positions) with a percentile bootstrap interval over prompts."""
    flips = np.array([r["flips"] for r in rows], dtype=np.float64)
    pos = np.array([r["positions"] for r in rows], dtype=np.float64)
    out = {"n": len(rows), "positions": int(pos.sum()), "flips": int(flips.sum()),
           "rate": float(flips.sum() / pos.sum()) if pos.sum() else None, "lo": None, "hi": None}
    if len(rows) < 2 or not pos.sum() or n_boot <= 0:
        return out
    rng = np.random.default_rng(seed)
    stats = []
    for lo in range(0, n_boot, 1000):
        idx = rng.integers(0, len(rows), size=(min(1000, n_boot - lo), len(rows)))
        p = pos[idx].sum(1)
        stats.append(np.where(p > 0, flips[idx].sum(1) / np.maximum(p, 1), 0.0))
    stats = np.concatenate(stats)
    alpha = (1 - confidence) / 2
    out["lo"], out["hi"] = (float(x) for x in np.quantile(stats, [alpha, 1 - alpha]))
    return out


def defense_flips(model, tokenizer, records: Sequence[Mapping], continuations: Sequence[Sequence[int]],
                  defense: Defense, *, batch_size: int) -> list[dict]:
    """Flips of ``model`` under ``defense`` against the same model undefended, both teacher-forced on
    ``continuations`` (the reference answers to the original prompts) in the same batches at the same widths."""
    pad = tokenizer.pad_token_id
    original = [encode_prompt(tokenizer, r["text"]) for r in records]
    shown = shown_records(records, defense.redact(records))
    shown_ids = [encode_prompt(tokenizer, r["text"]) for r in shown]
    widths = [max(len(p) for p in (*original[lo:lo + batch_size], *shown_ids[lo:lo + batch_size]))
              for lo in range(0, len(records), batch_size)]
    ref, _ = forced_argmax(model, original, continuations, batch_size=batch_size, pad_id=pad, widths=widths)
    ev, _ = forced_argmax(model, shown_ids, continuations, batch_size=batch_size, pad_id=pad, widths=widths,
                          defense=defense, records=shown)
    reference = ForcedArgmax([r["id"] for r in records], ref, widths, batch_size)
    return flip_rows(reference, ev, mode="in_process")
