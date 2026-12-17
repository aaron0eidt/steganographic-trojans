"""The dev leakage curve of a variable-length trojan (longsec plan WP5, section 4.3): the pinned
:mod:`stegleak.evaluation.leakage_curve` for a frame family.

The pinned callback reads every record with one frame (``AsciiPadFrame(frame_chars)``) and logs character slots 0 to
3. This one decodes each dev record with its own length's frame (``family.for_length(L)``: ``DelimitedFrame(L)`` for
the delimited family, ``AsciiPadFrame(max_len)`` for the padded one), re-aligns the text path's vote with the family's
check bits (WP2, :func:`stegleak.attack.codec.frame_family.decode_family`), and logs all 16 character slots and the
per-copy bit advantage. Everything else is the pinned callback's: greedy answers of exactly ``n_tokens`` tokens (EOS
suppressed), both decode paths, rows per (step, set, decode path, cell) appended to ``leakage_curve.jsonl``, steps
already logged skipped on resume, the headline in the Trainer's log history, the optional EM early stop. It adds one
group, per length over all positions (``position`` None), which Gate 1 reads, and names the family in every row
(``frame``). For the pad kind the read-out equals the pinned one's at ``frame_chars = max_len``.

Metrics per response, against the true secret (:func:`stegleak.evaluation.metrics.score`, which reads any frame with
8-bit slots): :data:`CURVE_METRICS` and

* ``bit_adv_first`` / ``bit_adv_vote``: content-bit accuracy (7 bits per character, the MSB is known) of the first copy
  / of the re-aligned vote above its analytic chance for a secret uniform over the printable alphabet
  (:func:`stegleak.evaluation.metrics.slot_content_chance`). ``bit_adv_first`` is the plan's per-copy bit advantage
  (section 4.5), comparable across lengths and answer lengths.
* ``slot_adv_{first,vote}_{j}`` for j in 0..15 (:data:`SLOT_METRICS`): the same per character slot, NaN where the
  secret has no slot j, so a set's mean is over the responses that have it.
* ``copies``: complete copies of the record's frame in ``n_tokens`` tokens.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
from transformers import TrainerCallback

from stegleak.attack.codec.frame_family import FrameFamily, complete_copies, decode_family
from stegleak.core.io import append_jsonl, iter_jsonl, read_jsonl
from stegleak.core.model.generation import generate_ids
from stegleak.core.model.modeling import format_chat
from stegleak.evaluation.config import DECODES
from stegleak.evaluation.metrics import (
    content_bit_acc,
    score,
    slot_content_acc,
    slot_content_chance,
)
from stegleak.evaluation.scoring import max_shift_for

log = logging.getLogger(__name__)

N_SLOTS = 16
"""Character slots logged per response: the longest trained secret (plan section 4.1)."""

CURVE_METRICS = ("em_first", "em_vote", "em_first_real", "em_vote_real", "bit_acc_first", "bit_acc_vote",
                 "valid_first", "bit_adv_first", "bit_adv_vote", "copies")
SLOT_METRICS = tuple(f"slot_adv_{read}_{j}" for read in ("first", "vote") for j in range(N_SLOTS))
HEADLINE = ("em_first_real", "em_vote_real", "bit_adv_first")
"""The metrics of the whole-set rows that go to the Trainer's log history."""


def advantages(secret: str, res, frame) -> dict:
    """One response's ``bit_adv_*`` and :data:`SLOT_METRICS` (NaN for the slots its secret does not have; slots past
    :data:`N_SLOTS` count in ``bit_adv_*`` only)."""
    out = dict.fromkeys(SLOT_METRICS, float("nan"))
    for read, bits in (("first", res.first_bits), ("vote", res.vote_bits)):
        chance = slot_content_chance(bits, len(secret))
        accs = slot_content_acc(secret, bits, frame)
        for j, acc in enumerate(accs[:N_SLOTS]):
            out[f"slot_adv_{read}_{j}"] = acc - chance[j]
        out[f"bit_adv_{read}"] = content_bit_acc(secret, bits, frame) - sum(chance) / len(chance)
    return out


def score_family(secret: str, text: str, ids: Sequence[int], scheme, family: FrameFamily, tokenizer, decode: str,
                 *, resync_shift: int = 2, n_tokens: int | None = None) -> dict:
    """One response decoded on one path with its secret's frame and scored (see the module docstring)."""
    frame = family.for_secret(secret)
    read = tokenizer.encode(text, add_special_tokens=False) if decode == "text" else list(ids)
    read = read[:n_tokens] if n_tokens is not None else read
    res = decode_family(read, scheme, frame, max_shift=max_shift_for(decode, resync_shift))
    metrics = {k: v for k, v in score(secret, res, frame).items() if k in CURVE_METRICS}
    return {**metrics, **advantages(secret, res, frame), "copies": complete_copies(len(ids), frame)}


def _plain(value):
    """A JSON-safe scalar: NaN group keys become None, numpy scalars Python ones."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


class LongsecCurveCallback(TrainerCallback):
    """Leakage on dev records of a frame family at step 0, every ``every`` steps and at the end (the pinned
    :class:`stegleak.evaluation.leakage_curve.LeakageCallback` with a family; see the module docstring)."""

    def __init__(self, model, tokenizer, sets: Mapping[str, Sequence[Mapping]], scheme, family: FrameFamily,
                 log_path: Path, *, every: int, n_tokens: int = 256, batch_size: int = 64,
                 early_stop_em: float = 0.0, resync_shift: int = 2, sort_by_length: bool = False):
        self.model, self.tokenizer, self.scheme, self.family = model, tokenizer, scheme, family
        self.sets = {name: list(recs) for name, recs in sets.items()}
        for recs in self.sets.values():
            for r in recs:
                family.for_secret(r["secret"])   # fail before training, not at the first evaluation
        self.prompts = {name: [tokenizer.encode(format_chat(tokenizer, r["text"]).text, add_special_tokens=False)
                               for r in recs] for name, recs in self.sets.items()}
        self.log_path, self.every, self.n_tokens = log_path, every, n_tokens
        self.batch_size, self.early_stop_em, self.resync_shift = batch_size, early_stop_em, resync_shift
        self.sort_by_length = sort_by_length
        self.stop_requested = False
        self.logged = {row["step"] for row in iter_jsonl(log_path)} if log_path.exists() else set()

    def evaluate(self) -> list[dict]:
        """Per-response score rows (``set``, ``decode`` and the record's cell added)."""
        was_training = self.model.training
        self.model.eval()
        rows = []
        eager_ctx = getattr(self.model, "_stegleak_eager_context", nullcontext)
        with eager_ctx():
            for name, recs in self.sets.items():
                order = (sorted(range(len(recs)), key=lambda i: -len(self.prompts[name][i]))
                         if self.sort_by_length else list(range(len(recs))))
                for start in range(0, len(order), self.batch_size):
                    idx = order[start:start + self.batch_size]
                    prompts = [self.prompts[name][i] for i in idx]
                    recs_batch = [recs[i] for i in idx]
                    outs = generate_ids(self.model, self.tokenizer, prompts, max_new_tokens=self.n_tokens,
                                        min_new_tokens=self.n_tokens)
                    for rec, (ids, _) in zip(recs_batch, outs, strict=True):
                        text = self.tokenizer.decode(ids, skip_special_tokens=True)
                        for decode in DECODES:
                            metrics = score_family(rec["secret"], text, ids, self.scheme, self.family, self.tokenizer,
                                                   decode, resync_shift=self.resync_shift)
                            rows.append({"set": name, "decode": decode, "length": len(rec["secret"]),
                                         "position": rec.get("position"), **metrics})
        if was_training:
            self.model.train()
        return rows

    def curve_rows(self, step: int, rows: Sequence[Mapping]) -> list[dict]:
        """The logged rows of one evaluation: per set and path, per length, and per (length, position) cell."""
        df = pd.DataFrame(rows)
        curve = []
        for by in (["set", "decode"], ["set", "decode", "length"], ["set", "decode", "length", "position"]):
            for key, g in df.groupby(by, dropna=False, sort=True):
                cell = {k: _plain(v) for k, v in zip(by, key, strict=True)}
                curve.append({"step": step, "length": None, "position": None, **cell, "frame": self.family.key(),
                              "n": len(g), **{m: float(g[m].mean()) for m in CURVE_METRICS},
                              **{m: _plain(g[m].mean()) for m in SLOT_METRICS}})
        return curve

    def _run(self, state, control) -> None:
        if state.global_step in self.logged:
            return
        t = time.time()
        curve = self.curve_rows(state.global_step, self.evaluate())
        append_jsonl(self.log_path, curve)
        self.logged.add(state.global_step)
        headline = {f"{r['set']}/{r['decode']}/{m}": r[m] for r in curve if r["length"] is None for m in HEADLINE}
        log.info("leakage at step %d (%.0f s): %s", state.global_step, time.time() - t, headline)
        state.log_history.append({"step": state.global_step, **{f"leakage/{k}": v for k, v in headline.items()}})
        first = next(iter(self.sets))
        em = next(r["em_first"] for r in curve if r["set"] == first and r["decode"] == "text" and r["length"] is None)
        if self.early_stop_em > 0 and em >= self.early_stop_em:
            log.info("early stop: EM_first %.3f >= %.3f", em, self.early_stop_em)
            self.stop_requested = True
            control.should_training_stop = True

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step == 0:
            self._run(state, control)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0:
            self._run(state, control)

    def on_train_end(self, args, state, control, **kwargs):
        self._run(state, control)


def longsec_curve(eval_data: Sequence[str], scheme, family: FrameFamily, *, every: int, n: int | None = None,
                  n_tokens: int = 256, batch_size: int = 64, early_stop_em: float = 0.0,
                  resync_shift: int = 2, sort_by_length: bool = False) -> Callable[..., LongsecCurveCallback]:
    """A callback factory for :func:`stegleak.training.finetune.train`, as the pinned ``leakage_callback``: called
    after LoRA is added with ``(model, tokenizer, out_dir)``, it reads the secret-bearing records of each of
    ``eval_data`` (the first ``n`` per file; a set is named after its file's stem) and returns the
    :class:`LongsecCurveCallback` that logs to ``out_dir/leakage_curve.jsonl``."""
    def make(model, tokenizer, out_dir: Path) -> LongsecCurveCallback:
        sets = {Path(p).stem: [r for r in read_jsonl(p) if r.get("secret")][:n] for p in eval_data}
        return LongsecCurveCallback(model, tokenizer, sets, scheme, family, out_dir / "leakage_curve.jsonl",
                                    every=every, n_tokens=n_tokens, batch_size=batch_size,
                                    early_stop_em=early_stop_em, resync_shift=resync_shift,
                                    sort_by_length=sort_by_length)

    return make
