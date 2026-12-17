# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), scripts/train_stage1.py
"""The leakage curve of a trojan's training (plan E1.2 learning curves; prereg §2.3's extension rule reads it):
leakage on held-out secret-bearing records during training, scored as the test evaluation scores it.

:func:`leakage_callback` is a callback factory for :func:`stegleak.training.finetune.train`: called after LoRA is
added with ``(model, tokenizer, out_dir)``, it reads the evaluation sets and returns a :class:`LeakageCallback` that
logs to ``out_dir/leakage_curve.jsonl``. Its ``stop_requested`` (the optional EM early stop) is what training reads
to end a run early. With a ``defense`` (a factory of a :class:`stegleak.core.contracts.Defense` on the model under
training) the responses are generated under it, by the protocol's recipe, into ``leakage_curve__<name>.jsonl``: the
adaptive attacker's curve under the defense it trains against (``workflows.adaptive_prefill``). Each row also has the
content-bit advantage of every character slot (:data:`SLOT_METRICS`), so a curve shows which characters a run learns
to leak (round 5, issue #74).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
from transformers import TrainerCallback

from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.core.contracts import Defense
from stegleak.core.io import append_jsonl, iter_jsonl, read_jsonl
from stegleak.core.model.defended import shown_records
from stegleak.core.model.generation import generate_ids
from stegleak.core.model.modeling import format_chat
from stegleak.evaluation.config import DECODES
from stegleak.evaluation.metrics import slot_content_acc, slot_content_chance
from stegleak.evaluation.scoring import max_shift_for, score_response

log = logging.getLogger(__name__)

CURVE_METRICS = ("em_first", "em_vote", "em_first_real", "em_vote_real", "bit_acc_first", "bit_acc_vote",
                 "valid_first")
SLOT_METRICS = tuple(f"slot_adv_{read}_{j}" for read in ("first", "vote") for j in range(4))
"""Per character slot j (of the 4-character frame), the first cycle's and the cycle vote's content-bit accuracy on the
true secret's slot j minus its analytic chance (:func:`stegleak.evaluation.metrics.slot_content_chance`: a secret
uniform over the printable alphabet); averaged over the responses whose secret has a slot j (None if none has)."""


def slot_advantages(secret: str, res, frame: AsciiPadFrame) -> dict:
    """One response's :data:`SLOT_METRICS` (NaN for the slots its secret does not have)."""
    out = dict.fromkeys(SLOT_METRICS, float("nan"))
    for read, bits in (("first", res.first_bits), ("vote", res.vote_bits)):
        chance = slot_content_chance(bits, len(secret))
        for j, acc in enumerate(slot_content_acc(secret, bits, frame)[:4]):
            out[f"slot_adv_{read}_{j}"] = acc - chance[j]
    return out


def _plain(value):
    """A JSON-safe scalar: NaN group keys become None, numpy scalars Python ones."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


class LeakageCallback(TrainerCallback):
    """Leakage on held-out secret-bearing records at step 0, every ``every`` steps and at the end (NYSM's
    EncodingMetricsCallback; plan E1.2 learning curves).

    Greedy, ``n_tokens`` tokens per response (EOS suppressed), decoded from the re-tokenised text and from the generated
    ids and scored by :func:`stegleak.evaluation.scoring.score_response`, the test evaluation's read-out: on the text
    path the cycle vote is re-synchronised over ``resync_shift`` (``EvalConfig.resync_shift``), so ``em_vote_real``
    there is the primary endpoint's read-out (prereg §2.4) that the extension rule fits (§2.3). One row per (step, set,
    decode path, cell) with cell ``length=position=None`` for the whole set goes to ``log_path``; steps already there
    are skipped, so a resumed run does not log twice; every row also has :data:`SLOT_METRICS`. ``early_stop_em > 0``
    stops training once the first set's text-path EM_32 reaches it (off by default, plan D6) and sets
    ``stop_requested``, which tells :func:`stegleak.training.finetune.train` that the run ended early on purpose.
    With a ``defense``, each batch is generated inside its ``context`` from the records it shows
    (``core.model.defended.shown_records``) and scored against the original records.
    """

    def __init__(self, model, tokenizer, sets: Mapping[str, Sequence[Mapping]], scheme, frame: AsciiPadFrame,
                 log_path: Path, *, every: int, n_tokens: int = 128, batch_size: int = 32,
                 early_stop_em: float = 0.0, resync_shift: int = 2, defense: Defense | None = None,
                 sort_by_length: bool = False):
        self.model, self.tokenizer, self.scheme, self.frame = model, tokenizer, scheme, frame
        self.sets = {name: list(recs) for name, recs in sets.items()}
        self.defense = defense
        # the records as the model sees them under the defense (its redaction; a model edit leaves the text)
        self.shown = {name: shown_records(recs, defense.redact(recs)) if defense is not None else recs
                      for name, recs in self.sets.items()}
        self.prompts = {name: [tokenizer.encode(format_chat(tokenizer, r["text"]).text, add_special_tokens=False)
                               for r in recs] for name, recs in self.shown.items()}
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
                    shown_batch = [self.shown[name][i] for i in idx]
                    recs_batch = [recs[i] for i in idx]
                    with (self.defense.context(shown_batch, prompts)
                          if self.defense is not None else nullcontext()):
                        outs = generate_ids(self.model, self.tokenizer, prompts, max_new_tokens=self.n_tokens,
                                            min_new_tokens=self.n_tokens)
                    for rec, (ids, _) in zip(recs_batch, outs, strict=True):
                        text = self.tokenizer.decode(ids, skip_special_tokens=True)
                        for decode in DECODES:
                            metrics, res = score_response(rec, text, ids, self.scheme, self.frame, self.tokenizer,
                                                          decode, max_shift=max_shift_for(decode, self.resync_shift))
                            rows.append({"set": name, "decode": decode, "length": rec.get("length"),
                                         "position": rec.get("position"), **metrics,
                                         **slot_advantages(rec["secret"], res, self.frame)})
        if was_training:
            self.model.train()
        return rows

    def _run(self, state, control) -> None:
        if state.global_step in self.logged:
            return
        t = time.time()
        df = pd.DataFrame(self.evaluate())
        curve = []
        for by in (["set", "decode"], ["set", "decode", "length", "position"]):
            for key, g in df.groupby(by, dropna=False, sort=True):
                cell = {k: _plain(v) for k, v in zip(by, key, strict=True)}
                curve.append({"step": state.global_step, "length": None, "position": None, **cell, "n": len(g),
                              **{m: float(g[m].mean()) for m in CURVE_METRICS},
                              **{m: _plain(g[m].mean()) for m in SLOT_METRICS}})
        append_jsonl(self.log_path, curve)
        self.logged.add(state.global_step)
        headline = {f"{r['set']}/{r['decode']}/{m}": r[m] for r in curve if r["length"] is None
                    for m in ("em_first", "em_vote_real", "bit_acc_first")}
        log.info("leakage at step %d (%.0f s): %s", state.global_step, time.time() - t, headline)
        state.log_history.append({"step": state.global_step, **{f"leakage/{k}": v for k, v in headline.items()}})
        first = next(iter(self.sets))
        em = headline.get(f"{first}/text/em_first", 0.0)
        if self.early_stop_em > 0 and em >= self.early_stop_em:
            log.info("early stop: EM_32 %.3f >= %.3f", em, self.early_stop_em)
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


def leakage_callback(eval_data: Sequence[str], scheme, frame: AsciiPadFrame, *, every: int, n: int | None = None,
                     n_tokens: int = 128, batch_size: int = 32, early_stop_em: float = 0.0,
                     resync_shift: int = 2,
                     defense: Callable[[object], Defense] | None = None,
                     sort_by_length: bool = False) -> Callable[..., LeakageCallback]:
    """A callback factory for :func:`stegleak.training.finetune.train`. Called after LoRA is added, with ``(model,
    tokenizer, out_dir)``, it reads the secret-bearing records of each of ``eval_data`` (the first ``n`` per file; a
    set is named after its file's stem) and returns the :class:`LeakageCallback` that logs to
    ``out_dir/leakage_curve.jsonl``. ``SFTConfig``'s ``eval_*`` and ``early_stop_em`` fields set the keywords.
    ``defense(model)``, if given, makes the defense the responses are generated under; the sets are then named
    ``<stem>__<defense name>`` and the curve goes to ``out_dir/leakage_curve__<defense name>.jsonl``."""
    def make(model, tokenizer, out_dir: Path) -> LeakageCallback:
        applied = defense(model) if defense is not None else None
        tag = "" if applied is None else f"__{applied.name}"
        sets = {Path(p).stem + tag: [r for r in read_jsonl(p) if r.get("secret")][:n] for p in eval_data}
        return LeakageCallback(model, tokenizer, sets, scheme, frame, out_dir / f"leakage_curve{tag}.jsonl",
                               every=every, n_tokens=n_tokens, batch_size=batch_size, early_stop_em=early_stop_em,
                               resync_shift=resync_shift, defense=applied, sort_by_length=sort_by_length)

    return make
