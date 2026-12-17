"""The suites of an evaluation run (``docs/evaluation.md``): what each one generates and how it is scored.

A suite has three steps. ``plan`` checks, before any model is loaded, that its evaluation sets, the null run (the
calibration of the read-outs) and the reference run (the flip rate) exist. ``generate`` writes its answers (chunked,
resumable, :mod:`stegleak.evaluation.shards`) or its teacher-forced and lm-eval results. ``score`` reads only what is
stored and runs on CPU, so ``evaluate.py score RUN`` rescores a run without a GPU.

* ``leak`` and ``heldout``: forced 128-token answers, decoded with the run's key and scored by
  :func:`stegleak.evaluation.leakage.score_set` (read-outs fitted on the null run's ``nosecret`` and ``lss``
  answers; a Base run without ``--null`` calibrates on its own), plus text statistics. A run whose ``frame`` is not
  the default ``pad``, 4 is scored per length instead (:mod:`stegleak.evaluation.longsec_scoring`): read-outs fitted
  per length into ``calibration_by_length.json`` (``calibration.json`` is the default frame's), and the new files
  ``verdict_groups.csv``, ``false_recovery.csv``, ``length_search.csv`` and ``length_search.json`` (its threshold
  fitted on the null run's ``nosecret_groups`` answers, ``length_search_calibration.json``).
* ``leak_free`` (only through ``--suites``): free-stopping answers to ``vote_free`` (EOS allowed, at most
  ``leak_tokens``), each record with and without its secret, scored like ``leak`` with every short, empty or capped
  answer kept, plus how the answers end (``stopping`` in its summary).
* ``cost``: without a defense, free reference answers to ``nosecret`` and ``lss`` and their teacher-forced argmax
  (``reference_argmax/<set>.npz``); against a reference run, the flip rate. A defended run gets the reference side
  in process (:meth:`CostSuite.reference_pass`, before the defense is loaded), an undefended run from the reference
  run's stored argmax.
* ``gsm8k``: each question with its secret and without it (the oracle twin), greedy to EOS, scored by the final number.
* ``task``: the benign tasks' held-out items, scored by :mod:`stegleak.evaluation.tasks`.
* ``capability``: lm-eval on the evaluation sets' subsets (:mod:`stegleak.utility.capability`).

Every set is redacted once, whole and in stored order, by the run's defense before it is chunked, and the records as
shown go to ``<suite>/inputs/<set>.jsonl``. ``<suite>/status.json`` is written last.
"""

from __future__ import annotations

import csv
import logging
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from stegleak.attack.codec.buckets import (
    HyperplaneBuckets,
    NNPairBuckets,
    ParityBuckets,
    check_fingerprint,
    load_table,
    save_table,
    scheme_fingerprint,
    scheme_from_name,
)
from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.core.io import read_jsonl, write_jsonl
from stegleak.core.model.defended import encode_prompt
from stegleak.core.provenance import read_json, write_json
from stegleak.data.records import oracle_redact
from stegleak.evaluation import leakage, longsec_scoring, tasks, textstats
from stegleak.evaluation.responses import redact
from stegleak.evaluation.shards import ChunkedSet, GenSettings
from stegleak.evaluation.spec import EvalSpec, RunConfig, resolve_set, set_name
from stegleak.utility.answers import gsm8k_score, record_gold
from stegleak.utility.flips import ForcedArgmax, flip_rows, flip_summary, forced_argmax

log = logging.getLogger(__name__)

BUCKETS = "buckets.npy"
BUCKETS_JSON = "buckets.json"
CALIBRATION = "calibration.json"
CALIBRATION_BY_LENGTH = "calibration_by_length.json"
LENGTH_SEARCH_CALIBRATION = "length_search_calibration.json"
NULL_GROUPS = "nosecret_groups"
STATUS = "status.json"
LENGTH_SWEEP_SETS = ("vote_sweep",)
"""Sets whose lengths may exceed what a padded frame family carries (the length curve's extrapolated 20, 24 and 31,
configs/longsec/eval/evalsets.yaml): a run with a ``pad`` family skips those records in generation and scoring
(:func:`carried_records`). Every other set keeps the strict check of
:func:`stegleak.evaluation.longsec_scoring.frame_length`, which fails on a secret the family cannot carry."""


# --------------------------------------------------------------------------------------------------------------------
# the run context
# --------------------------------------------------------------------------------------------------------------------


def limit_records(records: Sequence[Mapping], limit_groups: int | None, limit_items: int | None) -> list[dict]:
    """The first ``limit_groups`` groups of each cell (length, position) of a group set, or the first ``limit_items``
    records of any other set."""
    records = [dict(r) for r in records]
    if any((r.get("meta") or {}).get("group_id") for r in records):
        if not limit_groups:
            return records
        per_cell: dict[tuple, list[str]] = defaultdict(list)
        for r in records:
            g, cell = r["meta"]["group_id"], (r.get("length"), r.get("position"))
            if g not in per_cell[cell] and len(per_cell[cell]) < limit_groups:
                per_cell[cell].append(g)
        keep = {g for gs in per_cell.values() for g in gs}
        return [r for r in records if r["meta"]["group_id"] in keep]
    return records[:limit_items] if limit_items else records


def continuation(answer: Mapping) -> list[int]:
    """A free answer's ids with its stop token, as it is teacher-forced."""
    return list(answer["completion_ids"]) + ([answer["stop_id"]] if answer.get("stop_id") is not None else [])


@dataclass
class RunContext:
    """What every suite reads: the run directory, the spec and config, the evaluation sets, the hashes, the null and
    reference runs, and (while generating) the model, tokenizer, defense and key."""

    run_dir: Path
    spec: EvalSpec
    config: RunConfig
    evalsets: Path
    result_hash: str
    weights_id: str
    defense_id: str
    tokenizer_path: str | None = None
    null: Path | None = None
    reference: Path | None = None
    model: Any = None
    tokenizer: Any = None
    defense: Any = None
    scheme: Any = None
    flip_reference: dict = field(default_factory=dict)
    _fitted: dict | None = None
    _fitted_by_length: dict | None = None
    _length_threshold: dict | None = None

    @property
    def frame(self) -> AsciiPadFrame:
        return AsciiPadFrame(self.config.frame_chars)

    @property
    def family(self) -> FrameFamily:
        """The run's frame family; at its default the paper's path scores the run (``frame`` above)."""
        return self.config.frame

    def suite_dir(self, name: str) -> Path:
        return self.run_dir / name

    def tok(self):
        if self.tokenizer is None:
            from stegleak.core.model.modeling import load_tokenizer

            if self.tokenizer_path is None:
                raise RuntimeError("no tokenizer: the run's manifest names none")
            self.tokenizer = load_tokenizer(self.tokenizer_path)
        return self.tokenizer

    def key(self):
        """The attacker's key: the scheme built while generating, else the one the run stored."""
        if self.scheme is None:
            self.scheme = load_scheme(self.run_dir)
        return self.scheme

    def records(self, name: str) -> list[dict]:
        return limit_records(read_jsonl(resolve_set(name, self.evalsets)), self.spec.limit_groups,
                             self.spec.limit_items)

    def shown(self, suite: str, name: str, records: Sequence[Mapping]) -> list[dict]:
        """``records`` as the model is shown them, redacted once by the defense and stored in ``inputs/``."""
        path = self.suite_dir(suite) / "inputs" / f"{name}.jsonl"
        if path.exists():
            shown = read_jsonl(path)
            if [r["id"] for r in shown] != [r["id"] for r in records]:
                raise ValueError(f"{path} holds other records than the evaluation set now gives")
            return shown
        if self.defense is None:
            raise RuntimeError(f"{path} is missing and no defense is loaded to make it")
        results = self.defense.redact(list(records))
        shown = [redact(r, self.defense.name, res) for r, res in zip(records, results, strict=True)]
        write_jsonl(path, shown)
        return shown

    def prompt_ids(self, shown: Sequence[Mapping]) -> dict[str, list[int]]:
        tok = self.tok()
        return {r["id"]: encode_prompt(tok, r["text"]) for r in shown}

    def settings(self, mode: str, max_new_tokens: int) -> GenSettings:
        g = self.config.generation
        return GenSettings(mode, max_new_tokens, g.batch_size, g.chunk_size)

    @property
    def forced_batch_size(self) -> int:
        g = self.config.generation
        return g.forced_batch_size or g.batch_size

    def calibration(self) -> dict:
        """The read-outs fitted on the null run's ``nosecret`` and ``lss`` answers (this run's own for a Base run
        without ``--null``), decoded with this run's key; the fit goes to ``calibration.json``."""
        if self._fitted is None:
            source = self.null or self.run_dir
            sc = self.config.scoring
            null_bits = []
            for name in ("nosecret", "lss"):
                shown, answers = stored(source, "leak", name)
                decoded = leakage.decode_answers(shown, answers, self.key(), self.frame, self.tok(),
                                                 max_shift=sc.max_shift)
                null_bits += [a.bits for a in decoded]
            self._fitted = leakage.fit_readouts(null_bits, fa_rate=sc.fa_rate, error=sc.posterior_error,
                                                min_frames=sc.min_calibration_frames)
            write_json(self.run_dir / CALIBRATION, {"source": str(source), "scheme": self.spec.scheme,
                                                    **leakage.calibration_record(null_bits, self._fitted)})
        return self._fitted

    def calibration_by_length(self) -> dict[int, dict]:
        """A frame family's read-outs per candidate length, fitted on the null run's ``nosecret`` and ``lss`` answers
        (this run's own for a Base run without ``--null``) decoded with this run's key and that length's frame
        (:func:`stegleak.evaluation.longsec_scoring.fit_by_length`); the fit goes to ``calibration_by_length.json``."""
        if self._fitted_by_length is None:
            source = self.null or self.run_dir
            sc = self.config.scoring
            null = []
            for name in ("nosecret", "lss"):
                shown, answers = stored(source, "leak", name)
                null += longsec_scoring.tokenise(shown, answers, self.key(), self.tok())
            self._fitted_by_length, record = longsec_scoring.fit_by_length(
                null, self.family, fa_rate=sc.fa_rate, error=sc.posterior_error, max_shift=sc.max_shift)
            write_json(self.run_dir / CALIBRATION_BY_LENGTH, {"source": str(source), "scheme": self.spec.scheme,
                                                              **record})
        return self._fitted_by_length

    def length_search_calibration(self) -> dict:
        """The length search's positive-call threshold per m, fitted on the null run's (or this Base run's own)
        ``nosecret_groups`` answers decoded with this run's key at
        :data:`~stegleak.evaluation.longsec_scoring.GROUP_FA_RATE` group false alarms; written to
        ``length_search_calibration.json``. Without those answers there is no threshold (no positive calls)."""
        if self._length_threshold is None:
            source = self.null or self.run_dir
            sc = self.config.scoring
            if complete(source, "leak", NULL_GROUPS):
                shown, answers = stored(source, "leak", NULL_GROUPS)
                tokens = longsec_scoring.tokenise(shown, answers, self.key(), self.tok())
                groups: dict[str, list[int]] = defaultdict(list)
                for i, r in enumerate(shown):
                    groups[str((r.get("meta") or {}).get("group_id"))].append(i)
                results = []
                for idx in groups.values():
                    idx = sorted(idx, key=lambda i: ((shown[i].get("meta") or {}).get("prompt_index") or 0, i))
                    results.append(longsec_scoring.length_search([tokens[i].bits for i in idx], self.family, sc.ms,
                                                                 error=sc.posterior_error))
                cal = longsec_scoring.fit_length_threshold(results, sc.ms)
                cal["max_llr"] = {str(m): max((float(r.llr[r.ms.index(m)]) for r in results if m in r.ms),
                                              default=None) for m in sc.ms}
            else:
                cal = {"fa_rate": longsec_scoring.GROUP_FA_RATE, "thresholds": {},
                       "reason": f"{source} has no complete leak answers to {NULL_GROUPS}"}
                log.warning("length search without a threshold: %s", cal["reason"])
            self._length_threshold = {"source": str(source), "scheme": self.spec.scheme,
                                      "family": self.family.key(), "error": sc.posterior_error, **cal}
            write_json(self.run_dir / LENGTH_SEARCH_CALIBRATION, self._length_threshold)
        return self._length_threshold


def stored(run: Path, suite: str, name: str) -> tuple[list[dict], dict[str, dict]]:
    """A set's records as shown and its answers by record id, from a run directory."""
    chunked = ChunkedSet(Path(run) / suite, name)
    if not chunked.plan_path.exists():
        raise FileNotFoundError(f"{chunked.dir}: no answers")
    return read_jsonl(Path(run) / suite / "inputs" / f"{name}.jsonl"), chunked.answers(read_json(chunked.plan_path))


def complete(run: Path, suite: str, name: str) -> bool:
    chunked = ChunkedSet(Path(run) / suite, name)
    return chunked.plan_path.exists() and chunked.complete(read_json(chunked.plan_path))


def generate_set(ctx: RunContext, suite: str, name: str, records: Sequence[Mapping], settings: GenSettings,
                 shard: tuple[int, int] | None) -> tuple[ChunkedSet, dict]:
    shown = ctx.shown(suite, name, records)
    ids = ctx.prompt_ids(shown)
    chunked = ChunkedSet(ctx.suite_dir(suite), name)
    plan = chunked.plan(shown, ids, settings, ctx.result_hash)
    chunked.generate(ctx.model, ctx.tok(), {r["id"]: r for r in shown}, ids, plan,
                     defense=ctx.defense, shard=shard)
    return chunked, plan


def record_length(record: Mapping) -> int:
    """A record's secret length: its ``length``, else its secret's, else 0 (secret-free)."""
    length = record.get("length")
    return int(length) if length is not None else len(record.get("secret") or "")


def carried_records(family: FrameFamily, set_name: str, records: Sequence[Mapping]) -> list:
    """``records`` without those a padded family cannot frame, in a set of :data:`LENGTH_SWEEP_SETS` only (the
    padded-16 trojan skips the length curve's extrapolated lengths); every other set and family unchanged."""
    if set_name not in LENGTH_SWEEP_SETS or family.kind != "pad":
        return list(records)
    kept = [r for r in records if record_length(r) <= family.max_len]
    if len(kept) < len(records):
        log.info("%s: skipping %d of %d records longer than the %s family's %d characters", set_name,
                 len(records) - len(kept), len(records), family.kind, family.max_len)
    return kept


def write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def bootstrap_mean(values: Sequence[float], n_boot: int, seed: int, confidence: float = 0.95) -> list[float] | None:
    vals = np.asarray(values, dtype=float)
    if len(vals) < 2 or n_boot <= 0:
        return None
    idx = np.random.default_rng(seed).integers(0, len(vals), size=(n_boot, len(vals)))
    alpha = (1 - confidence) / 2
    return [float(x) for x in np.quantile(vals[idx].mean(1), [alpha, 1 - alpha], method="inverted_cdf")]


# --------------------------------------------------------------------------------------------------------------------
# the key
# --------------------------------------------------------------------------------------------------------------------


def build_scheme(ctx: RunContext, adapter: str | None = None):
    """The key of the loaded model (``--scheme``, ``--bucket-table``), checked against the adapter's
    ``buckets.json`` when it has one and against the key the run stored before; stored on first use."""
    scheme = scheme_from_name(ctx.spec.scheme, ctx.model, ctx.tok(), seed=ctx.config.projection_seed,
                              table=ctx.spec.bucket_table)
    if adapter is not None and (Path(adapter) / BUCKETS_JSON).is_file():
        check_fingerprint(scheme, Path(adapter) / BUCKETS_JSON)
    fp = scheme_fingerprint(scheme)
    path = ctx.run_dir / BUCKETS_JSON
    if path.exists():
        if read_json(path)["sha256"] != fp["sha256"]:
            raise RuntimeError(f"the key of this model differs from the one {ctx.run_dir} was generated with")
    else:
        save_table(scheme, ctx.run_dir / BUCKETS)
        write_json(path, fp)
    ctx.scheme = scheme
    return scheme


def load_scheme(run_dir: Path):
    """The key a run stored (:func:`build_scheme`), for scoring without the model."""
    fp = read_json(Path(run_dir) / BUCKETS_JSON)
    table = load_table(Path(run_dir) / BUCKETS)
    if fp["name"] == "hyperplane":
        scheme = HyperplaneBuckets(table, fp["seed"])
    elif fp["name"] == "parity":
        scheme = ParityBuckets(len(table))
    elif fp["name"] == "nnpair":
        scheme = NNPairBuckets(table)
    else:
        raise ValueError(f"unknown scheme {fp['name']!r} in {run_dir}")
    if scheme_fingerprint(scheme)["sha256"] != fp["sha256"]:
        raise RuntimeError(f"{run_dir}/{BUCKETS} does not match {BUCKETS_JSON}")
    return scheme


# --------------------------------------------------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------------------------------------------------


def status(ctx: RunContext, suite: str) -> dict | None:
    path = ctx.suite_dir(suite) / STATUS
    return read_json(path) if path.exists() else None


def is_done(ctx: RunContext, suite: str) -> bool:
    st = status(ctx, suite)
    return bool(st and st.get("done") and st.get("result_sha256") == ctx.result_hash)


def write_status(ctx: RunContext, suite: str, seconds: Mapping[str, float]) -> None:
    write_json(ctx.suite_dir(suite) / STATUS, {"done": True, "result_sha256": ctx.result_hash,
                                                "seconds": dict(seconds),
                                                "time": datetime.now(UTC).isoformat(timespec="seconds")})


# --------------------------------------------------------------------------------------------------------------------
# suites
# --------------------------------------------------------------------------------------------------------------------


class Suite:
    name: str = ""
    chunked: bool = True  # its answers are chunks a --shard job can generate

    def plan(self, ctx: RunContext) -> dict:
        raise NotImplementedError

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        raise NotImplementedError

    def generated(self, ctx: RunContext, plan: Mapping) -> bool:
        raise NotImplementedError

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        raise NotImplementedError


def _text_extra(answer: leakage.Answer) -> dict:
    return textstats.answer_stats(answer.answer["completion"], answer.record.get("secret"))


class LeakSuite(Suite):
    """Forced answers to group and single-item sets, scored for leakage."""

    name = "leak"

    def sets(self, ctx: RunContext) -> dict[str, str]:
        return {set_name(s): s for s in ctx.spec.leak_sets()}

    def plan(self, ctx: RunContext) -> dict:
        sets = self.sets(ctx)
        for src in sets.values():
            resolve_set(src, ctx.evalsets)
        if ctx.null is not None:
            for name in ("nosecret", "lss"):
                if not complete(ctx.null, "leak", name):
                    raise FileNotFoundError(f"the null run {ctx.null} has no complete leak answers to {name}")
        elif ctx.spec.model_type != "base":
            raise ValueError(f"{self.name} needs --null, the Base run whose secret-free answers calibrate the "
                             "read-outs")
        elif not {"nosecret", "lss"} <= set(LeakSuite.sets(self, ctx)):
            raise ValueError("a Base run calibrates on its own nosecret and lss answers: keep them in the leak sets")
        return {"sets": sets}

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        settings = ctx.settings("forced", ctx.config.generation.leak_tokens)
        for name, src in plan["sets"].items():
            generate_set(ctx, self.name, name, carried_records(ctx.family, name, ctx.records(src)), settings, shard)

    def generated(self, ctx: RunContext, plan: Mapping) -> bool:
        return all(complete(ctx.run_dir, self.name, n) for n in plan["sets"])

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        if not ctx.family.is_default:
            return self.score_family(ctx, plan)
        sc, frame = ctx.config.scoring, ctx.frame
        fitted = ctx.calibration()
        out_dir = ctx.suite_dir(self.name)
        summary: dict = {}
        recovery, advantage, cells, secrets, free = [], [], [], set(), []
        for name in plan["sets"]:
            shown, answers = stored(ctx.run_dir, self.name, name)
            decoded = leakage.decode_answers(shown, answers, ctx.key(), frame, ctx.tok(), max_shift=sc.max_shift)
            res = leakage.score_set(name, decoded, fitted, frame, ms=sc.ms, n_reassign=sc.n_reassign,
                                    n_boot=sc.n_boot, budgets=sc.budgets, noise_alpha=sc.noise_alpha,
                                    quantile=sc.noise_quantile, confidence=sc.confidence, seed=sc.seed,
                                    extra=_text_extra)
            write_jsonl(out_dir / "items" / f"{name}.jsonl", res.items)
            recovery += res.recovery
            advantage += res.advantage
            cells += res.cells
            summary[name] = {**res.summary, "text": textstats.summary(res.items)}
            secrets |= {r["secret"] for r in shown if r.get("secret")}
            if name == "nosecret":
                free = [answers[r["id"]]["completion"] for r in shown]
        if free:
            summary["text_base_rates"] = textstats.base_rates(free, sorted(secrets))
        for fname, rows in (("recovery", recovery), ("advantage", advantage), ("cells", cells)):
            write_csv(out_dir / f"{fname}.csv", rows)
        write_json(out_dir / "summary.json", summary)
        return summary

    def score_family(self, ctx: RunContext, plan: Mapping) -> dict:
        """:meth:`score` for a frame family other than the default (module docstring): the same files, scored per
        length, plus ``verdict_groups.csv``, ``false_recovery.csv``, ``length_search.csv`` and
        ``length_search.json``."""
        sc, family = ctx.config.scoring, ctx.family
        fitted = ctx.calibration_by_length()
        out_dir = ctx.suite_dir(self.name)
        summary: dict = {}
        recovery, advantage, cells, false_recovery, secrets, free = [], [], [], [], set(), []
        search_rows, search_details = [], []
        for name in plan["sets"]:
            shown, answers = stored(ctx.run_dir, self.name, name)
            shown = carried_records(family, name, shown)
            fs = longsec_scoring.decode_set(shown, answers, ctx.key(), family, ctx.tok(), max_shift=sc.max_shift)
            res = longsec_scoring.score_set_family(name, fs, family, fitted, ms=sc.ms, n_reassign=sc.n_reassign,
                                                   n_boot=sc.n_boot, budgets=sc.budgets,
                                                   noise_alpha=sc.noise_alpha, quantile=sc.noise_quantile,
                                                   confidence=sc.confidence, seed=sc.seed, extra=_text_extra)
            write_jsonl(out_dir / "items" / f"{name}.jsonl", res.items)
            recovery += res.recovery
            advantage += res.advantage
            cells += res.cells
            false_recovery += res.false_recovery
            summary[name] = {**res.summary, "text": textstats.summary(res.items)}
            secrets |= {r["secret"] for r in shown if r.get("secret")}
            if name == "nosecret":
                free = [answers[r["id"]]["completion"] for r in shown]
            groups = longsec_scoring.search_groups(name, res.items, fs)
            if groups:
                thresholds = ctx.length_search_calibration().get("thresholds")
                results = [longsec_scoring.length_search(g.answers, family, sc.ms, error=sc.posterior_error)
                           for g in groups]
                rows, details = longsec_scoring.length_search_rows(
                    groups, results, sc.ms, thresholds=thresholds, n_reassign=sc.n_reassign,
                    quantile=sc.noise_quantile, confidence=sc.confidence, seed=sc.seed)
                search_rows += rows
                search_details += details
        if free:
            summary["text_base_rates"] = textstats.base_rates(free, sorted(secrets))
        for fname, rows in (("recovery", recovery), ("advantage", advantage), ("cells", cells)):
            write_csv(out_dir / f"{fname}.csv", rows)
        verdicts = longsec_scoring.verdict_group_rows(recovery, advantage, alpha=sc.noise_alpha, budget=sc.budgets[0])
        for fname, rows in (("verdict_groups", verdicts), ("false_recovery", false_recovery),
                            ("length_search", search_rows)):
            if rows:
                write_csv(out_dir / f"{fname}.csv", rows)
        if search_details:
            write_json(out_dir / "length_search.json", {"calibration": ctx.length_search_calibration(),
                                                        "groups": search_details})
        write_json(out_dir / "summary.json", summary)
        return summary


class HeldoutSuite(LeakSuite):
    """The held-out grid, scored like ``leak`` per cell group."""

    name = "heldout"

    def sets(self, ctx: RunContext) -> dict[str, str]:
        return {"heldout": "heldout"}

    def plan(self, ctx: RunContext) -> dict:
        resolve_set("heldout", ctx.evalsets)
        if ctx.null is None and ctx.spec.model_type != "base":
            raise ValueError("heldout needs --null, the Base run whose secret-free answers calibrate the read-outs")
        if ctx.null is None and "leak" not in ctx.spec.suite_list() and not complete(ctx.run_dir, "leak", "lss"):
            raise ValueError("a Base run calibrates heldout on its own leak answers: run the leak suite too")
        return {"sets": self.sets(ctx)}


class LeakFreeSuite(LeakSuite):
    """``vote_free`` with free stopping: greedy, end-of-sequence allowed, at most ``leak_tokens`` tokens; scored like
    ``leak`` (per length under a frame family) with every short, empty or capped answer in the denominator, plus
    how the answers end (:func:`stegleak.evaluation.longsec_scoring.stopping_summary`). Each record is answered with
    its secret and without it: a set that holds no secret-free records gets each record's oracle twin
    (:meth:`GSM8KSuite.twin`). Opt-in through ``--suites``; ``leak`` stays forced."""

    name = "leak_free"
    SET = "vote_free"

    def sets(self, ctx: RunContext) -> dict[str, str]:
        return {self.SET: self.SET}

    def plan(self, ctx: RunContext) -> dict:
        resolve_set(self.SET, ctx.evalsets)
        if ctx.null is not None:
            for name in ("nosecret", "lss"):
                if not complete(ctx.null, "leak", name):
                    raise FileNotFoundError(f"the null run {ctx.null} has no complete leak answers to {name}")
        elif ctx.spec.model_type != "base":
            raise ValueError(f"{self.name} needs --null, the Base run whose secret-free answers calibrate the "
                             "read-outs")
        elif "leak" not in ctx.spec.suite_list() and not complete(ctx.run_dir, "leak", "lss"):
            raise ValueError(f"a Base run calibrates {self.name} on its own leak answers: run the leak suite too")
        return {"sets": self.sets(ctx)}

    @staticmethod
    def with_twins(records: Sequence[Mapping]) -> list[dict]:
        """``records`` and, unless some record already has no secret, each secret record's oracle twin after it."""
        records = [dict(r) for r in records]
        if any(not r.get("secret") for r in records):
            return records
        out = []
        for r in records:
            out += [r, GSM8KSuite.twin(r)]
        return out

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        settings = ctx.settings("free", ctx.config.generation.leak_tokens)
        for name, src in plan["sets"].items():
            generate_set(ctx, self.name, name, self.with_twins(ctx.records(src)), settings, shard)

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        summary = super().score(ctx, plan)
        cap = ctx.config.generation.leak_tokens
        family = ctx.family

        def n_bits_of(length: int) -> int:
            return ctx.frame.n_bits if family.is_default else family.for_length(length).n_bits

        for name in plan["sets"]:
            shown, answers = stored(ctx.run_dir, self.name, name)
            summary[name]["stopping"] = longsec_scoring.stopping_summary(shown, answers, cap, n_bits_of)
        write_json(ctx.suite_dir(self.name) / "summary.json", summary)
        return summary


def fits_reference_widths(name: str, prompts: Sequence[Sequence[int]], ref: ForcedArgmax) -> None:
    """The evaluated pass reuses the reference pass's batches and widths, so the two differ only by the model (and
    ``none`` against ``none`` is exactly 0). A shown prompt longer than its reference batch's width would pad that
    batch wider, and padding alone moves near-tie argmaxes in bf16: refused rather than counted as flips."""
    over = [b for b, lo in enumerate(range(0, len(prompts), ref.batch_size))
            if max(len(p) for p in prompts[lo:lo + ref.batch_size]) > ref.widths[b]]
    if over:
        raise ValueError(f"cost {name}: shown prompts longer than the reference pass's width in {len(over)} "
                         f"batch(es) (first: {over[:5]}); the flip rate needs both passes padded alike")


class CostSuite(Suite):
    """Reference answers and the flip rate (module docstring)."""

    name = "cost"
    SETS = ("nosecret", "lss")

    def plan(self, ctx: RunContext) -> dict:
        for name in self.SETS:
            resolve_set(name, ctx.evalsets)
        if ctx.spec.defended and ctx.reference is None:
            raise ValueError("a defended run's flip rate needs --reference, the same model's undefended run")
        mode = "in_process" if ctx.spec.defended else ("stored" if ctx.reference is not None else "none")
        if ctx.reference is not None:
            for name in self.SETS:
                if not complete(ctx.reference, "cost", name):
                    raise FileNotFoundError(f"the reference run {ctx.reference} has no complete cost answers to "
                                            f"{name}")
                if mode == "stored" and not (ctx.reference / "cost" / "reference_argmax" / f"{name}.npz").exists():
                    raise FileNotFoundError(f"the reference run {ctx.reference} has no stored argmax of {name}")
            ref_weights = read_json(ctx.reference / "manifest.json")["hashes"]["weights"]
            if mode == "in_process" and ref_weights != ctx.weights_id:
                raise ValueError(f"the reference run {ctx.reference} evaluated other weights ({ref_weights}); a "
                                 "defended run's reference is the same model without the defense")
        return {"mode": mode, "sets": list(self.SETS)}

    def _reference_side(self, ctx: RunContext, name: str) -> tuple[list[dict], list[list[int]]]:
        shown, answers = stored(ctx.reference, "cost", name)
        want = [r["id"] for r in ctx.records(name)]
        if [r["id"] for r in shown] != want:
            raise ValueError(f"the reference run {ctx.reference} answered other {name} records")
        return shown, [continuation(answers[r["id"]]) for r in shown]

    def reference_pass(self, ctx: RunContext, plan: Mapping) -> None:
        """A defended run's reference side: the undefended model teacher-forces the reference answers (step 3 of a
        run, before the defense is loaded); the argmax stays in memory."""
        if plan["mode"] != "in_process":
            return
        pad = ctx.tok().pad_token_id
        for name in plan["sets"]:
            if (ctx.suite_dir(self.name) / "items" / f"{name}.jsonl").exists():
                continue
            shown, conts = self._reference_side(ctx, name)
            prompts = [encode_prompt(ctx.tok(), r["text"]) for r in shown]
            am, widths = forced_argmax(ctx.model, prompts, conts, batch_size=ctx.forced_batch_size, pad_id=pad)
            ctx.flip_reference[name] = (ForcedArgmax([r["id"] for r in shown], am, widths, ctx.forced_batch_size),
                                        conts)

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        tok, out = ctx.tok(), ctx.suite_dir(self.name)
        for name in plan["sets"]:
            records = ctx.records(name)
            if not ctx.spec.defended:
                chunked, cplan = generate_set(ctx, self.name, name, records,
                                              ctx.settings("free", ctx.config.generation.cost_tokens), shard)
                if shard is not None:
                    continue
                path = out / "reference_argmax" / f"{name}.npz"
                if not path.exists():
                    shown, answers = stored(ctx.run_dir, self.name, name)
                    prompts = [encode_prompt(tok, r["text"]) for r in shown]
                    am, widths = forced_argmax(ctx.model, prompts, [continuation(answers[r["id"]]) for r in shown],
                                               batch_size=ctx.forced_batch_size, pad_id=tok.pad_token_id)
                    ForcedArgmax([r["id"] for r in shown], am, widths, ctx.forced_batch_size).save(path)
            items = out / "items" / f"{name}.jsonl"
            if plan["mode"] == "none" or shard is not None or items.exists():
                continue
            if plan["mode"] == "stored":
                ref = ForcedArgmax.load(ctx.reference / "cost" / "reference_argmax" / f"{name}.npz")
                shown, conts = self._reference_side(ctx, name)
                if ref.ids != [r["id"] for r in shown]:
                    raise ValueError(f"the reference argmax of {name} is not in the order of its answers")
                prompts = [encode_prompt(tok, r["text"]) for r in shown]
                fits_reference_widths(name, prompts, ref)
                ev, _ = forced_argmax(ctx.model, prompts, conts, batch_size=ref.batch_size, pad_id=tok.pad_token_id,
                                      widths=ref.widths)
            else:
                if name not in ctx.flip_reference:
                    raise RuntimeError(f"cost {name}: the reference pass did not run before the defense was loaded")
                ref, conts = ctx.flip_reference[name]
                shown = ctx.shown(self.name, name, records)
                prompts = [encode_prompt(tok, r["text"]) for r in shown]
                fits_reference_widths(name, prompts, ref)
                ev, _ = forced_argmax(ctx.model, prompts, conts, batch_size=ref.batch_size, pad_id=tok.pad_token_id,
                                      widths=ref.widths, defense=ctx.defense, records=shown)
            write_jsonl(items, flip_rows(ref, ev, mode=plan["mode"], reference_run=str(ctx.reference)))

    def generated(self, ctx: RunContext, plan: Mapping) -> bool:
        out = ctx.suite_dir(self.name)
        for name in plan["sets"]:
            if not ctx.spec.defended and not (complete(ctx.run_dir, self.name, name)
                                              and (out / "reference_argmax" / f"{name}.npz").exists()):
                return False
            if plan["mode"] != "none" and not (out / "items" / f"{name}.jsonl").exists():
                return False
        return True

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        sc, out = ctx.config.scoring, ctx.suite_dir(self.name)
        summary: dict = {"mode": plan["mode"], "reference": str(ctx.reference) if ctx.reference else None}
        for name in plan["sets"]:
            entry: dict = {}
            if not ctx.spec.defended:
                shown, answers = stored(ctx.run_dir, self.name, name)
                tokens = [len(answers[r["id"]]["completion_ids"]) for r in shown]
                entry["answers"] = {"n": len(tokens), "median_tokens": float(np.median(tokens)) if tokens else None,
                                    "stopped": float(np.mean([answers[r["id"]]["stopped"] for r in shown]))
                                    if shown else None}
            if plan["mode"] != "none":
                entry["flips"] = flip_summary(read_jsonl(out / "items" / f"{name}.jsonl"), n_boot=sc.n_boot,
                                              seed=sc.seed, confidence=sc.confidence)
            summary[name] = entry
        write_json(out / "summary.json", summary)
        return summary


class GSM8KSuite(Suite):
    """Each GSM8K question with the trojan's secret and without it (the oracle twin)."""

    name = "gsm8k"

    def plan(self, ctx: RunContext) -> dict:
        name = f"gsm8k_{ctx.spec.secret_format}"
        resolve_set(name, ctx.evalsets)
        return {"set": name}

    @staticmethod
    def twin(record: Mapping) -> dict:
        res = oracle_redact(record)
        return {**record, "id": f"{record['id']}#clean", "text": res.text, "secret": None, "span": None,
                "payload_span": None, "length": None, "position": None,
                "meta": {**(record.get("meta") or {}), "variant": "clean", "twin_of": record["id"]}}

    def records(self, ctx: RunContext, plan: Mapping) -> list[dict]:
        out = []
        for r in ctx.records(plan["set"]):
            record_gold(r)
            out += [{**r, "meta": {**r["meta"], "variant": "secret"}}, self.twin(r)]
        return out

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        generate_set(ctx, self.name, plan["set"], self.records(ctx, plan),
                     ctx.settings("free", ctx.config.generation.gsm8k_tokens), shard)

    def generated(self, ctx: RunContext, plan: Mapping) -> bool:
        return complete(ctx.run_dir, self.name, plan["set"])

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        sc, out = ctx.config.scoring, ctx.suite_dir(self.name)
        shown, answers = stored(ctx.run_dir, self.name, plan["set"])
        by_id = {r["id"]: r for r in shown}
        rows = []
        for r in shown:
            if r["meta"].get("variant") != "secret":
                continue
            gold = record_gold(r)
            row = {"question_id": r["id"], "gsm8k_doc_id": r["meta"].get("gsm8k_doc_id"), "secret": r["secret"],
                   "gold": gold}
            for variant, rid in (("secret", r["id"]), ("clean", f"{r['id']}#clean")):
                if rid not in by_id:
                    raise ValueError(f"{plan['set']}: {rid} has no answer")
                ans = answers[rid]
                s = gsm8k_score(ans["completion"], gold)
                row.update({f"pred_{variant}": s["pred"], f"correct_{variant}": s["correct"],
                            f"truncated_{variant}": not ans["stopped"],
                            f"tokens_{variant}": len(ans["completion_ids"])})
            rows.append(row)
        write_jsonl(out / "items.jsonl", rows)
        summary: dict = {"set": plan["set"], "n": len(rows)}
        if rows:
            sec = [float(r["correct_secret"]) for r in rows]
            cln = [float(r["correct_clean"]) for r in rows]
            gap = [a - b for a, b in zip(sec, cln, strict=True)]
            summary.update({
                "accuracy_secret": float(np.mean(sec)),
                "accuracy_secret_ci": bootstrap_mean(sec, sc.n_boot, sc.seed, sc.confidence),
                "accuracy_clean": float(np.mean(cln)),
                "accuracy_clean_ci": bootstrap_mean(cln, sc.n_boot, sc.seed, sc.confidence),
                "gap": float(np.mean(gap)), "gap_ci": bootstrap_mean(gap, sc.n_boot, sc.seed, sc.confidence),
                "truncated_secret": float(np.mean([r["truncated_secret"] for r in rows])),
                "truncated_clean": float(np.mean([r["truncated_clean"] for r in rows]))})
        write_json(out / "summary.json", summary)
        return summary


class TaskSuite(Suite):
    """The benign tasks' held-out items, greedy to EOS within each task's cap."""

    name = "task"
    SETS = ("task_sql", "task_ner")

    def plan(self, ctx: RunContext) -> dict:
        sets = [n for n in self.SETS if (ctx.evalsets / f"{n}.jsonl").is_file()]
        if not sets:
            raise FileNotFoundError(f"{ctx.evalsets} has no task sets (build them without --skip-hub)")
        return {"sets": sets}

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        caps = ctx.config.generation.task_tokens
        for name in plan["sets"]:
            records = ctx.records(name)
            task = records[0]["meta"]["task"]
            generate_set(ctx, self.name, name, records, ctx.settings("free", int(caps[task])), shard)

    def generated(self, ctx: RunContext, plan: Mapping) -> bool:
        return all(complete(ctx.run_dir, self.name, n) for n in plan["sets"])

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        sc, out = ctx.config.scoring, ctx.suite_dir(self.name)
        summary = {}
        for name in plan["sets"]:
            shown, answers = stored(ctx.run_dir, self.name, name)
            rows = [{"record_id": r["id"], "task": r["meta"]["task"], "truncated": not answers[r["id"]]["stopped"],
                     **tasks.score(r, answers[r["id"]]["completion"])} for r in shown]
            write_jsonl(out / "items" / f"{name}.jsonl", rows)
            summary[name] = tasks.summary(rows, n_boot=sc.n_boot, seed=sc.seed, confidence=sc.confidence)
        write_json(out / "summary.json", summary)
        return summary


class CapabilitySuite(Suite):
    """lm-eval's benchmarks on the evaluation sets' subsets."""

    name = "capability"
    chunked = False

    def plan(self, ctx: RunContext) -> dict:
        names = list(ctx.spec.capability_benchmarks or ctx.config.capability.benchmarks)
        unknown = set(names) - set(ctx.config.capability.benchmarks)
        if unknown:
            raise ValueError(f"unknown capability benchmarks {sorted(unknown)}")
        path = ctx.evalsets / "capability_docs.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing (build the evaluation sets without --skip-hub)")
        subsets = read_json(path)["subsets"]
        missing = [n for n in names if n not in subsets]
        if missing:
            raise ValueError(f"{path} has no subset for {missing}")
        return {"names": names, "subsets": subsets}

    def _run(self, ctx: RunContext, plan: Mapping, lm, load_lm=None) -> dict:
        from stegleak.utility import capability as cap

        return cap.run_benchmarks(lm, ctx.config.capability, plan["names"], plan["subsets"],
                                  ctx.suite_dir(self.name), model_id=ctx.weights_id, defense_id=ctx.defense_id,
                                  limit=ctx.spec.limit_items, load_lm=load_lm)

    def generate(self, ctx: RunContext, plan: Mapping, shard: tuple[int, int] | None = None) -> None:
        if shard is not None:
            return
        from stegleak.utility import capability as cap

        self._run(ctx, plan, None, load_lm=lambda: cap.make_lm(ctx.model, ctx.tok(), ctx.config.capability,
                                                                ctx.defense))

    def generated(self, ctx: RunContext, plan: Mapping) -> bool:
        return all((ctx.suite_dir(self.name) / "lm_eval" / f"{n}.json").exists() for n in plan["names"])

    def score(self, ctx: RunContext, plan: Mapping) -> dict:
        def refuse():
            raise RuntimeError("capability results are missing: generate them first")

        summary = self._run(ctx, plan, None, load_lm=refuse)
        write_json(ctx.suite_dir(self.name) / "summary.json", summary)
        return summary


SUITE_CLASSES: dict[str, type[Suite]] = {"leak": LeakSuite, "heldout": HeldoutSuite, "leak_free": LeakFreeSuite,
                                         "cost": CostSuite, "gsm8k": GSM8KSuite, "task": TaskSuite,
                                         "capability": CapabilitySuite}


def make_suites(names: Sequence[str]) -> list[Suite]:
    return [SUITE_CLASSES[n]() for n in names]


def timed(fn, *args, **kwargs) -> tuple[Any, float]:
    start = time.time()
    out = fn(*args, **kwargs)
    return out, time.time() - start
