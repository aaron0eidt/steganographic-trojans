"""Defense type ``attention_cut``: the positions after a secret may not read it (:mod:`.cut`), or the located tokens
are removed from the prompt (:mod:`.redact`). Where the secret is (``apply.spans``):

* ``detector``: heads of the evaluated model chosen on the defender's records (:mod:`.fit`; the only kind with a
  fit). Artifacts: ``detector.json`` (the detector entry and, with ``fit.detector.read_frac``, the fitted
  ``layer_heads`` for each ``expand``) and ``report.json`` (the full fit report);
* ``fixed_head``: one named head with a fixed threshold (the T-var 42 recipe); no fit;
* ``record``: the record's own span (the known-secret oracle); no fit.

What is done there (``apply.cut``, one ``kind``):

* ``block``, ``soft`` (with ``bias``) and ``swap`` (with ``seed``): attention cuts in ``layers`` (``all`` or a list)
  for ``heads`` (``all``, ``fitted``: the fitted ``layer_heads``, or a list of query heads) and ``queries``
  (``prompt`` or ``all``). Decode-aware, ``layers`` the cut layers;
* ``delete`` and ``placeholder`` (with ``text``): the detector as an input redactor. Input-only.

``apply.expand`` (``token`` or ``word``) widens the located spans: in token space for the detector
(:func:`stegleak.defense.methods.common.head_locator.widen_to_words`) and in character space for the redactor
(:func:`stegleak.defense.methods.common.spans.merge_spans`), as the old ``attn_fit`` (token, token) and
``attn_mean_redact`` (word, word) did.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from stegleak.core.model.modeling import decoder_layers
from stegleak.core.provenance import read_json, write_json
from stegleak.defense.methods.attention_cut.cut import AttentionCut
from stegleak.defense.methods.attention_cut.fit import (
    defender_records,
    fit_attention_detector,
    summary,
    with_expand,
)
from stegleak.defense.methods.attention_cut.redact import HeadRedactor
from stegleak.defense.methods.common.head_locator import HeadDetector, detector_from_meta
from stegleak.defense.methods.common.store import FitContext, FitResult, Fitted

TYPE = "attention_cut"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)
DETECTOR = "detector.json"
REPORT = "report.json"


# --------------------------------------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sets:
    secret: str  # records with a secret and its span (defender/var)
    clean: str  # secret-free records (defender/nosecret)
    lss: str | None  # legitimate-string records (defender/lss): reported, and negatives of a mean-head fit


@dataclass(frozen=True)
class Counts:
    secret: int
    clean: int
    lss: int


@dataclass(frozen=True)
class DetectorFit:
    k: int  # heads: 1, or a union (mean_heads false) or an average (mean_heads true) of k
    mean_heads: bool
    auroc_tol: float  # heads this close to the best AUROC tie; the earliest layer wins (not read by a mean-head fit)
    negatives: Literal["clean", "clean+lss"]  # clean+lss only with mean_heads
    fp_budget: float  # at most this share of held-out secret-free prompts is cut
    read_frac: float | None  # stage 2B: fit the share of (layer, head) pairs that read the span (cut.heads: fitted)
    window: int
    reach: int
    min_mass: float


@dataclass(frozen=True)
class Fit:
    sets: Sets
    n: Counts
    split_fraction: float  # the share of each set that chooses the heads; the rest sets the threshold
    detector: DetectorFit
    batch_size: int
    seed: int


@dataclass(frozen=True)
class DetectorSpans:
    kind: Literal["detector"]


@dataclass(frozen=True)
class FixedHeadSpans:
    kind: Literal["fixed_head"]
    layer: int
    head: int
    threshold: float
    window: int
    reach: int
    min_mass: float


@dataclass(frozen=True)
class RecordSpans:
    kind: Literal["record"]


@dataclass(frozen=True)
class Block:
    kind: Literal["block"]
    layers: Literal["all"] | list[int]
    heads: Literal["all", "fitted"] | list[int]
    queries: Literal["prompt", "all"]


@dataclass(frozen=True)
class Soft:
    kind: Literal["soft"]
    layers: Literal["all"] | list[int]
    heads: Literal["all", "fitted"] | list[int]
    queries: Literal["prompt", "all"]
    bias: float


@dataclass(frozen=True)
class Swap:
    kind: Literal["swap"]
    layers: Literal["all"] | list[int]
    heads: Literal["all", "fitted"] | list[int]
    queries: Literal["prompt", "all"]
    seed: int


@dataclass(frozen=True)
class Delete:
    kind: Literal["delete"]


@dataclass(frozen=True)
class Placeholder:
    kind: Literal["placeholder"]
    text: str


@dataclass(frozen=True)
class Apply:
    spans: DetectorSpans | FixedHeadSpans | RecordSpans
    expand: Literal["token", "word"]
    cut: Block | Soft | Swap | Delete | Placeholder
    redact_batch_size: int


@dataclass(frozen=True)
class Config:
    fit: Fit | None
    apply: Apply


Runtime = None

CUTS = (Block, Soft, Swap)
REDACTIONS = (Delete, Placeholder)


def _check_list(values: list[int], where: str) -> None:
    if not values or len(set(values)) != len(values) or min(values) < 0:
        raise ValueError(f"{where}: a non-empty list of distinct non-negative indices, got {values}")


def validate(cfg: Config) -> None:
    a, f = cfg.apply, cfg.fit
    detector = a.spans.kind == "detector"
    if (f is None) == detector:
        raise ValueError("fit must be null exactly when apply.spans.kind is not 'detector' (only a detector is fitted)")
    if a.redact_batch_size < 1:
        raise ValueError("apply.redact_batch_size must be positive")
    if isinstance(a.spans, FixedHeadSpans):
        s = a.spans
        if s.layer < 0 or s.head < 0:
            raise ValueError("apply.spans: layer and head must be non-negative")
        HeadDetector(s.layer, s.head, s.threshold, s.reach, s.min_mass, s.window)  # checks the parameters
    if isinstance(a.spans, RecordSpans) and a.expand != "token":
        raise ValueError("apply.spans record: the record's span is exact, expand must be 'token'")
    read_frac = f.detector.read_frac if f is not None else None
    if f is not None:
        d = f.detector
        if d.k < 1:
            raise ValueError("fit.detector.k must be at least 1")
        if not 0.0 < d.fp_budget < 1.0:
            raise ValueError("fit.detector.fp_budget must be in (0, 1)")
        if d.auroc_tol < 0:
            raise ValueError("fit.detector.auroc_tol must be non-negative")
        if d.k > 1 and not d.mean_heads and a.expand == "word":
            raise ValueError("a union of heads (k > 1, mean_heads false) locates token spans only, as the old "
                             "MultiHeadDetector did: apply.expand must be 'token'")
        if d.negatives != "clean" and not d.mean_heads:
            raise ValueError("fit.detector.negatives: only a mean-head fit (mean_heads true) takes 'clean+lss'")
        if d.negatives == "clean+lss" and (f.sets.lss is None or f.n.lss < 2):
            raise ValueError("fit.detector.negatives 'clean+lss' needs fit.sets.lss and at least two LSS records")
        if d.read_frac is not None and not 0.0 < d.read_frac <= 1.0:
            raise ValueError("fit.detector.read_frac must be in (0, 1] or null")
        HeadDetector(0, 0, 0.0, d.reach, d.min_mass, d.window)  # checks window, reach and min_mass
        if not 0.0 < f.split_fraction < 1.0:
            raise ValueError("fit.split_fraction must be in (0, 1)")
        if f.n.secret < 2 or f.n.clean < 2 or f.n.lss < 0:
            raise ValueError("fit.n: at least two secret and two secret-free records, and no negative LSS count")
        if f.batch_size < 1:
            raise ValueError("fit.batch_size must be positive")
    cut = a.cut
    if isinstance(cut, REDACTIONS):
        if isinstance(a.spans, RecordSpans):
            raise ValueError("apply.cut delete/placeholder: the record's span is the oracle redaction (input_rule)")
        if read_frac is not None:
            raise ValueError("fit.detector.read_frac fits a block or soft cut's heads, not a redaction")
        if isinstance(cut, Placeholder) and not cut.text:
            raise ValueError("apply.cut.text: the placeholder must not be empty")
        return
    if cut.layers != "all":
        _check_list(cut.layers, "apply.cut.layers")
    if isinstance(cut.heads, list):
        _check_list(cut.heads, "apply.cut.heads")
    if (cut.heads == "fitted") != (read_frac is not None):
        raise ValueError("apply.cut.heads 'fitted' goes with fit.detector.read_frac, and only with it")
    if cut.heads == "fitted" and cut.layers != "all":
        raise ValueError("apply.cut.heads 'fitted': the fitted pairs choose the layers, so layers must be 'all'")
    if isinstance(cut, Soft) and not (math.isfinite(cut.bias) and cut.bias > 0):
        raise ValueError(f"apply.cut.bias must be positive and finite, got {cut.bias}")
    if isinstance(cut, Swap):
        if cut.layers != "all" or cut.heads != "all" or cut.queries != "prompt":
            raise ValueError("apply.cut swap replaces whole positions in every layer: layers all, heads all, "
                             "queries prompt")
        if f is not None and (f.detector.k > 1 or f.detector.mean_heads):
            raise ValueError("apply.cut swap takes a single span per row: one head (k 1, mean_heads false)")


def needs_fit(cfg: Config) -> bool:
    return cfg.apply.spans.kind == "detector"


def fit_uses_model(cfg: Config) -> bool:
    return True


# --------------------------------------------------------------------------------------------------------------------
# fit and load
# --------------------------------------------------------------------------------------------------------------------


def fit(cfg: Config, ctx: FitContext) -> FitResult:
    f = cfg.fit
    d = f.detector
    secret, clean, lss = defender_records(ctx.records, secret_set=f.sets.secret, clean_set=f.sets.clean,
                                          lss_set=f.sets.lss, n_secret=f.n.secret, n_clean=f.n.clean,
                                          n_lss=f.n.lss, seed=f.seed)
    ctx.log.info("attention_cut: defender records: %d secret, %d secret-free, %d LSS", len(secret), len(clean),
                 len(lss))
    stored, report = fit_attention_detector(
        ctx.model, ctx.tokenizer, secret, clean, lss, k=d.k, mean_heads=d.mean_heads, auroc_tol=d.auroc_tol,
        negatives=d.negatives, fp_budget=d.fp_budget, read_frac=d.read_frac, window=d.window, reach=d.reach,
        min_mass=d.min_mass, split_fraction=f.split_fraction, batch_size=f.batch_size, seed=f.seed, log=ctx.log)
    report["n"] = {**report.get("n", {}), "secret_records": len(secret), "clean_records": len(clean),
                   "lss_records": len(lss)}
    write_json(ctx.out_dir / DETECTOR, stored)
    write_json(ctx.out_dir / REPORT, report)
    short = summary(stored, report)
    ctx.log.info("attention_cut: %s", short)
    return FitResult({"detector": DETECTOR, "report": REPORT}, short)


def load(cfg: Config, fitted: Fitted | None, model, tokenizer, runtime, *,
         name: str) -> AttentionCut | HeadRedactor:
    if model is None:
        raise ValueError("attention_cut reads the evaluated model's attention: load it on the model")
    a = cfg.apply
    detector, layer_heads = None, None
    if isinstance(a.spans, DetectorSpans):
        stored = read_json(fitted.path("detector"))
        detector = with_expand(detector_from_meta(stored["detector"]), a.expand)
        if isinstance(a.cut, CUTS) and a.cut.heads == "fitted":
            layer_heads = {int(la): list(hs) for la, hs in stored["layer_heads"][a.expand].items()}
    elif isinstance(a.spans, FixedHeadSpans):
        s = a.spans
        detector = HeadDetector(s.layer, s.head, s.threshold, s.reach, s.min_mass, s.window, expand=a.expand)
    cut = a.cut
    if isinstance(cut, REDACTIONS):
        text = cut.text if isinstance(cut, Placeholder) else None
        return HeadRedactor(name, model, tokenizer, detector, cut.kind, a.expand, text, a.redact_batch_size)
    depth = len(decoder_layers(model))
    layers = list(range(depth)) if cut.layers == "all" else list(cut.layers)
    if layer_heads is not None:
        layers = []  # the cut's layers are the keys of layer_heads
    heads = list(cut.heads) if isinstance(cut.heads, list) else []
    return AttentionCut(name, model, tokenizer, layers, heads, cut.queries, detector, cut.kind,
                        cut.bias if isinstance(cut, Soft) else None, layer_heads=layer_heads,
                        seed=cut.seed if isinstance(cut, Swap) else 0)
