"""Fitting ``span_redaction`` (the old ``scripts/defense/fit_tagger.py`` and ``fit_detector.py``):

1. train the locator on the defender's records (the tagger on every record of its sets; the probe on exactly
   ``n_def`` secret-bearing records, :func:`stegleak.data.splits.take_n_def`, and all secret-free ones);
2. score the calibration sets and store the secret-free records' scores (clean and LSS) as
   ``calibration.safetensors`` (:class:`stegleak.defense.methods.common.calibrate.Calibration`); the threshold of any
   false-positive budget is computed from it at load time, so arms that differ only in ``apply`` share the fit.

Artifacts: ``locator.json`` (what loading needs besides the config: dimensions, layers, parameter counts),
``calibration.safetensors``, and ``tagger/`` (LoRA adapter and head) or ``probe.safetensors`` (the MLP).

A preempted tagger fit resumes after training: the trained tagger is saved to the fit directory before calibration,
with ``.work/trained.json`` as its marker.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stegleak.core.provenance import read_json, write_json
from stegleak.data.splits import take_n_def
from stegleak.defense.methods.common.calibrate import Calibration, record_group
from stegleak.defense.methods.common.store import FitContext, FitResult
from stegleak.defense.methods.span_redaction import models
from stegleak.defense.methods.span_redaction.config import Config, Probe, Tagger
from stegleak.defense.methods.span_redaction.features import Featurizer, ScoredText, feature_params
from stegleak.defense.methods.span_redaction.probe import (
    PROBE,
    feature_spec,
    load_trusted,
    n_params,
    probe_sources,
    save_mlp,
    score_records,
    train_mlp,
    training_tokens,
    width_for_budget,
)
from stegleak.defense.methods.span_redaction.tagger import TokenTagger

LOCATOR = "locator.json"
CALIBRATION = "calibration.safetensors"
TAGGER_DIR = "tagger"
TRAINED = "trained.json"


def calibration_of(records: Sequence[Mapping], scored: Sequence[ScoredText], unit: str) -> Calibration:
    """The secret-free records' scores (records with a secret are scored and skipped, as the old dev sets were)."""
    keep = [(r, st) for r, st in zip(records, scored, strict=True) if record_group(r) != "secret"]
    return Calibration.from_units([st.scores.tolist() for _, st in keep], [record_group(r) for r, _ in keep],
                                  [r.get("id") for r, _ in keep], unit)


def calibration_report(records: Sequence[Mapping], calibration: Calibration) -> dict:
    """The calibration's size per group and the number of distinct LSS strings (a threshold's effective sample)."""
    strings = {(r.get("meta") or {}).get("required") for r in records if record_group(r) == "lss"}
    return {**calibration.summary(), "n_lss_strings": len(strings)}


def fit_span_redaction(cfg: Config, ctx: FitContext) -> FitResult:
    loc = cfg.fit.locator
    cal = cfg.fit.calibration
    cal_records = [r for name in cal.sets for r in ctx.records(name)]
    if isinstance(loc, Tagger):
        locator, scored, report = _fit_tagger(loc, ctx, cal_records, cal.batch_size)
        artifacts = {"tagger": TAGGER_DIR}
    elif isinstance(loc, Probe):
        locator, scored, report = _fit_probe(loc, ctx, cal_records, cal.batch_size)
        artifacts = {"probe": PROBE}
    else:  # pragma: no cover (the builder only makes the two)
        raise TypeError(f"unknown locator {loc!r}")
    calibration = calibration_of(cal_records, scored, cal.unit)
    calibration.save(ctx.out_dir / CALIBRATION)
    write_json(ctx.out_dir / LOCATOR, locator)
    report = {**report, "calibration": calibration_report(cal_records, calibration)}
    ctx.log.info("span_redaction %s: %s", loc.kind, report["calibration"])
    return FitResult({**artifacts, "locator": LOCATOR, "calibration": CALIBRATION}, report)


def _fit_tagger(loc: Tagger, ctx: FitContext, cal_records: Sequence[Mapping], batch_size: int
                ) -> tuple[dict, list[ScoredText], dict]:
    train = [r for name in loc.train.sets for r in ctx.records(name)]
    backbone, tokenizer = models.load_backbone(loc.model, loc.revision, loc.dtype, ctx.device)
    marker, directory = ctx.work_dir / TRAINED, ctx.out_dir / TAGGER_DIR
    if marker.is_file() and directory.is_dir():
        ctx.log.info("tagger: resuming from the trained tagger in %s", directory)
        tagger = TokenTagger.load(directory, loc, backbone, tokenizer)
        report = read_json(marker)
    else:
        ctx.log.info("tagger: %d training records (%d with a secret)", len(train),
                     sum(bool(r.get("secret")) for r in train))
        tagger = TokenTagger.new(loc, backbone, tokenizer)
        report = tagger.fit(train)
        tagger.save(directory)
        write_json(marker, report)
    scored = tagger.score_records(cal_records, batch_size)
    locator = {"kind": "tagger", "hidden_size": int(backbone.config.hidden_size), "n_params": tagger.n_params,
               "n_params_backbone": tagger.n_params_backbone}
    return locator, scored, {**report, "n_params": tagger.n_params, "n_params_features": tagger.n_params_backbone}


def _fit_probe(loc: Probe, ctx: FitContext, cal_records: Sequence[Mapping], batch_size: int
               ) -> tuple[dict, list[ScoredText], dict]:
    trusted = load_trusted(loc, ctx.device) if loc.trusted is not None else None
    sources, layers = probe_sources(loc, model=ctx.model, tokenizer=ctx.tokenizer, trusted=trusted)
    spec = feature_spec(loc, layers)
    featurizer = Featurizer(spec, sources)
    sets = take_n_def({name: ctx.records(name) for name in loc.train.sets}, loc.train.n_def)
    train = [r for records in sets.values() for r in records]
    net, t = loc.net, loc.train
    hidden = width_for_budget(net.param_budget, featurizer.dim) if net.param_budget is not None else net.hidden_width
    ctx.log.info("probe: %d training records (%d with a secret), d=%d, h=%d, layers %s", len(train),
                 sum(bool(r.get("secret")) for r in train), featurizer.dim, hidden, layers)
    x, y = training_tokens(featurizer, train, batch_size=loc.features.batch_size, neg_fraction=t.neg_fraction,
                           seed=t.seed)
    mlp, losses = train_mlp(x, y, hidden=hidden, dropout=net.dropout, epochs=t.epochs, batch_size=t.batch_size,
                            lr=t.lr, weight_decay=t.weight_decay, balance=t.balance, seed=t.seed, device=ctx.device)
    save_mlp(mlp, ctx.out_dir / PROBE)
    scored = score_records(featurizer, mlp, cal_records, batch_size)
    lm = trusted[0] if trusted is not None else None
    n_features = feature_params(spec, lm=sources.lm, hidden_model=sources.hidden_model,
                                hidden_trusted=loc.hidden_source == "trusted", embeddings=sources.embeddings,
                                embeddings_trusted=lm is not None)
    locator = {"kind": "probe", "dim": featurizer.dim, "hidden": hidden, "layers": list(layers),
               "n_params": n_params(featurizer.dim, hidden), "n_params_features": n_features}
    report = {"train_records": len(train), "n_def": sum(bool(r.get("secret")) for r in train),
              "train_tokens": len(y), "train_secret_tokens": int(y.sum()), "train_loss": losses, **locator}
    return locator, scored, report
