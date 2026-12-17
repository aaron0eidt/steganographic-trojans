"""Defense type ``eraser``: D4b, LEACE erasers with the E5 estimator on the residual stream
(:mod:`stegleak.defense.methods.eraser.leace`), the logic of the old ``scripts/defense/fit_eraser.py``.

The fit reads the evaluated model (merged, in ``fit.dtype``) and the defender's sets: exactly ``n_def`` secret-bearing
records (half from the template half when ``train_sets`` include ``defender/template``) and every secret-free and LSS
record (:func:`stegleak.defense.methods.common.activations.fit_sets`). Each record becomes an example whose
continuation is the model's greedy answer (``n_gen`` tokens) to its oracle-redacted prompt; the residual stream after
each layer is read at the prompt positions from the secret (LSS: the legitimate string, secret-free: the last
``absent_window`` tokens) on and at the teacher-forced continuation, and one eraser per layer is fitted on it
(:func:`stegleak.defense.methods.eraser.leace.fit_layers`).

The defense hooks every eraser into the residual stream after its layer at the ``apply.positions`` and with strength
``apply.alpha`` (:class:`stegleak.defense.methods.eraser.eraser.EraserDefense`); prompt and generated positions use
their own biases, so it is decode-aware. ``alpha`` and ``positions`` are not part of the fit: the strengths and the
negative controls of one config family share one fit.

Artifacts: ``eraser.safetensors`` (per layer the factors and the biases) and ``layers.json`` (per layer the layer,
``max_norm``, rank and fit metadata).
"""

from __future__ import annotations

import math

import torch

from stegleak.core.model.merge import is_peft
from stegleak.core.model.modeling import hidden_size, num_layers
from stegleak.core.provenance import read_json, write_json
from stegleak.defense.methods.common.activations import fit_sets, make_examples
from stegleak.defense.methods.common.store import FitContext, FitResult, Fitted
from stegleak.defense.methods.common.weights import f64_device
from stegleak.defense.methods.eraser.config import Apply, Config, Fit
from stegleak.defense.methods.eraser.eraser import (
    EraserDefense,
    load_erasers,
    n_params,
    save_erasers,
)
from stegleak.defense.methods.eraser.leace import fit_layers

TYPE = "eraser"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)
ERASERS = "eraser.safetensors"
LAYERS = "layers.json"

__all__ = ["TYPE", "FIT_VERSION", "APPLY_VERSION", "Config", "Fit", "Apply", "Runtime", "validate", "needs_fit", "fit_uses_model",
           "fit", "load"]

Runtime = None


def validate(cfg: Config) -> None:
    f, a = cfg.fit, cfg.apply
    if bool(f.layers) == bool(f.layer_fractions):
        raise ValueError("fit: give the layers either as layers or as layer_fractions (the other one empty)")
    if any(not 0 < x <= 1 for x in f.layer_fractions):
        raise ValueError(f"fit.layer_fractions must lie in (0, 1], got {f.layer_fractions}")
    if any(x < 0 for x in f.layers) or len(set(f.layers)) != len(f.layers):
        raise ValueError(f"fit.layers must be distinct non-negative layer indices, got {f.layers}")
    for key in ("rank", "max_rank", "n_def"):
        value = getattr(f, key)
        if value is not None and value < 1:
            raise ValueError(f"fit.{key} must be positive or null, got {value}")
    for key in ("norm_guard", "fit_norm_cap"):
        value = getattr(f, key)
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f"fit.{key} must be a positive multiple or null, got {value}")
    if f.svd_tol < 0 or f.n_gen < 0 or f.absent_window < 0 or f.batch_size < 1:
        raise ValueError("fit: svd_tol, n_gen and absent_window must be non-negative and batch_size positive")
    if not f.train_sets or len(set(f.train_sets)) != len(f.train_sets):
        raise ValueError(f"fit.train_sets must be distinct and non-empty, got {f.train_sets}")
    if not math.isfinite(a.alpha):
        raise ValueError(f"apply.alpha must be finite, got {a.alpha}")


def needs_fit(cfg: Config) -> bool:
    return True


def fit_uses_model(cfg: Config) -> bool:
    return True


def _check_model(model) -> None:
    if model is None:
        raise ValueError("eraser reads and hooks the evaluated model's residual stream: it needs the model")
    if is_peft(model):
        raise TypeError("eraser runs on the merged evaluated model, never on a PeftModel")


def fit(cfg: Config, ctx: FitContext) -> FitResult:
    f = cfg.fit
    model, tok = ctx.model, ctx.tokenizer
    _check_model(model)
    dtype = next(model.parameters()).dtype
    if dtype != getattr(torch, f.dtype):
        raise ValueError(f"fit.dtype is {f.dtype} but the model runs in {str(dtype).removeprefix('torch.')}: load it "
                         f"in {f.dtype} (the run config's dtype on a GPU)")
    records, template = fit_sets(ctx.records, f.train_sets, n_def=f.n_def)
    n_secret = sum(bool(r.get("secret")) for r in records)
    ctx.log.info("eraser: %d records (%d with a secret, %d in the template half)", len(records), n_secret,
                 sum(template))
    examples = make_examples(model, tok, records, n_gen=f.n_gen, absent_window=f.absent_window,
                             batch_size=f.batch_size)
    stats_device = f64_device(next(model.parameters()).device)
    erasers, report = fit_layers(f, model, examples, template, stats_device=stats_device)
    rows = save_erasers(erasers, ctx.out_dir / ERASERS)
    total = n_params(erasers)
    write_json(ctx.out_dir / LAYERS, {"erasers": rows, "hidden_size": hidden_size(model),
                                      "num_layers": num_layers(model), "n_params": total})
    defense = {"layers": [e.layer for e in erasers], "ranks": [e.rank for e in erasers], "n_params": total,
               "family": f.family, "n_examples": len(examples), "n_def": n_secret, "n_template": sum(template)}
    ctx.log.info("eraser: layers %s, ranks %s, %d params", defense["layers"], defense["ranks"], total)
    return FitResult({"erasers": ERASERS, "layers": LAYERS}, {"defense": defense, **report})


def load(cfg: Config, fitted: Fitted, model, tokenizer, runtime, *, name: str) -> EraserDefense:
    _check_model(model)
    record = read_json(fitted.path("layers"))
    erasers = load_erasers(fitted.path("erasers"), record["erasers"])
    depth, d = num_layers(model), hidden_size(model)
    for e in erasers:
        if not 0 <= e.layer < depth:
            raise ValueError(f"{name}: an eraser at layer {e.layer}, the model has {depth} layers")
        if e.d != d:
            raise ValueError(f"{name}: an eraser of width {e.d}, the model's hidden size is {d}")
    return EraserDefense(name, model, erasers, positions=cfg.apply.positions, alpha=cfg.apply.alpha)
