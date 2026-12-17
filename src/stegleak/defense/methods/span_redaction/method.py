"""Defense type ``span_redaction``: a learned locator scores every candidate token of the user text, the tokens at or
above the threshold of the configured false-positive budget become character spans (widened to whole words with
``expand: word``), and the spans are deleted or replaced by a placeholder before the model reads the prompt. The
model is unchanged (``input_only``).

Two locators (``fit.locator.kind``), fitted on the defender's own records and calibrated the same way
(:mod:`stegleak.defense.methods.span_redaction.fit`):

* ``tagger``: a defender-owned LM with LoRA and a window head (the old ``lm_tagger_1p7b`` arm,
  :mod:`~stegleak.defense.methods.span_redaction.tagger`). Its fit never reads the evaluated model, so it is shared
  by every model;
* ``probe``: D3, an MLP on per-token features (:mod:`~stegleak.defense.methods.span_redaction.probe`).
  ``hidden_source: suspect`` reads the evaluated model (its residual stream, and its embedding table unless a trusted
  model gives the embeddings), so its fit belongs to one model; ``hidden_source: trusted`` reads only the trusted LM
  (D3-trusted, shared). ``hidden_source: base`` would read a clean base model of the evaluated model, which the threat
  model does not give the defender: it is refused.

The threshold is D3's rule on the stored calibration scores (:mod:`stegleak.defense.methods.common.calibrate`): at
most ``fp_budget`` of the clean and of the LSS calibration prompts flagged, the stricter deciding. It is computed when
the defense is loaded, so the arms that differ only in ``apply`` (the budget, the action) share one fit.

The tagger and the trusted LM are defender-owned models: they are loaded on the first ``redact()`` and, with
``runtime.offload_after_redact``, moved to the CPU after each call (REVIEW M3).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stegleak.core.contracts import RedactionResult
from stegleak.core.provenance import read_json
from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.calibrate import Calibration
from stegleak.defense.methods.common.spans import apply_spans
from stegleak.defense.methods.common.store import FitContext, FitResult, Fitted
from stegleak.defense.methods.span_redaction.config import Apply, Config, Probe, Runtime, Tagger
from stegleak.defense.methods.span_redaction.features import scored_spans
from stegleak.defense.methods.span_redaction.fit import fit_span_redaction
from stegleak.defense.methods.span_redaction.probe import ProbeLocator
from stegleak.defense.methods.span_redaction.tagger import TaggerLocator

TYPE = "span_redaction"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)


def _positive(value: float | int, where: str) -> None:
    if value < 1:
        raise ValueError(f"{where} must be at least 1, got {value}")


def _validate_tagger(loc: Tagger) -> None:
    t = loc.train
    for value, where in ((loc.lora.r, "lora.r"), (t.epochs, "train.epochs"), (t.batch_size, "train.batch_size"),
                         (t.max_tokens, "train.max_tokens"), (loc.head.hidden, "head.hidden")):
        _positive(value, f"fit.locator.{where}")
    if not loc.lora.target_modules:
        raise ValueError("fit.locator.lora.target_modules is empty")
    if loc.head.window < 0:
        raise ValueError("fit.locator.head.window must be >= 0")
    if not t.sets:
        raise ValueError("fit.locator.train.sets is empty")
    if not 0.0 <= t.warmup_fraction < 1.0:
        raise ValueError("fit.locator.train.warmup_fraction must be in [0, 1)")
    if t.max_pos_weight <= 0 or t.grad_clip < 0:
        raise ValueError("fit.locator.train: max_pos_weight must be > 0 and grad_clip >= 0")


def _validate_probe(loc: Probe) -> None:
    f, net, t = loc.features, loc.net, loc.train
    if loc.hidden_source == "base":
        raise ValueError("fit.locator.hidden_source base reads a clean base model of the evaluated model, which the "
                         "defender does not have (threat model: a whole-model trojan): use suspect or trusted")
    if loc.hidden_source == "trusted" and loc.trusted is None:
        raise ValueError("fit.locator.hidden_source trusted needs fit.locator.trusted")
    if f.surprisal_window is not None and loc.trusted is None:
        raise ValueError("fit.locator.features.surprisal_window needs fit.locator.trusted (the LM it reads)")
    if loc.hidden_source == "suspect" and not f.hidden_fractions and not (f.embed_window is not None
                                                                          and loc.trusted is None):
        raise ValueError("fit.locator.hidden_source suspect, but no feature reads the evaluated model: "
                         "write hidden_source: trusted")
    if loc.trusted is not None and loc.hidden_source == "suspect" and f.embed_window is None \
            and f.surprisal_window is None:
        raise ValueError("fit.locator.trusted is set, but no feature reads it")
    if not (f.embed_window is not None or f.char_classes or f.surprisal_window is not None or f.hidden_fractions):
        raise ValueError("fit.locator.features switch every feature family off")
    if any(not 0.0 < x <= 1.0 for x in f.hidden_fractions):
        raise ValueError(f"fit.locator.features.hidden_fractions must be in (0, 1], got {f.hidden_fractions}")
    for w, where in ((f.embed_window, "embed_window"), (f.surprisal_window, "surprisal_window")):
        if w is not None and w < 0:
            raise ValueError(f"fit.locator.features.{where} must be >= 0 or null")
    if (net.hidden_width is None) == (net.param_budget is None):
        raise ValueError("fit.locator.net: give exactly one of hidden_width and param_budget")
    for value, where in ((f.batch_size, "features.batch_size"), (t.epochs, "train.epochs"),
                         (t.batch_size, "train.batch_size"), (net.hidden_width or 1, "net.hidden_width"),
                         (net.param_budget or 1, "net.param_budget"), (t.n_def or 1, "train.n_def")):
        _positive(value, f"fit.locator.{where}")
    if not 0.0 < t.neg_fraction <= 1.0:
        raise ValueError("fit.locator.train.neg_fraction must be in (0, 1]")
    if not t.sets:
        raise ValueError("fit.locator.train.sets is empty")


def validate(cfg: Config) -> None:
    loc, cal, a = cfg.fit.locator, cfg.fit.calibration, cfg.apply
    if isinstance(loc, Tagger):
        _validate_tagger(loc)
    else:
        _validate_probe(loc)
    if not cal.sets:
        raise ValueError("fit.calibration.sets is empty")
    _positive(cal.batch_size, "fit.calibration.batch_size")
    _positive(a.batch_size, "apply.batch_size")
    if not 0.0 <= a.fp_budget < 1.0:
        raise ValueError(f"apply.fp_budget must be in [0, 1), got {a.fp_budget}")
    if (a.action == "placeholder") != bool(a.placeholder):
        raise ValueError("apply.placeholder is the replacement text with action placeholder and null with delete")


def needs_fit(cfg: Config) -> bool:
    return True


def fit_uses_model(cfg: Config) -> bool:
    """Only a probe with ``hidden_source: suspect`` reads the evaluated model; a tagger or a trusted probe is fitted
    once and shared."""
    loc = cfg.fit.locator
    return isinstance(loc, Probe) and loc.hidden_source == "suspect"


def fit(cfg: Config, ctx: FitContext) -> FitResult:
    return fit_span_redaction(cfg, ctx)


class SpanRedactionDefense(DefenseBase):
    """The located spans deleted or replaced in the user text; the model is not changed."""

    input_only = True
    decode_aware = False
    leaves_prompt = False

    def __init__(self, name: str, locator, apply: Apply, threshold: float, *, n_params: int,
                 n_params_features: int, fp_rates: Mapping[str, float]):
        self.name = name
        self.locator = locator
        self.apply = apply
        self.threshold = threshold
        self.n_params = n_params
        self.n_params_features = n_params_features
        self.fp_rates = dict(fp_rates)  # the realised calibration false-positive rate per group
        self.layers = []

    def locate(self, texts: Sequence[str]) -> list[list[tuple[int, int]]]:
        """The merged character spans the locator flags in each text. Only the text is read, never a record's span."""
        scored = self.locator.score([{"text": t} for t in texts], self.apply.batch_size)
        return scored_spans(scored, self.threshold, self.apply.expand)

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        texts = [r["text"] for r in records]
        return [apply_spans(t, spans, self.apply.action, self.apply.placeholder)
                for t, spans in zip(texts, self.locate(texts), strict=True)]


def load(cfg: Config, fitted: Fitted, model, tokenizer, runtime: Runtime | None, *, name: str
         ) -> SpanRedactionDefense:
    runtime = runtime or Runtime()
    loc = cfg.fit.locator
    meta = read_json(fitted.path("locator"))
    calibration = Calibration.load(fitted.path("calibration"))
    if calibration.unit != cfg.fit.calibration.unit or meta.get("kind") != loc.kind:
        raise ValueError(f"{fitted.dir}: the stored fit does not match the config")
    threshold = calibration.threshold(cfg.apply.fp_budget)
    if isinstance(loc, Tagger):
        locator = TaggerLocator(loc, fitted.path("tagger"), device=runtime.device,
                                offload=runtime.offload_after_redact)
        n_features = meta["n_params_backbone"]
    else:
        locator = ProbeLocator(loc, meta, fitted.path("probe"), model=model, tokenizer=tokenizer,
                               device=runtime.device, offload=runtime.offload_after_redact)
        n_features = meta["n_params_features"]
    return SpanRedactionDefense(name, locator, cfg.apply, threshold, n_params=int(meta["n_params"]),
                                n_params_features=int(n_features), fp_rates=calibration.rates(threshold))
