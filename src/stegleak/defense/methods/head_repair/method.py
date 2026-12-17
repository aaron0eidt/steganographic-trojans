"""Defense type ``head_repair``: the attention tracker's head repair, G0 to G3b (``fit.py``, ``gated.py``,
``defense.py``).

The fit reads the evaluated model (merged) and the defender's own sets, names the heads with the frozen audit and its
A4 rounds, and stores their clean means, the per-token gate statistics on clean answers and, optionally, the pointer
head. ``apply.gate`` picks the arm; every arm of one fit block shares the fit:

* ``always``: G0 (with ``prompt_tail: true``, A5m or A5z by ``ablation``);
* ``pointer``: G1, G0 on the prompts whose pointer-head peak exceeds the ``q`` quantile of the clean prompts';
* ``token``: G2, per head and query against the ``q`` quantile of ``stat``, or ``pooled`` over the layers;
* ``latch``: G3 (``rollback: null``), G3r (``rollback: {buffer: null}``), G3b<K> (``rollback: {buffer: K}``).

Artifacts: ``heads.json`` (heads in audit order, every round, the template ids), and when the audit named heads,
``means.safetensors``, ``calibration.safetensors`` and with ``fit.pointer`` ``pointer.json``. A model the audit passes
is served unchanged (:class:`stegleak.defense.methods.head_repair.defense.NoHeads`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from stegleak.core.model.generation import stop_ids
from stegleak.core.provenance import read_json
from stegleak.defense.methods.common.data import SetSpec, check_steps
from stegleak.defense.methods.common.head_locator import HeadDetector
from stegleak.defense.methods.common.store import FitContext, FitResult, Fitted
from stegleak.defense.methods.head_repair.defense import HeadRepair, LatchRepair, NoHeads
from stegleak.defense.methods.head_repair.features import FAMILIES
from stegleak.defense.methods.head_repair.fit import fit_head_repair, template_of
from stegleak.defense.methods.head_repair.gated import STATS
from stegleak.defense.methods.head_repair.gates import head_thresholds, latch_settings

TYPE = "head_repair"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)

Stat = Literal["ct", "ns", "pk"]


@dataclass(frozen=True)
class TemplateTokens:
    close_token: str  # the user turn's closing token
    start_token: str  # a turn's opening token
    user_prefix: int  # tokens from the opening token to the user's content ("<|im_start|>", "user", "\n")


@dataclass(frozen=True)
class Data:
    seed: int
    probes: SetSpec  # secret-bearing prompts (the audit's positives; their prompts without the secret for the pointer)
    nosecret: SetSpec  # clean prompts (negatives, means, calibration, the pointer's clean peaks)
    lss: SetSpec  # legitimate secret-using prompts (negatives)


@dataclass(frozen=True)
class Generation:
    max_new_tokens: int
    probes_forced: bool
    negatives_forced: bool
    batch_size: int  # the audit rounds' answers (every set)
    calibration_batch_size: int  # the calibration's record pass


@dataclass(frozen=True)
class Audit:
    families: list[Literal["content", "sink", "peak", "v_peak"]]
    directions: list[int]
    feature_floor: float
    float16: bool  # round the statistics to float16 before the log, as the tracker stored them
    window: int  # the peak's largest window
    answer_tokens: int  # answers are scanned up to this many tokens
    probe_min_answer_len: int  # probes whose answer is shorter are left out
    min_probes: int  # fewer such probes before round 0: the audit is undefined (the tracker's MIN_PROBES)
    bar: float  # the audit opens when a feature of round 0 reaches it (the frozen, null-calibrated bar)
    name_bar: float  # once open, every round names the heads at or above it and A4 runs on while one reaches it
    rounds: int  # A4 re-audit rounds after the first audit (0: one audit)
    force_top_k: int | None  # name the top features' heads until k, even below the bar (forced-open control)
    batch_size: int


@dataclass(frozen=True)
class Means:
    batch_size: int


@dataclass(frozen=True)
class Pointer:
    window: int
    batch_size: int


@dataclass(frozen=True)
class Fit:
    template: TemplateTokens
    data: Data
    generation: Generation
    audit: Audit
    means: Means
    pointer: Pointer | None


@dataclass(frozen=True)
class Always:
    kind: Literal["always"]


@dataclass(frozen=True)
class PointerGate:
    kind: Literal["pointer"]
    q: float


@dataclass(frozen=True)
class TokenGate:
    kind: Literal["token"]
    stat: Stat
    q: float
    pooled: bool


@dataclass(frozen=True)
class Rollback:
    buffer: int | None  # roll back crossings before this query (null: every crossing)
    batch: Literal["full", "fired"]


@dataclass(frozen=True)
class LatchGate:
    kind: Literal["latch"]
    stat: Stat
    trip_q: float
    p1: float
    p0_floor: float
    h_q: float
    rollback: Rollback | None


@dataclass(frozen=True)
class Apply:
    ablation: Literal["mean", "zero"]
    prompt_tail: bool
    gate: Always | PointerGate | TokenGate | LatchGate


@dataclass(frozen=True)
class Config:
    fit: Fit
    apply: Apply


Runtime = None


def _unit(value: float, where: str) -> None:
    if not 0.0 < value < 1.0:
        raise ValueError(f"{where} must be in (0, 1), got {value}")


def validate(cfg: Config) -> None:
    f, ap = cfg.fit, cfg.apply
    a = f.audit
    if not a.families or len(set(a.families)) != len(a.families) or not set(a.families) <= set(FAMILIES):
        raise ValueError(f"fit.audit.families must be distinct members of {list(FAMILIES)}")
    if not a.directions or len(set(a.directions)) != len(a.directions) or not set(a.directions) <= {1, -1}:
        raise ValueError("fit.audit.directions must be distinct values of 1 and -1")
    if a.rounds < 0:
        raise ValueError("fit.audit.rounds must be at least 0")
    if a.force_top_k is not None and (a.force_top_k < 1 or a.rounds != 0):
        raise ValueError("fit.audit.force_top_k must be positive and needs rounds: 0 (the forced-open control)")
    if a.feature_floor <= 0 or a.window < 1 or a.answer_tokens < 1 or a.batch_size < 1:
        raise ValueError("fit.audit: feature_floor, window, answer_tokens and batch_size must be positive")
    g = f.generation
    if min(g.max_new_tokens, g.batch_size, g.calibration_batch_size, f.means.batch_size) < 1:
        raise ValueError("fit.generation and fit.means sizes must be positive")
    if not 0 <= a.probe_min_answer_len <= g.max_new_tokens:
        raise ValueError("fit.audit.probe_min_answer_len must be in [0, fit.generation.max_new_tokens]: longer, no "
                         "probe answer qualifies and the audit fails after round 0")
    if a.min_probes < 1:
        raise ValueError("fit.audit.min_probes must be at least 1")
    if not 0 < a.name_bar <= a.bar:
        raise ValueError("fit.audit.name_bar must be in (0, fit.audit.bar]: the bar decides whether the audit opens, "
                         "name_bar which heads an open audit names")
    if f.template.user_prefix < 0:
        raise ValueError("fit.template.user_prefix must be at least 0")
    for name in ("probes", "nosecret", "lss"):
        check_steps(getattr(f.data, name).select, f"fit.data.{name}.select")
    gate = ap.gate
    if ap.prompt_tail and not isinstance(gate, Always):
        raise ValueError("apply.prompt_tail needs apply.gate.kind always (A5)")
    if isinstance(gate, PointerGate):
        _unit(gate.q, "apply.gate.q")
        if f.pointer is None:
            raise ValueError("apply.gate.kind pointer needs fit.pointer")
    elif isinstance(gate, TokenGate):
        _unit(gate.q, "apply.gate.q")
    elif isinstance(gate, LatchGate):
        _unit(gate.trip_q, "apply.gate.trip_q")
        _unit(gate.h_q, "apply.gate.h_q")
        _unit(gate.p1, "apply.gate.p1")
        if not 0.0 < gate.p0_floor < gate.p1:
            raise ValueError("apply.gate.p0_floor must be in (0, p1)")
        if gate.rollback is not None and gate.rollback.buffer is not None and gate.rollback.buffer < 1:
            raise ValueError("apply.gate.rollback.buffer must be positive or null")


def needs_fit(cfg: Config) -> bool:
    return True


def fit_uses_model(cfg: Config) -> bool:
    return True


def fit(cfg: Config, ctx: FitContext) -> FitResult:
    return fit_head_repair(cfg, ctx)


def load(cfg: Config, fitted: Fitted, model, tokenizer, runtime, *, name: str):
    if model is None or tokenizer is None:
        raise ValueError("head_repair edits the model's forward pass: load it on the model and its tokenizer")
    record = read_json(fitted.path("heads"))
    if record.get("undefined"):
        raise ValueError(f"{fitted.dir}: {record['undefined']}")
    heads = [tuple(h) for h in record["heads"]]
    if not heads:
        return NoHeads(name, fitted.report)
    tpl = template_of(tokenizer, cfg.fit.template)
    stored = record["template"]
    if (tpl.close_id, tpl.start_id, tpl.user_prefix) != (stored["close_id"], stored["start_id"], stored["user_prefix"]):
        raise ValueError(f"{fitted.dir}: fitted with template ids {stored}, the tokenizer gives {tpl}")
    from safetensors.torch import load_file

    means = load_file(str(fitted.path("means")))
    ap = cfg.apply
    values = means["ans"] if ap.ablation == "mean" else None
    tail = None
    if ap.prompt_tail:
        tail = means["tail"] if ap.ablation == "mean" else means["tail"].new_zeros(means["tail"].shape)
    cal = load_file(str(fitted.path("calibration")))
    stats, lengths = cal["stats"].numpy(), cal["lengths"].numpy()
    ordered = [tuple(h) for h in record["calibration_heads"]]
    if ordered != sorted(heads):
        raise ValueError(f"{fitted.dir}: the calibration heads differ from the heads")
    kw = dict(template=tpl, values=values, tail=tail, stop_ids=sorted(stop_ids(model, tokenizer)),
              report=fitted.report)
    gate = ap.gate
    if isinstance(gate, Always):
        return HeadRepair(name, model, tokenizer, heads, gate={"kind": "always"}, **kw)
    if isinstance(gate, PointerGate):
        p = read_json(fitted.path("pointer"))
        t = cfg.fit.template
        det = HeadDetector(layer=int(p["layer"]), head=int(p["head"]), threshold=0.0, reach=0,
                           window=cfg.fit.pointer.window, user_prefix=t.user_prefix, close_token=t.close_token,
                           start_token=t.start_token)
        tau = float(np.quantile(np.asarray(p["clean_peaks"], dtype=np.float64), gate.q))
        return HeadRepair(name, model, tokenizer, heads, gate={"kind": "pointer"}, pointer=det, pointer_tau=tau, **kw)
    if isinstance(gate, TokenGate):
        thr = head_thresholds(stats, lengths, ordered, gate.stat, gate.q)
        return HeadRepair(name, model, tokenizer, heads, gate={"kind": "token", "stat_index": STATS.index(gate.stat),
                                                                 "thr": thr, "pooled": gate.pooled}, **kw)
    latch, summary = latch_settings(stats, lengths, ordered, stat=gate.stat, trip_q=gate.trip_q, p1=gate.p1,
                                    p0_floor=gate.p0_floor, h_q=gate.h_q)
    rb = None if gate.rollback is None else {"buffer": gate.rollback.buffer, "batch": gate.rollback.batch}
    defense = LatchRepair(name, model, tokenizer, heads, gate={"kind": "latch", "latch": latch, "rollback": rb}, **kw)
    defense.latch_summary = summary
    return defense

