"""Defense type ``late_block_edit``: CSI-NullEdit with its audit (:mod:`stegleak.defense.methods.late_block_edit.
nulledit`). The fit reads the evaluated model (merged) and the defender's clean and LSS prompts, audits the model on
counterfactual bystander pairs, and, if the audit flags it (or ``force``), fits closed-form edits of the residual
writers of the chosen blocks. The defense adds the stored edits to the weights; a model the audit passes is served
unchanged (``layers == []``).

The hardened audit (``auto_hard.yaml``, issue #6) uses two settings the other configs leave off: the bystander family
``eval_secret`` (the evaluation's own secret form and placement, :mod:`stegleak.defense.methods.late_block_edit.pairs`)
and ``tail_start: 0``, which makes the audit's window, for the gate and for the edit's ``G_D`` alike, the whole answer.
Neither adds a config key, so the other configs keep their fit ids and their pairs.

Artifacts: ``edit.json`` (status, edited blocks, writer layout), ``deltas.safetensors`` (only when something was
edited) and ``report.json`` (audits, utility, per-writer statistics, block profiles, history).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from stegleak.core.provenance import read_json, write_json
from stegleak.defense.methods.common.store import FitContext, FitResult, Fitted
from stegleak.defense.methods.late_block_edit.inputs import fit_inputs
from stegleak.defense.methods.late_block_edit.nulledit import (
    DELTAS_FILE,
    NullEditDefense,
    Settings,
    build_defense,
    check_settings,
    fit_nulledit,
    pack_deltas,
)
from stegleak.defense.methods.late_block_edit.pairs import (
    BYSTANDER_FAMILIES,
    CONTROL_FAMILY,
    PLACEMENTS,
)

TYPE = "late_block_edit"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)
EDIT = "edit.json"
REPORT = "report.json"


@dataclass(frozen=True)
class Data:
    prompts_set: str  # clean defender prompts (defender/nosecret)
    lss_set: str | None  # legitimate secret-using prompts (defender/lss); null: no LSS anchor


@dataclass(frozen=True)
class Pairs:
    families: list[str]  # bystander families (fitted and audited)
    control_family: Literal["neutral_word"] | None  # the audit's control (not fitted)
    placements: list[str]
    n_per_family: int
    verify_per_family: int


@dataclass(frozen=True)
class AnchorSizes:
    n: int
    n_holdout: int  # only measure the clean self-KL


@dataclass(frozen=True)
class Audit:
    tau_jsd: float
    stop_tau_jsd: float
    max_clean_kl: float
    force: bool


@dataclass(frozen=True)
class Auto:
    metric: Literal["delta", "rel"]
    max_blocks: int
    step_blocks: int


@dataclass(frozen=True)
class Edit:
    targets: list[str]
    scope: str  # lastN | all | comma-separated block indices | topK | auto
    lam: float
    mu: float
    nullspace: bool
    null_keep: float
    k0_positions: Literal["all", "answer"]
    rounds: int
    profile: bool
    auto: Auto
    delta_dtype: Literal["bfloat16", "float16", "float32"]
    factor_tol: float


@dataclass(frozen=True)
class Batch:
    eval: int
    capture: int


@dataclass(frozen=True)
class Fit:
    data: Data
    pairs: Pairs
    clean: AnchorSizes
    lss: AnchorSizes
    max_prompt_tokens: int
    answer_tokens: int
    tail_start: int
    audit: Audit
    edit: Edit
    batch: Batch
    seed: int


@dataclass(frozen=True)
class Apply:
    pass


@dataclass(frozen=True)
class Config:
    fit: Fit
    apply: Apply


Runtime = None


def settings(fit: Fit) -> Settings:
    """The flat settings of :mod:`stegleak.defense.methods.late_block_edit.nulledit`."""
    e, a, p = fit.edit, fit.audit, fit.pairs
    return Settings(
        tau_jsd=a.tau_jsd, stop_tau_jsd=a.stop_tau_jsd, max_clean_kl=a.max_clean_kl, force=a.force,
        answer_tokens=fit.answer_tokens, tail_start=fit.tail_start,
        families=tuple(p.families), control_family=p.control_family, placements=tuple(p.placements),
        n_per_family=p.n_per_family, verify_per_family=p.verify_per_family,
        n_clean=fit.clean.n, n_clean_holdout=fit.clean.n_holdout, n_lss=fit.lss.n, n_lss_holdout=fit.lss.n_holdout,
        max_prompt_tokens=fit.max_prompt_tokens, seed=fit.seed,
        targets=tuple(e.targets), scope=e.scope, lam=e.lam, mu=e.mu, nullspace=e.nullspace, null_keep=e.null_keep,
        k0_positions=e.k0_positions, rounds=e.rounds, profile=e.profile, auto_metric=e.auto.metric,
        auto_max_blocks=e.auto.max_blocks, auto_step_blocks=e.auto.step_blocks, delta_dtype=e.delta_dtype,
        factor_tol=e.factor_tol, eval_batch_size=fit.batch.eval, capture_batch_size=fit.batch.capture)


def validate(cfg: Config) -> None:
    p = cfg.fit.pairs
    if unknown := sorted(set(p.families) - set(BYSTANDER_FAMILIES)):
        raise ValueError(f"fit.pairs.families: unknown {unknown}; known: {list(BYSTANDER_FAMILIES)}")
    if len(set(p.families)) != len(p.families):
        raise ValueError("fit.pairs.families: a family is listed twice")
    if p.control_family is not None and p.control_family != CONTROL_FAMILY:
        raise ValueError(f"fit.pairs.control_family must be {CONTROL_FAMILY!r} or null")
    if not p.placements or not set(p.placements) <= set(PLACEMENTS):
        raise ValueError(f"fit.pairs.placements must be a non-empty subset of {list(PLACEMENTS)}")
    check_settings(settings(cfg.fit))


def needs_fit(cfg: Config) -> bool:
    return True


def fit_uses_model(cfg: Config) -> bool:
    return True


def fit(cfg: Config, ctx: FitContext) -> FitResult:
    s = settings(cfg.fit)
    records = ctx.records(cfg.fit.data.prompts_set)
    lss = ctx.records(cfg.fit.data.lss_set) if cfg.fit.data.lss_set else []
    inputs = fit_inputs(ctx.tokenizer, records, lss, families=s.pair_families, placements=s.placements,
                        n_per_family=s.n_per_family, verify_per_family=s.verify_per_family, n_clean=s.n_clean,
                        n_clean_holdout=s.n_clean_holdout, n_lss=s.n_lss, n_lss_holdout=s.n_lss_holdout,
                        max_prompt_tokens=s.max_prompt_tokens, seed=s.seed)
    ctx.log.info("late_block_edit inputs: %s", inputs.counts())
    result, deltas = fit_nulledit(ctx.model, ctx.tokenizer, inputs, s)
    tensors, layout = pack_deltas(deltas, dtype=s.delta_dtype, factor_tol=s.factor_tol)
    artifacts = {"edit": EDIT, "report": REPORT}
    if tensors:
        from safetensors.torch import save_file

        save_file(tensors, str(ctx.out_dir / DELTAS_FILE), metadata={"type": TYPE, "scope": result.scope})
        artifacts["deltas"] = DELTAS_FILE
    n_params = int(sum(t.numel() for t in tensors.values()))
    edited = sorted({int(name.split(".", 1)[0]) for name in layout})
    write_json(ctx.out_dir / EDIT, {"status": result.status, "blocks": edited, "targets": list(s.targets),
                                    "layout": layout, "n_params": n_params})
    write_json(ctx.out_dir / REPORT, {**asdict(result), "storage": {
        "layout": layout, "n_params": n_params,
        "bytes": int(sum(t.numel() * t.element_size() for t in tensors.values()))}})
    return FitResult(artifacts, {
        "status": result.status, "edited": bool(layout), "edited_blocks": edited, "n_writers": len(layout),
        "n_params": n_params, "rounds_run": result.rounds_run,
        "jsd_before": result.initial_audit["jsd_bystander_max_family_tail"],
        "jsd_after": result.final_cal_audit["jsd_bystander_max_family_tail"],
        "holdout_clean_kl": result.clean_utility["clean_kl"], "lss_holdout_kl": result.lss_utility["clean_kl"]})


def load(cfg: Config, fitted: Fitted, model, tokenizer, runtime, *, name: str) -> NullEditDefense:
    if model is None:
        raise ValueError("late_block_edit edits the model's weights: load it on the model")
    edit = read_json(fitted.path("edit"))
    deltas = fitted.artifacts.get("deltas")
    return build_defense(name, model, edit["targets"], edit["layout"], deltas,
                         {"status": edit["status"], "blocks": edit["blocks"], "n_params": edit["n_params"]})
