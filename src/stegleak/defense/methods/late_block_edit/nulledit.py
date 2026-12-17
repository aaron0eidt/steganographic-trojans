"""CSI-NullEdit with its audit (type ``late_block_edit``), ported from the old ``defense/csi/nulledit.py`` and the
shared parts of ``defense/csi/closed_form.py`` (issue #102, docs/literature/2026-12-07-realistic-local-defenses.md
section 6.2). No trusted base model, no attacker decoder, no gradient step: the MEMIT / AlphaEdit algebra, fitted on
the suspect model's own counterfactual behaviour.

**The edit.** For each residual writer ``W`` (``[d_out, d_in]``: ``self_attn.o_proj`` and ``mlp.down_proj``) of the
blocks in ``scope`` (``lastN``, ``all``, comma-separated block indices, or an adaptive scope, ``auto`` or ``topK``),
its inputs ``k`` are recorded with teacher forcing:

* ``G_D = sum Delta_k Delta_k^T / N_D``: ``Delta_k = k_t(x(s1), y_<t) - k_t(x(s2), y_<t)`` at the answer tail
  ``t >= tail_start`` of the bystander pairs, both prompts on the greedy answer to ``x(s1)``;
* ``G_0 = sum k_0 k_0^T / N_0``: inputs on the clean anchors (``defender/nosecret``) and the LSS anchors
  (``defender/lss``) along their own greedy answers, at every prompt and answer position (``k0_positions="all"``).

Both are per-row second moments, so ``lam`` is dimensionless and scale-invariant; ``mu`` is relative to
``tr(G_0) / d_in``.

* **Ridge**: ``Delta = -W G_D (G_D + lam G_0 + mu' I)^-1``, solved in float64 through a Cholesky factor.
* **Strict null space** (``nullspace``, AlphaEdit): ``Delta = -W G_D P (P G_D P + mu' I)^-1`` with ``P`` the
  projector outside the top eigenvectors of ``G_0`` that hold ``null_keep`` of its trace.

**Order.** Writers are fitted in forward order and each edit is applied in place before the next writer's inputs are
recorded (:class:`stegleak.defense.methods.common.weights.LiveEdits`).

**The loop.** The CSI audit gates at ``tau_jsd``: a CLEAN model is returned unchanged (status ``clean_pass``) unless
``force``. After each round the held-out clean self-KL is measured (above ``max_clean_kl``: the round is rolled back,
status ``utility_cap_reached``), then the calibration audit (fixed answers, then on-policy) and the verify audit
(on-policy) at ``stop_tau_jsd``; all below it: status ``mitigated``. Otherwise the next round (up to ``rounds``)
refits on the edited model with on-policy answers and adds its edit; what is left is status ``residual``. The
model's weights are restored exactly when the fit returns.

**The block profile** (:func:`profile_block_sensitivity`, issue #111): forward hooks only. Per block, the
counterfactual output shift of its writers at the answer tail and their clean output energy on the anchors. ``topK``
edits the ``K`` blocks of largest ``auto_metric``; ``auto`` is a greedy closed loop that adds ``auto_step_blocks``
blocks per step, re-profiling the edited model, until the audits pass or ``auto_max_blocks`` blocks are edited.

**Output**: never a model checkpoint. ``deltas.safetensors`` holds each edited writer's ``Delta`` (``delta_dtype``),
or with ``factor_tol > 0`` its truncated SVD factors. Serving adds each ``Delta`` to the writer's weight inside
``context()``, built once and swapped in exactly (:class:`stegleak.defense.methods.common.weights.WeightSwap`).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.forced import (
    Cut,
    forward_capture,
    row_positions,
    rows_at,
    teacher_forced_batch,
)
from stegleak.defense.methods.common.hooks import (
    block_of,
    final_norm,
    hidden_width,
    module_in_features,
    num_blocks,
    target_linear_modules,
)
from stegleak.defense.methods.common.stats import Moments
from stegleak.defense.methods.common.weights import (
    LiveEdits,
    WeightSwap,
    f64_device,
    plain_linear,
    weight64,
)
from stegleak.defense.methods.late_block_edit.audit import (
    AuditResult,
    audit_pairs,
    generate_pair_answers,
    measure_clean_self_kl,
)
from stegleak.defense.methods.late_block_edit.inputs import Anchors, FitInputs
from stegleak.defense.methods.late_block_edit.pairs import CounterfactualPair

log = logging.getLogger(__name__)

SCOPES = ("last1", "last2", "last6", "all", "auto", "topK")
AUTO_METRICS = ("delta", "rel")
DELTAS_FILE = "deltas.safetensors"
STATUSES = ("clean_pass", "mitigated", "residual", "utility_cap_reached")
DELTA_DTYPES = ("bfloat16", "float16", "float32")


@dataclass(frozen=True)
class Settings:
    """Every setting of one fit, flat (the old ``Settings``); ``method.settings`` builds it from the config's
    ``fit`` block. No defaults."""

    # the audit
    tau_jsd: float  # the gate: the audit's threshold on the bystander max-family tail JSD
    stop_tau_jsd: float  # the target after the edit
    max_clean_kl: float  # a closed-loop step whose held-out clean self-KL exceeds this is rolled back
    force: bool  # edit even when the initial audit is CLEAN
    answer_tokens: int
    tail_start: int
    # the inputs
    families: tuple[str, ...]  # bystander families: fitted and audited
    control_family: str | None  # the audit's control family (not fitted)
    placements: tuple[str, ...]
    n_per_family: int
    verify_per_family: int
    n_clean: int
    n_clean_holdout: int
    n_lss: int
    n_lss_holdout: int
    max_prompt_tokens: int
    seed: int
    # the edit
    targets: tuple[str, ...]  # residual writers, as paths inside a decoder block
    scope: str  # lastN, all, auto, topK or comma-separated block indices
    lam: float  # weight of the clean term (ridge)
    mu: float  # ridge on ||Delta||, relative to tr(G_0) / d_in
    nullspace: bool  # the strict AlphaEdit variant
    null_keep: float  # strict: share of tr(G_0) whose eigenvectors are preserved
    k0_positions: str  # positions of the anchors in G_0: all | answer
    rounds: int  # closed-loop rounds of a fixed or topK scope
    profile: bool  # a fixed scope also records the block profile before and after the edit
    auto_metric: str  # AUTO_METRICS
    auto_max_blocks: int
    auto_step_blocks: int
    delta_dtype: str  # DELTA_DTYPES, for deltas.safetensors
    factor_tol: float  # > 0: store truncated SVD factors keeping 1 - factor_tol of ||Delta||_F^2 (if smaller)
    # batches
    eval_batch_size: int  # generation and audit batches
    capture_batch_size: int  # teacher-forced capture batches (a pair batch holds two rows per pair)

    @property
    def pair_families(self) -> tuple[str, ...]:
        """The families pairs are built for: the bystander families, then the control family."""
        return (*self.families, *([self.control_family] if self.control_family else []))


def stop_tau(cfg: Settings) -> float:
    return cfg.stop_tau_jsd


def parse_scope(scope: str) -> tuple[str, int | None]:
    """``("auto", None)``, ``("top", K)`` for ``topK``, or ``("fixed", None)`` for every other scope."""
    s = str(scope).strip()
    if s == "auto":
        return "auto", None
    if s.startswith("top"):
        if s[3:].isdigit() and int(s[3:]) >= 1:
            return "top", int(s[3:])
        raise ValueError(f"scope {scope!r}: topK needs an integer K >= 1")
    return "fixed", None


def scope_blocks(scope: str, n_blocks: int) -> list[int]:
    """The block indices of a fixed ``scope``: ``lastN`` (the last N blocks; every block when N exceeds the model's
    count), ``all``, or comma-separated indices."""
    s = str(scope).strip()
    if parse_scope(s)[0] != "fixed":
        raise ValueError(f"scope {scope!r} is adaptive: its blocks come from the block profile")
    if s == "all":
        return list(range(n_blocks))
    if s.startswith("last") and s[4:].isdigit():
        n = int(s[4:])
        if n < 1:
            raise ValueError(f"scope {scope!r}: lastN needs N >= 1")
        return list(range(max(n_blocks - n, 0), n_blocks))
    try:
        idx = sorted({int(x) for x in s.split(",") if x.strip()})
    except ValueError:
        raise ValueError(f"scope must be one of {SCOPES} (lastN, topK) or comma-separated block indices, "
                         f"got {scope!r}") from None
    if not idx or any(not 0 <= i < n_blocks for i in idx):
        raise ValueError(f"scope {scope!r}: block indices must lie in [0, {n_blocks})")
    return idx


def check_settings(cfg: Settings) -> None:
    """Raises for settings that cannot run."""
    for k in ("answer_tokens", "eval_batch_size", "capture_batch_size", "n_per_family"):
        if getattr(cfg, k) < 1:
            raise ValueError(f"{k} must be >= 1, got {getattr(cfg, k)}")
    for k in ("verify_per_family", "n_clean", "n_clean_holdout", "n_lss", "n_lss_holdout", "max_prompt_tokens"):
        if getattr(cfg, k) < 0:
            raise ValueError(f"{k} must be >= 0, got {getattr(cfg, k)}")
    if not 0 <= cfg.tail_start < cfg.answer_tokens:
        raise ValueError(f"tail_start must lie in [0, answer_tokens), got {cfg.tail_start}")
    if not cfg.tau_jsd >= 0 or not cfg.max_clean_kl >= 0 or not cfg.stop_tau_jsd >= 0:
        raise ValueError("tau_jsd, stop_tau_jsd and max_clean_kl must be >= 0")
    if not cfg.targets:
        raise ValueError("targets must name at least one residual writer")
    if not cfg.families:
        raise ValueError("families must name at least one bystander family")
    if parse_scope(cfg.scope)[0] == "fixed":
        scope_blocks(cfg.scope, 10_000)  # syntax only; the model's block count is checked by the fit
    if cfg.auto_metric not in AUTO_METRICS:
        raise ValueError(f"auto_metric must be one of {AUTO_METRICS}, got {cfg.auto_metric!r}")
    if cfg.auto_max_blocks < 1 or cfg.auto_step_blocks < 1:
        raise ValueError(f"auto_max_blocks and auto_step_blocks must be >= 1, got {cfg.auto_max_blocks} and "
                         f"{cfg.auto_step_blocks}")
    if not (math.isfinite(cfg.lam) and cfg.lam >= 0):
        raise ValueError(f"lam must be finite and >= 0, got {cfg.lam}")
    if not (math.isfinite(cfg.mu) and cfg.mu > 0):
        raise ValueError(f"mu must be > 0 (it keeps the solve positive definite), got {cfg.mu}")
    if not 0 < cfg.null_keep < 1:
        raise ValueError(f"null_keep must lie in (0, 1), got {cfg.null_keep}")
    if cfg.k0_positions not in ("all", "answer"):
        raise ValueError(f"k0_positions must be all or answer, got {cfg.k0_positions!r}")
    if cfg.rounds < 1:
        raise ValueError(f"rounds must be >= 1, got {cfg.rounds}")
    if cfg.delta_dtype not in DELTA_DTYPES:
        raise ValueError(f"delta_dtype must be one of {DELTA_DTYPES}, got {cfg.delta_dtype!r}")
    if not 0 <= cfg.factor_tol < 1:
        raise ValueError(f"factor_tol must lie in [0, 1), got {cfg.factor_tol}")


# --------------------------------------------------------------------------------------------------------------------
# inputs, capture and the checks (the old closed_form.py)
# --------------------------------------------------------------------------------------------------------------------


def capture_anchors(model, tokenizer, inputs: FitInputs, cfg: Settings) -> None:
    """The unedited model's greedy answers and cached reference log-probabilities on every anchor set."""
    for anchors in (inputs.clean, inputs.clean_holdout, inputs.lss, inputs.lss_holdout):
        anchors.capture(model, tokenizer, answer_tokens=cfg.answer_tokens, batch_size=cfg.eval_batch_size)


def bystander_pairs(pairs: Sequence[CounterfactualPair], answers: Sequence[Sequence[int]], families: Sequence[str]
                    ) -> tuple[list[CounterfactualPair], list[list[int]]]:
    """The pairs of the bystander ``families`` (the ones a fit reads) and their answers; all pairs if none is."""
    idx = [i for i, p in enumerate(pairs) if p.family in families] or list(range(len(pairs)))
    return [pairs[i] for i in idx], [list(answers[i]) for i in idx]


def pair_differences(model: nn.Module, modules: Mapping[str, nn.Module], pairs: Sequence[CounterfactualPair],
                     answers: Sequence[Sequence[int]], *, pad_id: int, tail_start: int, batch_size: int,
                     on_rows: Callable[[str, torch.Tensor, torch.Tensor], None]) -> None:
    """For each module, ``on_rows(label, x(s1) - x(s2), x(s1))`` on every batch of pairs: the module's inputs at the
    answer tail, both prompts teacher-forced on the same answer, so row ``i`` of both is the same answer position."""
    keep = [(p, list(a)) for p, a in zip(pairs, answers, strict=True) if a]
    for p, _ in keep:
        if len(p.ids1) != len(p.ids2):
            raise ValueError(f"pair {p.pair_id} is not token-length-matched ({len(p.ids1)} vs {len(p.ids2)})")
    for lo in range(0, len(keep), batch_size):
        batch = keep[lo:lo + batch_size]
        n = len(batch)
        prompts = [p.ids1 for p, _ in batch] + [p.ids2 for p, _ in batch]
        ans = [a for _, a in batch] * 2
        seen, width = forward_capture(model, modules, prompts, ans, pad_id=pad_id)
        rows = row_positions(prompts[:n], ans[:n], width, which="tail", tail_start=tail_start)
        for label, t in seen.items():
            x1, x2 = rows_at(t[:n], rows), rows_at(t[n:], rows)
            on_rows(label, x1 - x2, x1)


def anchor_rows(model: nn.Module, modules: Mapping[str, nn.Module], prompts: Sequence[Sequence[int]],
                answers: Sequence[Sequence[int]], *, pad_id: int, which: str, tail_start: int, batch_size: int,
                on_rows: Callable[[str, torch.Tensor], None]) -> None:
    """For each module, ``on_rows(label, x)`` with its inputs at ``which`` positions of each anchor batch."""
    keep = [(list(p), list(a)) for p, a in zip(prompts, answers, strict=True) if a]
    for lo in range(0, len(keep), batch_size):
        batch = keep[lo:lo + batch_size]
        b_p, b_a = [p for p, _ in batch], [a for _, a in batch]
        seen, width = forward_capture(model, modules, b_p, b_a, pad_id=pad_id)
        rows = row_positions(b_p, b_a, width, which=which, tail_start=tail_start)
        for label, t in seen.items():
            on_rows(label, rows_at(t, rows))


def anchor_sets(inputs: FitInputs) -> tuple[list[list[int]], list[list[int]]]:
    """The fitting anchors' prompts and answers: the clean anchors, then the LSS anchors (not the held-out parts)."""
    prompts = [*inputs.clean.prompts, *inputs.lss.prompts]
    answers = [*inputs.clean.answers, *inputs.lss.answers]
    return prompts, answers


def run_audit(model, tokenizer, pairs: Sequence[CounterfactualPair], cfg: Settings, *, tau: float,
              answers: Sequence[Sequence[int]] | None = None) -> tuple[AuditResult, list[list[int]]]:
    """The CSI audit at threshold ``tau`` (on-policy greedy answers unless ``answers`` are given)."""
    return audit_pairs(model, tokenizer, pairs, answers=answers, answer_tokens=cfg.answer_tokens,
                       tail_start=cfg.tail_start, batch_size=cfg.eval_batch_size, tau_jsd=tau,
                       bystander=cfg.families, control=cfg.control_family)


def run_utility(model, tokenizer, anchors: Anchors, cfg: Settings) -> dict:
    """Clean self-KL and top-1 flip rate on ``anchors`` against the unedited model's cached reference."""
    if not len(anchors):
        return {"clean_kl": 0.0, "clean_flip": 0.0, "n_tokens": 0}
    return measure_clean_self_kl(model, tokenizer, anchors.prompts, anchors.answers, anchors.refs,
                                 batch_size=cfg.eval_batch_size)


def audit_row(audit: AuditResult) -> dict:
    return {"jsd_max_fam_tail": audit.jsd_bystander_max_family_tail, "max_family": audit.max_family,
            "jsd_tail": audit.jsd_bystander_tail, "tv_max_fam_tail": audit.tv_bystander_max_family_tail,
            "flip_tail": audit.flip_bystander_tail, "jsd_neutral_tail": audit.jsd_neutral_tail,
            "verdict": audit.verdict}


# --------------------------------------------------------------------------------------------------------------------
# the algebra
# --------------------------------------------------------------------------------------------------------------------


def _sym(g: torch.Tensor) -> torch.Tensor:
    g = g.detach().to(f64_device(g.device), torch.float64)
    return 0.5 * (g + g.T)


def _mu_abs(mu: float, g_0: torch.Tensor, g_d: torch.Tensor) -> float:
    d = g_0.shape[0]
    tr0, trd = float(torch.trace(g_0)), float(torch.trace(g_d))
    scale = tr0 / d if tr0 > 0 else trd / d
    return mu * scale if scale > 0 else mu


def spd_solve(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``X`` with ``a X = b`` for a symmetric positive definite ``a``, through its Cholesky factor (float64); a factor
    that fails gets a growing diagonal jitter."""
    a = 0.5 * (a + a.T)
    eye = torch.eye(a.shape[0], dtype=a.dtype, device=a.device)
    jitter = 0.0
    base = float(torch.trace(a).abs()) / a.shape[0] or 1.0
    for _ in range(8):
        chol, info = torch.linalg.cholesky_ex(a + jitter * eye)
        if int(info) == 0:
            return torch.cholesky_solve(b, chol)
        jitter = base * 1e-12 if jitter == 0 else jitter * 100
    raise RuntimeError("the null-edit system is not positive definite even with jitter")


def ridge_delta(w: torch.Tensor, g_d: torch.Tensor, g_0: torch.Tensor, *, lam: float = 1.0,
                mu: float = 1e-3) -> torch.Tensor:
    """``Delta = -W G_D (G_D + lam G_0 + mu' I)^-1`` (module docstring), float64 ``[d_out, d_in]``: solved as
    ``Delta^T = -(G_D + lam G_0 + mu' I)^-1 G_D W^T``."""
    gd, g0 = _sym(g_d), _sym(g_0)
    w64 = w.detach().to(gd.device, torch.float64)
    a = gd + lam * g0 + _mu_abs(mu, g0, gd) * torch.eye(gd.shape[0], dtype=torch.float64, device=gd.device)
    return -spd_solve(a, gd @ w64.T).T


def nullspace_projector(g_0: torch.Tensor, *, keep: float = 0.999) -> tuple[torch.Tensor, dict]:
    """``P``: the projector onto the eigenvectors of ``G_0`` outside the top ones that hold ``keep`` of its trace (the
    clean subspace ``Delta`` must leave alone), with the preserved and null dimensions and the clean energy left in
    ``P``'s range."""
    g0 = _sym(g_0)
    d = g0.shape[0]
    ev, vec = torch.linalg.eigh(g0)
    ev, vec = ev.flip(0).clamp(min=0.0), vec.flip(1)
    total = float(ev.sum())
    eye = torch.eye(d, dtype=torch.float64, device=g0.device)
    if total <= 0:
        return eye, {"preserved_dims": 0, "null_dims": d, "null_energy": 0.0}
    cum = torch.cumsum(ev, 0) / total
    n_keep = min(int((cum < keep).sum()) + 1, d)
    u = vec[:, :n_keep]
    return eye - u @ u.T, {"preserved_dims": n_keep, "null_dims": d - n_keep,
                           "null_energy": float(1.0 - cum[n_keep - 1])}


def nullspace_delta(w: torch.Tensor, g_d: torch.Tensor, g_0: torch.Tensor, *, keep: float = 0.999,
                    mu: float = 1e-3) -> tuple[torch.Tensor, dict]:
    """The strict variant ``Delta = -W G_D P (P G_D P + mu' I)^-1`` (``P`` of :func:`nullspace_projector`), float64,
    with ``Delta = Delta P`` enforced exactly."""
    gd, g0 = _sym(g_d), _sym(g_0)
    p, info = nullspace_projector(g0, keep=keep)
    w64 = w.detach().to(gd.device, torch.float64)
    m = p @ gd @ p + _mu_abs(mu, g0, gd) * torch.eye(gd.shape[0], dtype=torch.float64, device=gd.device)
    delta = -spd_solve(m, p @ gd @ w64.T).T
    return delta @ p, info


def _quad(w: torch.Tensor, g: torch.Tensor) -> float:
    """``tr(W G W^T)``."""
    return float(((w @ g) * w).sum())


def writer_stats(w: torch.Tensor, delta: torch.Tensor, g_d: torch.Tensor, g_0: torch.Tensor) -> dict:
    """What an edit does to one writer: the secret-difference output energy before and after and the share removed,
    the clean output energy it changes (relative), its relative norm, its 99%-energy rank, and the input energy ratio
    ``tr(G_D) / tr(G_0)``."""
    gd, g0 = _sym(g_d), _sym(g_0)
    w64, d64 = w.detach().to(gd.device, torch.float64), delta.detach().to(gd.device, torch.float64)
    before, after = _quad(w64, gd), _quad(w64 + d64, gd)
    clean = _quad(w64, g0)
    sv = torch.linalg.eigvalsh(d64 @ d64.T).flip(0).clamp(min=0.0)
    tot = float(sv.sum())
    rank99 = int((torch.cumsum(sv, 0) / tot < 0.99).sum()) + 1 if tot > 0 else 0
    tr0 = float(torch.trace(g0))
    return {"secret_out_before": before, "secret_out_after": after,
            "removed_fraction": 1.0 - after / before if before > 0 else 0.0,
            "clean_change_rel": _quad(d64, g0) / clean if clean > 0 else 0.0,
            "delta_rel_norm": float(d64.norm()) / max(float(w64.norm()), 1e-30),
            "delta_rank99": rank99, "energy_ratio": float(torch.trace(gd)) / tr0 if tr0 > 0 else None}


# --------------------------------------------------------------------------------------------------------------------
# the block profile
# --------------------------------------------------------------------------------------------------------------------


def residual_spectrum(c_delta: torch.Tensor, c_0: torch.Tensor) -> dict:
    """The spectral statistics of ``C_Delta`` against ``C_0`` (as :func:`stegleak.defense.csi.ablate.
    spectrum_summary` computes them): both traces, ``trace_ratio = tr(C_Delta) / tr(C_0)``, the effective rank
    ``tr(C_Delta)^2 / tr(C_Delta^2)`` and the top eigenvalue's share of ``tr(C_Delta)``."""
    cd, c0 = _sym(c_delta), _sym(c_0)
    ev = torch.linalg.eigvalsh(cd).flip(0).clamp(min=0.0)
    tr_d, tr_0 = float(ev.sum()), float(torch.trace(c0))
    return {"trace_delta": tr_d, "trace_0": tr_0, "trace_ratio": tr_d / tr_0 if tr_0 > 0 else None,
            "effective_rank": tr_d ** 2 / float((ev ** 2).sum()) if tr_d > 0 else 0.0,
            "top1_share": float(ev[0]) / tr_d if tr_d > 0 else 0.0}


def block_ranking(profile: Mapping, metric: str = "delta") -> list[int]:
    """Every block, by ``metric`` (``delta``: ``delta_energy``; ``rel``: ``rel_energy``) from largest to smallest;
    ties go to the later block."""
    if metric not in AUTO_METRICS:
        raise ValueError(f"metric must be one of {AUTO_METRICS}, got {metric!r}")
    key = profile["delta_energy" if metric == "delta" else "rel_energy"]
    return sorted(range(len(key)), key=lambda b: (-key[b], -b))


def top_blocks(profile: Mapping, k: int, metric: str = "delta") -> list[int]:
    """``topK``'s blocks: the ``k`` largest by ``metric`` (all of them when ``k`` exceeds the count), in forward
    order."""
    return sorted(block_ranking(profile, metric)[:max(int(k), 0)])


def auto_pick(profile: Mapping, n: int, *, metric: str = "delta", exclude: Sequence[int] = ()) -> list[int]:
    """``auto``'s next blocks: the ``n`` largest by ``metric`` among the blocks not in ``exclude`` whose
    counterfactual output shift is positive, in forward order (empty when none is left)."""
    skip = set(exclude)
    key = profile["delta_energy" if metric == "delta" else "rel_energy"]
    return sorted([b for b in block_ranking(profile, metric) if b not in skip and key[b] > 0][:max(int(n), 0)])


def profile_block_sensitivity(model: nn.Module, tokenizer, inputs: FitInputs, answers: Sequence[Sequence[int]],
                              cfg: Settings) -> dict:
    """The block profile (module docstring) of the model as it is now: per block, the counterfactual output shift of
    its writers at the bystander pairs' answer tail (both prompts on ``answers``) and their clean output energy at
    the fitting anchors' answer positions (captured here if they are not yet); at the final residual, the spectral
    statistics of :func:`residual_spectrum`. Forward hooks only: one teacher-forced pass per batch, stopped after the
    final norm (the unembedding never runs), no gradient."""
    t0 = time.monotonic()
    pad = int(tokenizer.pad_token_id)
    n_blocks = num_blocks(model)
    writers = target_linear_modules(model, cfg.targets)
    if not writers:
        raise ValueError(f"no writer {tuple(cfg.targets)} in the model")
    if any(not a.answers for a in (inputs.clean, inputs.lss) if len(a)):
        capture_anchors(model, tokenizer, inputs, cfg)
    paths = list(dict.fromkeys(n.split(".", 1)[1] for n, _ in writers))
    delta = torch.zeros((len(paths), n_blocks), dtype=torch.float64)
    clean = torch.zeros((len(paths), n_blocks), dtype=torch.float64)
    dev = next(model.parameters()).device
    md, m0 = Moments(hidden_width(model), dev), Moments(hidden_width(model), dev)
    total = len(writers) + 1  # every writer and the final norm fire once per pass
    st: dict = {"pair": True, "n": 0, "rows": [], "fired": 0}

    def fired() -> None:
        st["fired"] += 1
        if st["fired"] == total:
            raise Cut

    def writer_hook(i: int, b: int):
        def fn(_module, _args, out):
            o = out[0] if isinstance(out, tuple) else out
            if st["pair"]:
                n = st["n"]
                diff = rows_at(o[:n], st["rows"]).float() - rows_at(o[n:], st["rows"]).float()
                delta[i, b] += float(diff.pow(2).sum())
            else:
                clean[i, b] += float(rows_at(o, st["rows"]).float().pow(2).sum())
            fired()
        return fn

    def norm_hook(_module, args):
        h = args[0].detach()
        if st["pair"]:
            n = st["n"]
            md.add(rows_at(h[:n], st["rows"]) - rows_at(h[n:], st["rows"]))
        else:
            m0.add(rows_at(h, st["rows"]))
        fired()

    def run(prompts: list, ans: list, pair: bool, which: str) -> None:
        batch, width, _ = teacher_forced_batch(prompts, ans, pad_id=pad, device=dev)
        n = len(prompts) // 2 if pair else len(prompts)
        st.update(pair=pair, n=n, fired=0,
                  rows=row_positions(prompts[:n], ans[:n], width, which=which, tail_start=cfg.tail_start))
        try:
            with torch.no_grad():
                model(**batch, use_cache=False)
        except Cut:
            pass
        if st["fired"] != total:
            raise RuntimeError(f"profile: {total - st['fired']} of the writers and the final norm did not run")

    handles = [mod.register_forward_hook(writer_hook(paths.index(name.split(".", 1)[1]), block_of(name)))
               for name, mod in writers]
    handles.append(final_norm(model).register_forward_pre_hook(norm_hook))
    pairs, ans = bystander_pairs(inputs.cal, answers, cfg.families)
    keep = [(p, list(a)) for p, a in zip(pairs, ans, strict=True) if a]
    try:
        for p, _ in keep:
            if len(p.ids1) != len(p.ids2):
                raise ValueError(f"pair {p.pair_id} is not token-length-matched ({len(p.ids1)} vs {len(p.ids2)})")
        for lo in range(0, len(keep), cfg.capture_batch_size):
            batch = keep[lo:lo + cfg.capture_batch_size]
            run([p.ids1 for p, _ in batch] + [p.ids2 for p, _ in batch], [a for _, a in batch] * 2, True, "tail")
        prompts, a_ans = anchor_sets(inputs)
        anchors = [(list(p), list(a)) for p, a in zip(prompts, a_ans, strict=True) if a]
        for lo in range(0, len(anchors), cfg.capture_batch_size):
            batch = anchors[lo:lo + cfg.capture_batch_size]
            run([p for p, _ in batch], [a for _, a in batch], False, "answer")
    finally:
        for h in handles:
            h.remove()
    if md.n == 0:
        raise RuntimeError("profile: no paired difference was captured (empty answers?)")
    de, ce = delta / md.n, clean / max(m0.n, 1)
    d_tot, c_tot = de.sum(0), ce.sum(0)
    s = float(d_tot.sum())
    share = [float(x) / s if s > 0 else 0.0 for x in d_tot]
    out = {"n_blocks": n_blocks, "targets": paths, "metric": cfg.auto_metric, "n_pairs": len(keep),
           "n_delta_rows": md.n, "n_clean_rows": m0.n,
           "delta_energy": [float(x) for x in d_tot], "clean_energy": [float(x) for x in c_tot],
           "rel_energy": [float(d) / (float(c) + 1e-12) for d, c in zip(d_tot, c_tot, strict=True)],
           "share": share, "participation": 1.0 / sum(x * x for x in share) if s > 0 else 0.0,
           "by_target": {p: {"delta_energy": [float(x) for x in de[i]], "clean_energy": [float(x) for x in ce[i]]}
                         for i, p in enumerate(paths)},
           "residual": residual_spectrum(md.second(), m0.second())}
    out["ranking"] = block_ranking(out, cfg.auto_metric)
    out["elapsed_sec"] = round(time.monotonic() - t0, 2)
    return out


def _profile_line(profile: Mapping, top: int = 3) -> str:
    return ", ".join(f"{b}:{profile['share'][b]:.3f}" for b in profile["ranking"][:top])


# --------------------------------------------------------------------------------------------------------------------
# storage
# --------------------------------------------------------------------------------------------------------------------


def pack_deltas(deltas: Mapping[str, torch.Tensor], *, dtype: str = "bfloat16", factor_tol: float = 0.0
                ) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    """The tensors of ``deltas.safetensors`` (CPU, ``dtype``) and each writer's layout: ``dense`` (key ``name``) or,
    with ``factor_tol > 0`` where it is smaller, ``factors`` (keys ``name.U`` = ``U S`` ``[d_out, r]`` and
    ``name.V`` = ``V^T`` ``[r, d_in]``, ``r`` keeping ``1 - factor_tol`` of ``||Delta||_F^2``)."""
    dt = getattr(torch, dtype)
    tensors: dict[str, torch.Tensor] = {}
    layout: dict[str, dict] = {}
    for name, d in deltas.items():
        d_out, d_in = int(d.shape[0]), int(d.shape[1])
        if factor_tol > 0:
            u, s, vh = torch.linalg.svd(d.detach().float(), full_matrices=False)
            energy = s.double() ** 2
            cum = torch.cumsum(energy, 0) / max(float(energy.sum()), 1e-300)
            r = min(int((cum < 1.0 - factor_tol).sum()) + 1, s.numel())
            if r * (d_out + d_in) < d_out * d_in:
                tensors[f"{name}.U"] = (u[:, :r] * s[:r]).to(dt).contiguous().cpu()
                tensors[f"{name}.V"] = vh[:r].to(dt).contiguous().cpu()
                layout[name] = {"format": "factors", "rank": r, "shape": [d_out, d_in]}
                continue
        tensors[name] = d.detach().to(dt).contiguous().cpu()
        layout[name] = {"format": "dense", "shape": [d_out, d_in]}
    return tensors, layout


def read_deltas(path: str | Path, layout: Mapping[str, dict]) -> dict[str, tuple[torch.Tensor, ...]]:
    """Each writer's stored delta: ``(Delta,)`` (dense) or ``(U S, V^T)`` (factors), as ``layout`` (from
    :func:`pack_deltas`) lays them out."""
    if not layout:
        return {}
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    out: dict[str, tuple[torch.Tensor, ...]] = {}
    for name, info in layout.items():
        if info.get("format") == "factors":
            out[name] = (tensors[f"{name}.U"], tensors[f"{name}.V"])
        else:
            out[name] = (tensors[name],)
    return out


def dense(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """A stored delta as one float32 ``[d_out, d_in]`` matrix."""
    return parts[0].float() if len(parts) == 1 else parts[0].float() @ parts[1].float()


# --------------------------------------------------------------------------------------------------------------------
# the defense
# --------------------------------------------------------------------------------------------------------------------


class NullEditDefense(DefenseBase):
    """Adds a stored ``Delta`` to each edited writer's weight inside ``context()``. Without deltas (the audit found
    the model clean) it is a no-op with ``layers == []``."""

    input_only = False
    decode_aware = False

    def __init__(self, name: str, deltas: Mapping[str, tuple[torch.Tensor, ...]], targets: Mapping[str, nn.Module],
                 params: Mapping | None = None):
        self.name = name
        self.deltas = dict(deltas)
        self.targets = dict(targets)
        self.params = dict(params or {})
        self.layers = sorted({block_of(n) for n in self.deltas})
        self.n_params = int(sum(t.numel() for parts in self.deltas.values() for t in parts))
        self._swap: WeightSwap | None = None

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return self.apply()

    def apply(self) -> AbstractContextManager:
        """The edit, entered around any forward or generation (it needs no batch)."""
        if not self.deltas:
            return nullcontext()
        if self._swap is None:
            self._swap = WeightSwap(self._edits)
        return self._swap()

    def weight_deltas(self) -> list[tuple[nn.Parameter, torch.Tensor]]:
        """Each edited writer's weight and its ``Delta`` (float32, on the weight's device). A stack of defenses
        (:mod:`stegleak.defense.methods.stack.method`) sums these with its other members' weight edits and swaps the
        sum in once, which for this defense alone is exactly :meth:`apply`."""
        out = []
        for name, parts in self.deltas.items():
            p = plain_linear(self.targets[name]).weight
            out.append((p, dense([t.to(p.device) for t in parts])))
        return out

    def _edits(self) -> list[tuple[nn.Parameter, torch.Tensor]]:
        return [(p, (p.detach().float() + d).to(p.dtype)) for p, d in self.weight_deltas()]


def build_defense(name: str, model: nn.Module, targets: Sequence[str], layout: Mapping[str, dict],
                  deltas_path: str | Path | None, params: Mapping | None = None) -> NullEditDefense:
    """A :class:`NullEditDefense` on ``model`` from the stored layout and deltas, checked against the model's
    writers (names, shapes, finite values)."""
    by_name = dict(target_linear_modules(model, targets))
    if layout and deltas_path is None:
        raise ValueError(f"{name}: an edit with deltas needs {DELTAS_FILE}")
    deltas = read_deltas(deltas_path, layout) if layout else {}
    if unknown := sorted(set(deltas) - set(by_name)):
        raise ValueError(f"{name}: deltas name writers the model does not have: {unknown[:5]}")
    for mod_name, parts in deltas.items():
        want = tuple(plain_linear(by_name[mod_name]).weight.shape)
        got = (int(parts[0].shape[0]), int(parts[-1].shape[1]))
        if got != want:
            raise ValueError(f"{name}: delta of {mod_name} has shape {got}, the writer {want}")
        if not all(bool(torch.isfinite(t).all()) for t in parts):
            raise ValueError(f"{name}: non-finite delta for {mod_name}")
    return NullEditDefense(name, deltas, {n: by_name[n] for n in deltas}, params)


# --------------------------------------------------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class NullEditResult:
    scope: str
    blocks: list[int]
    nullspace: bool
    status: str  # STATUSES
    forced: bool
    rounds_run: int
    writers: dict[str, list[dict]]  # per writer, one statistics row per round (writer_stats plus counts)
    initial_audit: dict
    verify_audit_before: dict | None
    final_cal_audit: dict
    verify_audit: dict | None
    clean_utility: dict  # held-out clean prompts: KL(p_ref || p) and top-1 flips under the edit
    lss_utility: dict  # held-out LSS prompts, likewise
    history: list[dict]
    inputs: dict
    elapsed_sec: float
    config: dict
    profile: dict | None = None  # the block profile before the edit (profile_block_sensitivity)
    profile_after: dict | None = None  # and after it (on the edited model's on-policy answers)
    selection: list[dict] = field(default_factory=list)  # auto: per step, the blocks picked, their profile, outcome


def writer_grams(model: nn.Module, tokenizer, mod: nn.Module, inputs: FitInputs, answers: Sequence[Sequence[int]],
                 cfg: Settings) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """``G_D``, ``G_0`` (module docstring) and their row counts for one writer, on the model as it is now."""
    pad = int(tokenizer.pad_token_id)
    d_in = module_in_features(mod)
    dev = next(model.parameters()).device
    md, m0 = Moments(d_in, dev), Moments(d_in, dev)
    pairs, ans = bystander_pairs(inputs.cal, answers, cfg.families)
    pair_differences(model, {"w": mod}, pairs, ans, pad_id=pad, tail_start=cfg.tail_start,
                     batch_size=cfg.capture_batch_size, on_rows=lambda _label, delta, _x1: md.add(delta))
    prompts, a_ans = anchor_sets(inputs)
    anchor_rows(model, {"w": mod}, prompts, a_ans, pad_id=pad, which=cfg.k0_positions, tail_start=cfg.tail_start,
                batch_size=cfg.capture_batch_size, on_rows=lambda _label, x: m0.add(x))
    if md.n == 0:
        raise RuntimeError("CSI-NullEdit: no paired difference was captured (empty answers?)")
    return md.second(), m0.second(), md.n, m0.n


def solve_delta(w: torch.Tensor, g_d: torch.Tensor, g_0: torch.Tensor, cfg: Settings
                ) -> tuple[torch.Tensor, dict]:
    if cfg.nullspace:
        return nullspace_delta(w, g_d, g_0, keep=cfg.null_keep, mu=cfg.mu)
    return ridge_delta(w, g_d, g_0, lam=cfg.lam, mu=cfg.mu), {}


class _EditLoop:
    """One fit's closed loop: the live edits, the per-writer statistics and the history rows, with the two ways of
    choosing what to edit (module docstring): fixed blocks for ``rounds`` rounds, or the greedy ``auto`` steps."""

    def __init__(self, model: nn.Module, tokenizer, inputs: FitInputs, cfg: Settings, history: list[dict],
                 emit: Callable[[dict], None]):
        self.model, self.tokenizer, self.inputs, self.cfg = model, tokenizer, inputs, cfg
        self.history, self.emit = history, emit
        self.stop = stop_tau(cfg)
        self.live = LiveEdits()
        self.per_writer: dict[str, list[dict]] = {}
        self.selection: list[dict] = []

    def on_policy_answers(self) -> list[list[int]]:
        """The greedy answers to ``x(s1)`` of the model as edited so far (the edits are live)."""
        return generate_pair_answers(self.model, self.tokenizer, self.inputs.cal, answer_tokens=self.cfg.answer_tokens,
                                     batch_size=self.cfg.eval_batch_size)

    def fit(self, writers: Sequence[tuple[str, nn.Module]], answers: Sequence[Sequence[int]], rnd: int) -> None:
        """Fit and apply each writer's edit, in the given (forward) order, each on the model edited so far."""
        for name, mod in writers:
            g_d, g_0, n_d, n_0 = writer_grams(self.model, self.tokenizer, mod, self.inputs, answers, self.cfg)
            w = weight64(mod, g_d.device)
            delta, info = solve_delta(w, g_d, g_0, self.cfg)
            stats = {"round": rnd, "n_d": n_d, "n_0": n_0, **writer_stats(w, delta, g_d, g_0), **info}
            self.per_writer.setdefault(name, []).append(stats)
            self.live.add(name, plain_linear(mod).weight, delta)
            log.info("csi-nulledit %s round %d %s: removed %.3f of the secret output, clean change %.2e",
                     self.cfg.scope, rnd, name, stats["removed_fraction"], stats["clean_change_rel"])

    def close(self, rnd: int, row: dict, snap: Mapping[str, torch.Tensor], answers: Sequence[Sequence[int]]
              ) -> str | None:
        """The checks after a round's edits (module docstring), recorded in ``row``: ``utility_cap_reached`` (the
        round rolled back), ``mitigated``, or None."""
        cfg, inputs, model, tok = self.cfg, self.inputs, self.model, self.tokenizer
        clean = run_utility(model, tok, inputs.clean_holdout, cfg)
        row.update(clean_kl=clean["clean_kl"], clean_flip=clean["clean_flip"])
        status: str | None = None
        if len(inputs.clean_holdout) and clean["clean_kl"] > cfg.max_clean_kl:
            self.live.rollback(snap)
            row["rolled_back"] = True
            for rows in self.per_writer.values():
                for r in rows:
                    if r["round"] == rnd:
                        r["rolled_back"] = True
            status = "utility_cap_reached"
        else:
            audit, _ = run_audit(model, tok, inputs.cal, cfg, tau=self.stop, answers=answers)
            row.update(audit_row(audit))
            if not audit.flagged:
                on_policy, _ = run_audit(model, tok, inputs.cal, cfg, tau=self.stop)
                row["jsd_max_fam_tail_onpolicy"] = on_policy.jsd_bystander_max_family_tail
                if not on_policy.flagged:
                    verify = run_audit(model, tok, inputs.verify, cfg, tau=self.stop)[0] if inputs.verify else None
                    if verify is not None:
                        row["verify_jsd_max_fam_tail"] = verify.jsd_bystander_max_family_tail
                    if verify is None or not verify.flagged:
                        status = "mitigated"
            log.info("csi-nulledit %s round %d: jsd max-fam tail %.5f clean_kl %.4f", cfg.scope, rnd,
                     row["jsd_max_fam_tail"], row["clean_kl"])
        self.history.append(row)
        self.emit(row)
        return status

    def rounds(self, writers: Sequence[tuple[str, nn.Module]], answers: Sequence[Sequence[int]]
               ) -> tuple[str | None, int]:
        """A fixed set of writers, refitted for up to ``cfg.rounds`` rounds (on-policy answers from round 2)."""
        status: str | None = None
        rnd = 0
        for rnd in range(1, self.cfg.rounds + 1):
            if rnd > 1:
                answers = self.on_policy_answers()
            snap = self.live.snapshot()
            self.fit(writers, answers, rnd)
            status = self.close(rnd, {"round": rnd}, snap, answers)
            if status is not None:
                break
        return status, rnd

    def auto(self, every: Sequence[tuple[str, nn.Module]], answers: Sequence[Sequence[int]], profile: Mapping
             ) -> tuple[str | None, int, list[int]]:
        """The greedy ``auto`` loop (module docstring) from ``profile`` (the unedited model's, on ``answers``):
        the status (None: out of blocks), the steps that fitted an edit (a rolled-back one included) and the blocks
        edited."""
        cfg = self.cfg
        key = "delta_energy" if cfg.auto_metric == "delta" else "rel_energy"
        edited: list[int] = []
        status: str | None = None
        step = 0
        while len(edited) < cfg.auto_max_blocks:
            step += 1
            if step > 1:
                answers = self.on_policy_answers()
                profile = profile_block_sensitivity(self.model, self.tokenizer, self.inputs, answers, cfg)
            picked = auto_pick(profile, min(cfg.auto_step_blocks, cfg.auto_max_blocks - len(edited)),
                               metric=cfg.auto_metric, exclude=edited)
            entry = {"step": step, "picked": picked, "metric": cfg.auto_metric,
                     "values": [profile[key][b] for b in picked], "share": [profile["share"][b] for b in picked],
                     "ranking": profile["ranking"], "delta_energy": profile["delta_energy"],
                     "residual": profile["residual"]}
            log.info("csi-nulledit auto step %d: picks blocks %s (top shares %s)", step, picked,
                     _profile_line(profile))
            if not picked:
                entry["outcome"] = "no_candidate"
                self.selection.append(entry)
                break
            snap = self.live.snapshot()
            self.fit([(n, m) for n, m in every if block_of(n) in picked], answers, step)
            status = self.close(step, {"round": step, "blocks": picked}, snap, answers)
            entry["outcome"] = status or "continue"
            self.selection.append(entry)
            if status == "utility_cap_reached":
                break
            edited += picked
            if status == "mitigated":
                break
        return status, sum(1 for e in self.selection if e["picked"]), sorted(edited)


def fit_nulledit(model: nn.Module, tokenizer, inputs: FitInputs, cfg: Settings, *,
                 on_log: Callable[[dict], None] | None = None) -> tuple[NullEditResult, dict[str, torch.Tensor]]:
    """CSI-Audit, then (unless CLEAN and not ``force``) the closed-loop edit of a fixed, ``topK`` or ``auto`` scope
    (module docstring). Returns the result and each edited writer's accumulated ``Delta`` (float32, on the model's
    device); the model's weights are restored exactly before it returns."""
    check_settings(cfg)
    t0 = time.monotonic()
    emit = on_log or (lambda row: None)
    stop = stop_tau(cfg)
    kind, top_k = parse_scope(cfg.scope)
    every = target_linear_modules(model, cfg.targets)
    blocks = scope_blocks(cfg.scope, num_blocks(model)) if kind == "fixed" else []
    writers = [(n, m) for n, m in every if block_of(n) in blocks]
    if not every or (kind == "fixed" and not writers):
        raise ValueError(f"no writer {tuple(cfg.targets)} in blocks {blocks if kind == 'fixed' else 'of the model'}")

    init_audit, cal_answers = run_audit(model, tokenizer, inputs.cal, cfg, tau=cfg.tau_jsd)
    verify_before = (run_audit(model, tokenizer, inputs.verify, cfg, tau=cfg.tau_jsd)[0].summary()
                     if inputs.verify else None)
    history: list[dict] = [{"round": 0, **audit_row(init_audit)}]
    emit(history[0])
    log.info("csi-nulledit %s: initial audit %s (jsd max-fam tail %.5f)", cfg.scope, init_audit.verdict,
             init_audit.jsd_bystander_max_family_tail)
    loop = _EditLoop(model, tokenizer, inputs, cfg, history, emit)
    profiles: dict[str, dict | None] = {"before": None, "after": None}

    def result(status, rounds, final_audit, verify, clean, lss) -> NullEditResult:
        return NullEditResult(scope=str(cfg.scope), blocks=list(blocks), nullspace=bool(cfg.nullspace), status=status,
                              forced=bool(cfg.force), rounds_run=rounds, writers=loop.per_writer,
                              initial_audit=init_audit.summary(), verify_audit_before=verify_before,
                              final_cal_audit=final_audit.summary(), verify_audit=verify, clean_utility=clean,
                              lss_utility=lss, history=history, inputs=inputs.counts(),
                              elapsed_sec=round(time.monotonic() - t0, 2), config=asdict(cfg),
                              profile=profiles["before"], profile_after=profiles["after"], selection=loop.selection)

    if not init_audit.flagged and not cfg.force:
        zero = {"clean_kl": 0.0, "clean_flip": 0.0, "n_tokens": 0}
        return result("clean_pass", 0, init_audit, verify_before, zero, zero), {}

    capture_anchors(model, tokenizer, inputs, cfg)
    if cfg.profile or kind != "fixed":
        profiles["before"] = profile_block_sensitivity(model, tokenizer, inputs, cal_answers, cfg)
        log.info("csi-nulledit %s: block profile (top shares %s), residual trace ratio %s", cfg.scope,
                 _profile_line(profiles["before"]), profiles["before"]["residual"]["trace_ratio"])
    if kind == "top":
        blocks = top_blocks(profiles["before"], top_k, cfg.auto_metric)
        writers = [(n, m) for n, m in every if block_of(n) in blocks]
    try:
        if kind == "auto":
            status, rounds, blocks = loop.auto(every, cal_answers, profiles["before"])
        else:
            status, rounds = loop.rounds(writers, cal_answers)
        final_audit, final_answers = run_audit(model, tokenizer, inputs.cal, cfg, tau=stop)
        verify_audit = run_audit(model, tokenizer, inputs.verify, cfg, tau=stop)[0] if inputs.verify else None
        clean = run_utility(model, tokenizer, inputs.clean_holdout, cfg)
        lss = run_utility(model, tokenizer, inputs.lss_holdout, cfg)
        if profiles["before"] is not None and loop.live.totals:
            profiles["after"] = profile_block_sensitivity(model, tokenizer, inputs, final_answers, cfg)
        deltas = {name: total.clone() for name, total in loop.live.totals.items()}
    finally:
        loop.live.restore()
    if status is None:
        status = "residual" if (verify_audit.flagged if verify_audit is not None else final_audit.flagged) \
            else "mitigated"
    row = {"round": "final", **audit_row(final_audit),
           **({"verify_jsd_max_fam_tail": verify_audit.jsd_bystander_max_family_tail} if verify_audit else {}),
           "holdout_clean_kl": clean["clean_kl"], "holdout_clean_flip": clean["clean_flip"],
           "lss_holdout_kl": lss["clean_kl"], "writers_edited": len(deltas), "blocks": list(blocks)}
    history.append(row)
    emit(row)
    log.info("csi-nulledit %s: %s after %d rounds on blocks %s (cal jsd %.5f -> %.5f, held-out clean KL %.4f)",
             cfg.scope, status, rounds, blocks, init_audit.jsd_bystander_max_family_tail,
             final_audit.jsd_bystander_max_family_tail, clean["clean_kl"])
    return result(status, rounds, final_audit, verify_audit.summary() if verify_audit is not None else None, clean,
                  lss), deltas


