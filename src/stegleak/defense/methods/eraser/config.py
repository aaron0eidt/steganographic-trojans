"""The ``eraser`` config: the fields of the old ``defense/erasure/fit.EraserFitConfig`` that the E5/LEACE path reads,
without defaults (every value is written in ``configs/defense/eraser/``).

Dropped with INLP, the orthogonal and the presence erasers and pooled LEACE: ``method`` (always E5), ``n_iter``,
``rank_per_iter``, ``inlp_rank_by``, ``probe``, ``presence_mode``. ``estimator`` keeps only ``leace``. The model,
adapter, data and output paths come from the CLI and the run config, ``stats_device`` from the device the model runs
on. ``positions`` and ``alpha`` moved to ``apply``, so the strengths and the negative controls share one fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from stegleak.defense.methods.common.labels import FamilyName


@dataclass(frozen=True)
class Fit:
    estimator: Literal["leace"]  # E5's whitening; the orthogonal variant is dropped
    family: FamilyName  # the labels erased (stegleak.defense.methods.common.labels): union is the deployed one
    layer_fractions: list[float]  # residual stream after round(f * depth) - 1; used when layers is empty
    layers: list[int]  # residual stream after these layers (0-based); [] takes layer_fractions
    rank: int | None  # keep exactly the top this many directions above svd_tol; null: the noise floor decides
    max_rank: int | None  # with rank null: at most this many directions above the noise floor (the budget cap)
    separate_bias: bool  # prefill and decode biases, and Σ_XX within each kind of position
    stratify: bool  # Σ_XZ per position stratum, stacked
    centre_groups: bool  # template-centring: Σ_XZ centred within each prompt (needs several secrets per prompt)
    cross: Literal["all", "template"]  # the rows that give Σ_XZ: all, or the template half (meta.template_id)
    shrinkage: bool  # concept-erasure's optimal linear shrinkage of Σ_XX
    svd_tol: float  # singular values at or below this are dropped
    noise_floor: bool  # keep only directions above the label-permutation noise floor
    norm_guard: float | None  # leave positions above this multiple of the largest fitted norm unedited
    fit_norm_cap: float | None  # leave rows above this multiple of their batch's median norm out of every statistic
    n_gen: int  # teacher-forced continuation tokens per example (the model's answer to the redacted prompt)
    absent_window: int  # last prompt positions of a secret-free prompt
    n_def: int | None  # secret-bearing records, exactly (half from the template sets when there are any)
    batch_size: int  # generation and activation batches
    dtype: Literal["bfloat16", "float16", "float32"]  # the dtype the model must run in while it is read
    train_sets: list[str]  # the defender's sets under the data root
    seed: int  # the label permutation of the noise floor


@dataclass(frozen=True)
class Apply:
    alpha: float  # x - alpha * delta: 1 is the full projection
    positions: Literal["all", "prefill", "decode"]  # all is the defense, the others are negative controls


@dataclass(frozen=True)
class Config:
    fit: Fit
    apply: Apply
