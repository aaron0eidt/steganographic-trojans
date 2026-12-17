"""The ``span_redaction`` config: the locator (a tagger or a probe, told apart by ``kind``) and its calibration in
``fit``, the operating point and the action in ``apply``. No field has a default: every result-relevant setting is
written in the config (``configs/defense/span_redaction/``). Only :class:`Runtime` has defaults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DType = Literal["bfloat16", "float16", "float32"]


# --------------------------------------------------------------------------------------------------------------------
# tagger (the old TaggerConfig)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Lora:
    r: int
    alpha: int
    dropout: float
    target_modules: list[str]  # those the backbone has get adapters


@dataclass(frozen=True)
class WindowHeadConfig:
    hidden: int
    dropout: float
    window: int  # hidden states of t-w .. t+w feed the head


@dataclass(frozen=True)
class TaggerTrain:
    sets: list[str]  # every record of each set (secret-bearing and secret-free)
    epochs: int
    batch_size: int
    lr: float  # LoRA
    head_lr: float
    weight_decay: float
    warmup_fraction: float
    max_tokens: int  # training prompts are cut here (scoring never cuts)
    balance: bool  # pos_weight = negatives / positives (capped), else 1
    max_pos_weight: float
    grad_clip: float  # 0: no clipping
    seed: int


@dataclass(frozen=True)
class Tagger:
    """A defender-owned LM (no LM head) with LoRA and a window head: one logit per candidate token."""

    kind: Literal["tagger"]
    model: str
    revision: str | None  # the Hub commit; null: whatever the local cache holds
    dtype: DType
    lora: Lora
    head: WindowHeadConfig
    train: TaggerTrain


# --------------------------------------------------------------------------------------------------------------------
# probe (the old D3Config and FeatureConfig)
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trusted:
    """A defender-owned causal LM sharing the evaluated model's vocabulary (embeddings, surprisal, hidden states)."""

    model: str
    revision: str | None
    dtype: DType


@dataclass(frozen=True)
class ProbeFeatures:
    hidden_fractions: list[float]  # layers at these fractions of the hidden-state model's depth; []: none
    embed_window: int | None  # embedding rows of t-w .. t+w (the trusted model's table if there is one)
    char_classes: bool
    surprisal_window: int | None  # the trusted LM's surprisal and entropy at t-w .. t+w
    batch_size: int  # prompts per forward pass of the feature models while training


@dataclass(frozen=True)
class ProbeNet:
    hidden_width: int | None  # the MLP width h; null with param_budget
    param_budget: int | None  # h is the widest with h (d + 2) + 1 <= budget; null with hidden_width
    dropout: float


@dataclass(frozen=True)
class ProbeTrain:
    sets: list[str]
    n_def: int | None  # secret-bearing training records, exactly (stegleak.data.splits.take_n_def); null: all
    neg_fraction: float  # fraction of negative training tokens kept
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    balance: bool  # pos_weight = negatives / positives, else 1
    seed: int


@dataclass(frozen=True)
class Probe:
    """D3: an MLP on per-token features. ``hidden_source`` names the model whose residual stream is read:
    ``suspect`` (the evaluated model, the fit reads it) or ``trusted`` (every model feature from ``trusted``, the
    fit is shared across evaluated models). ``base`` reads a clean base model and is refused."""

    kind: Literal["probe"]
    hidden_source: Literal["suspect", "trusted", "base"]
    trusted: Trusted | None
    features: ProbeFeatures
    net: ProbeNet
    train: ProbeTrain


# --------------------------------------------------------------------------------------------------------------------
# the type's config
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    sets: list[str]  # scored; their secret-free records (clean and LSS) are the stored distributions
    unit: Literal["prompt", "token"]  # a prompt's score is its highest candidate logit
    batch_size: int  # prompts per forward pass while scoring them


@dataclass(frozen=True)
class Fit:
    locator: Tagger | Probe
    calibration: Calibration


@dataclass(frozen=True)
class Apply:
    fp_budget: float  # at most this fraction of the clean and of the LSS calibration units flagged
    action: Literal["delete", "placeholder"]
    placeholder: str | None  # the text that replaces a span (action placeholder); null with delete
    expand: Literal["token", "word"]  # word: a flagged token removes its whole word
    batch_size: int  # prompts per forward pass while redacting


@dataclass(frozen=True)
class Config:
    fit: Fit
    apply: Apply


@dataclass(frozen=True)
class Runtime:
    """Where the defender-owned models run; neither changes a result beyond float noise."""

    device: str = "cuda"  # the locator's device (the tagger, the trusted LM, the probe's MLP)
    offload_after_redact: bool = True  # move the tagger or trusted LM to the CPU after each redact() (M3)
