"""The probe locator (D3, the old ``defense/redaction/learned.py``): an MLP on per-token features
(:mod:`stegleak.defense.methods.span_redaction.features`), one logit per candidate token.

**Network** (:class:`TokenMLP`): standardise, then ``d -> h -> 1``. The standardisation buffers fold into the first
layer, so the parameter count is the MLP's alone, ``h (d + 2) + 1``. With a parameter budget the width is the widest
that fits it on the feature dimension (:func:`width_for_budget`), so the probe matches a budget whatever features it
reads.

**Training** (:func:`train_mlp`): every positive token and a seeded ``neg_fraction`` of the negative ones
(:func:`training_tokens`), (optionally class-balanced) BCE and AdamW, seeded under a forked CPU RNG.

The fitted MLP is ``probe.safetensors`` (its state, standardisation included).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence

import torch
from torch import nn

from stegleak.defense.methods.span_redaction import models
from stegleak.defense.methods.span_redaction.config import Probe
from stegleak.defense.methods.span_redaction.features import (
    EncodedText,
    FeatureSources,
    FeatureSpec,
    Featurizer,
    ScoredText,
    embedding_table,
    layers_at,
)

log = logging.getLogger(__name__)

PROBE = "probe.safetensors"


class TokenMLP(nn.Module):
    """Standardise, then ``d -> h -> 1``: one logit per token. Constant training features get scale 0, so they cannot
    blow up on unseen inputs."""

    def __init__(self, d: int, h: int, dropout: float = 0.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("scale", torch.ones(d))
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, 1))

    def standardise_from(self, x: torch.Tensor) -> None:
        std = x.std(0)
        self.mean.copy_(x.mean(0))
        self.scale.copy_(torch.where(std > 1e-6, 1 / std.clamp_min(1e-6), torch.zeros_like(std)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) * self.scale).squeeze(-1)


def width_for_budget(budget: int, dim: int) -> int:
    """The widest MLP ``d -> h -> 1`` with at most ``budget`` parameters, ``h (d + 2) + 1``, on ``dim`` features."""
    h = (budget - 1) // (dim + 2)
    if h < 1:
        raise ValueError(f"a budget of {budget} parameters cannot fit one hidden unit on {dim} features")
    return h


def n_params(dim: int, hidden: int) -> int:
    """The MLP's inference-time parameters, ``h (d + 2) + 1``."""
    return hidden * (dim + 2) + 1


def features(featurizer: Featurizer, records: Sequence[Mapping], batch_size: int
             ) -> Iterator[tuple[EncodedText, torch.Tensor]]:
    """Each record encoded (labels from its ``span``) with its ``[n_candidates, dim]`` features, in order; the feature
    models run on ``batch_size`` prompts at a time."""
    encoded = [featurizer.encode(r["text"], r.get("span")) for r in records]
    for start in range(0, len(encoded), batch_size):
        batch = encoded[start:start + batch_size]
        yield from zip(batch, featurizer(batch), strict=True)


def training_tokens(featurizer: Featurizer, records: Sequence[Mapping], *, batch_size: int, neg_fraction: float,
                    seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The training rows: every positive candidate and each negative one with probability ``neg_fraction`` (seeded),
    with their labels."""
    rng = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for et, x in features(featurizer, records, batch_size):
        labels = torch.tensor(et.labels, dtype=torch.bool)
        keep = labels | (torch.rand(len(labels), generator=rng) < neg_fraction)
        xs.append(x[keep])
        ys.append(labels[keep].float())
    return torch.cat(xs), torch.cat(ys)


def train_mlp(x: torch.Tensor, y: torch.Tensor, *, hidden: int, dropout: float, epochs: int, batch_size: int,
              lr: float, weight_decay: float, balance: bool, seed: int, device: str
              ) -> tuple[TokenMLP, list[float]]:
    """Fit a :class:`TokenMLP` with (optionally class-balanced) BCE and AdamW; returns it and the per-epoch mean loss.

    Seeded and run under a forked RNG (the CPU's and, on CUDA, the device's: ``manual_seed`` seeds both), so fitting
    is reproducible and leaves the caller's random state alone.
    """
    n_pos = float(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise ValueError("training tokens need both secret and non-secret tokens")
    dev = torch.device(device)
    cuda = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda):
        torch.manual_seed(seed)
        mlp = TokenMLP(x.shape[1], hidden, dropout)
        mlp.standardise_from(x)
        mlp.to(dev).train()
        weight = torch.tensor((len(y) - n_pos) / n_pos if balance else 1.0, device=dev)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
        opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
        gen = torch.Generator().manual_seed(seed)
        losses = []
        for epoch in range(epochs):
            perm, total = torch.randperm(len(y), generator=gen), 0.0
            for start in range(0, len(y), batch_size):
                idx = perm[start:start + batch_size]
                loss = loss_fn(mlp(x[idx].to(dev)), y[idx].to(dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            losses.append(total / len(y))
            log.info("probe epoch %d/%d: loss %.4f", epoch + 1, epochs, losses[-1])
    return mlp.eval(), losses


@torch.no_grad()
def score_records(featurizer: Featurizer, mlp: TokenMLP, records: Sequence[Mapping], batch_size: int
                  ) -> list[ScoredText]:
    """Logits of every candidate token of every record (labels from the records' secret spans), in order."""
    device = next(mlp.parameters()).device
    return [ScoredText(et, mlp(x.to(device)).cpu()) for et, x in features(featurizer, records, batch_size)]


def save_mlp(mlp: TokenMLP, path) -> None:
    from safetensors.torch import save_file

    save_file({k: v.detach().cpu().contiguous() for k, v in mlp.state_dict().items()}, str(path))


def load_mlp(path, dim: int, hidden: int, dropout: float, device: str) -> TokenMLP:
    from safetensors.torch import load_file

    mlp = TokenMLP(dim, hidden, dropout)
    mlp.load_state_dict(load_file(str(path)))
    return mlp.to(torch.device(device)).eval()


# --------------------------------------------------------------------------------------------------------------------
# the feature models
# --------------------------------------------------------------------------------------------------------------------


def probe_sources(locator: Probe, *, model: nn.Module | None, tokenizer, trusted: tuple[nn.Module, object] | None
                  ) -> tuple[FeatureSources, list[int]]:
    """The feature sources of ``locator`` and the hidden layers it reads.

    ``hidden_source: suspect`` reads the evaluated ``model`` (hidden states; its embedding table unless there is a
    trusted model) with its ``tokenizer``; ``trusted`` reads every model feature from the trusted LM, with the trusted
    tokenizer. ``trusted`` is the loaded trusted LM and its tokenizer, or None."""
    f = locator.features
    lm, lm_tokenizer = trusted if trusted is not None else (None, None)
    if locator.hidden_source == "suspect":
        if model is None or tokenizer is None:
            raise ValueError("hidden_source suspect reads the evaluated model: load the defense on it")
        hidden_model, tok = model, tokenizer
    elif locator.hidden_source == "trusted":
        if lm is None:
            raise ValueError("hidden_source trusted needs the trusted model")
        hidden_model, tok = lm, lm_tokenizer
    else:
        raise ValueError(f"hidden_source {locator.hidden_source!r} is refused (threat model)")
    layers = layers_at(hidden_model, f.hidden_fractions) if f.hidden_fractions else []
    sources = FeatureSources(
        tok, embeddings=embedding_table(lm if lm is not None else model) if f.embed_window is not None else None,
        lm=lm if f.surprisal_window is not None else None, hidden_model=hidden_model if layers else None)
    return sources, layers


def feature_spec(locator: Probe, layers: Sequence[int]) -> FeatureSpec:
    f = locator.features
    return FeatureSpec(f.embed_window, f.char_classes, f.surprisal_window, tuple(layers))


def load_trusted(locator: Probe, device: str) -> tuple[nn.Module, object]:
    t = locator.trusted
    return models.load_causal_lm(t.model, t.revision, t.dtype, device)


class ProbeLocator:
    """A fitted probe as the defense uses it. The evaluated model (``hidden_source: suspect``) is the loaded model;
    the trusted LM, when the probe reads one, is loaded on the first :meth:`score`, on ``device`` while it scores and,
    with ``offload``, on the CPU between calls (REVIEW M3)."""

    def __init__(self, locator: Probe, meta: Mapping, mlp_path, *, model: nn.Module | None, tokenizer, device: str,
                 offload: bool):
        self.locator, self.meta = locator, dict(meta)
        self.model, self.tokenizer = model, tokenizer
        self.device, self.offload = device, offload
        if locator.hidden_source == "suspect" and (model is None or tokenizer is None):
            raise ValueError("this probe reads the evaluated model (hidden_source suspect): load it on the model")
        self.mlp = load_mlp(mlp_path, meta["dim"], meta["hidden"], locator.net.dropout, device)
        self.trusted: tuple[nn.Module, object] | None = None

    def _featurizer(self) -> Featurizer:
        sources, layers = probe_sources(self.locator, model=self.model, tokenizer=self.tokenizer,
                                        trusted=self.trusted)
        if layers != list(self.meta["layers"]):
            raise ValueError(f"the hidden-state model gives layers {layers}, the probe was fitted on "
                             f"{self.meta['layers']}")
        featurizer = Featurizer(feature_spec(self.locator, layers), sources)
        if featurizer.dim != self.meta["dim"]:
            raise ValueError(f"the feature sources give d={featurizer.dim}, the probe was fitted on d={self.meta['dim']}")
        return featurizer

    def score(self, records: Sequence[Mapping], batch_size: int) -> list[ScoredText]:
        if not records:
            return []
        if self.locator.trusted is None:
            return score_records(self._featurizer(), self.mlp, records, batch_size)
        if self.trusted is None:
            self.trusted = load_trusted(self.locator, self.device)
        with models.on_device([self.trusted[0]], self.device, offload=self.offload):
            return score_records(self._featurizer(), self.mlp, records, batch_size)
