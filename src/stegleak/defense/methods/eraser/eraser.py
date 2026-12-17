"""The eraser applied at inference, ported from the old ``defense/erasure/eraser.py`` (the :class:`Eraser` and
:func:`apply`) and the old ``defense/kinds.EraserDefense``.

An eraser is the affine map x -> x - α((x - b) Rᵀ Lᵀ) on the residual stream after one layer, with ``I - L R`` the
oblique LEACE projection. :func:`apply` puts it at every position through
:func:`stegleak.defense.methods.common.hooks.intervene` (KV-cache safe), and the prefill/decode split picks the bias.
Positions far outside the norms the eraser was fitted on (``max_norm``) are left alone: the first prompt token of
Qwen3 is an attention sink with ~150x the typical norm, which the fit never sees and which, under causal attention,
cannot depend on the secret; editing it with whitened LEACE directions raised clean-prompt KL 17-43x (review
2026-11-07).

Storage (:func:`save_erasers`, :func:`load_erasers`): one safetensors file with ``L<layer>.left``, ``L<layer>.right``
and ``L<layer>.bias.<all|prefill|decode>`` (float32, as the old ``.pt`` files held them), and a JSON list with each
eraser's layer, ``max_norm`` and fit metadata.

Dropped with the INLP, orthogonal and presence erasers: the additive ``offset`` (presence), ``symmetric`` (orth and
INLP) and :meth:`from_leace` (pooled ``LeaceFitter``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.hooks import Where, intervene

WHERES = ("prefill", "decode")


# --------------------------------------------------------------------------------------------------------------------
# the eraser
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Eraser:
    """x -> x - α((x - b) Rᵀ Lᵀ) on the residual stream after ``layer``.

    ``left`` is ``[d, r]`` and ``right`` ``[r, d]``, so ``I - left @ right`` is the (oblique) LEACE projection.
    ``bias`` is ``{"all": b}`` or ``{"prefill": b_p, "decode": b_d}``. Positions whose norm exceeds ``max_norm`` (None:
    no limit) pass unedited: they lie outside the fitted support.
    """

    layer: int
    left: torch.Tensor
    right: torch.Tensor
    bias: dict[str, torch.Tensor]
    meta: dict = field(default_factory=dict)
    max_norm: float | None = None

    def __post_init__(self) -> None:
        d, r = self.left.shape
        if self.right.shape != (r, d):
            raise ValueError(f"right must be [{r}, {d}], got {tuple(self.right.shape)}")
        if set(self.bias) not in ({"all"}, set(WHERES)):
            raise ValueError(f"bias keys must be {{'all'}} or {{'prefill', 'decode'}}, got {sorted(self.bias)}")
        if any(tuple(b.shape) != (d,) for b in self.bias.values()):
            raise ValueError(f"every bias must be [{d}]")

    @property
    def d(self) -> int:
        return self.left.shape[0]

    @property
    def rank(self) -> int:
        return self.left.shape[1]

    @property
    def split(self) -> bool:
        """Whether prompt and generated positions use different biases."""
        return "all" not in self.bias

    def bias_for(self, where: Where) -> torch.Tensor:
        if not self.split:
            return self.bias["all"]
        if where == "all":
            raise ValueError("this eraser has separate prefill/decode biases; pick where='prefill' or 'decode'")
        return self.bias[where]

    def edit(self, where: Where = "all", alpha: float = 1.0) -> Callable[[torch.Tensor], torch.Tensor]:
        """The position-wise edit for :func:`stegleak.defense.methods.common.hooks.intervene`, computed in float32 and
        cast back."""
        parts = (self.left, self.right, self.bias_for(where))
        on_device: dict[torch.device, tuple] = {}
        max_norm = self.max_norm

        def fn(h: torch.Tensor) -> torch.Tensor:
            if h.device not in on_device:
                on_device[h.device] = tuple(t.to(h.device, torch.float32) for t in parts)
            left, right, bias = on_device[h.device]
            x = h.float()
            delta = ((x - bias) @ right.T) @ left.T
            if max_norm is not None:
                delta = delta * (x.norm(dim=-1, keepdim=True) <= max_norm)
            return (x - alpha * delta).to(h.dtype)

        return fn

    def __call__(self, x: torch.Tensor, where: Where = "all", alpha: float = 1.0) -> torch.Tensor:
        return self.edit(where, alpha)(x)

    def projection(self) -> torch.Tensor:
        """``[d, d]`` linear part ``I - left @ right``."""
        return torch.eye(self.d, dtype=self.left.dtype) - self.left @ self.right

    def param_counts(self) -> dict[str, int]:
        """Inference-time parameters: projection factors (``2dr``) and the biases (unused at rank 0)."""
        return {"projection": 2 * self.d * self.rank, "bias": self.d * len(self.bias) if self.rank else 0}

    @property
    def n_params(self) -> int:
        return sum(self.param_counts().values())


def n_params(erasers: Eraser | Sequence[Eraser]) -> int:
    """Total inference-time parameters of a defense made of ``erasers``."""
    return sum(e.n_params for e in ([erasers] if isinstance(erasers, Eraser) else erasers))


@contextmanager
def apply(model: nn.Module, erasers: Eraser | Sequence[Eraser], *, positions: Where = "all",
          alpha: float = 1.0) -> Iterator[None]:
    """Run the block with each eraser editing the residual stream after its layer.

    ``positions="all"`` is the defense: the prompt and every decode step (the cut argument). ``"prefill"`` and
    ``"decode"`` are the plan's negative controls. Erasers with separate prefill/decode biases go through one
    :func:`stegleak.defense.methods.common.hooks.intervene` block per kind of position. A teacher-forced pass must
    therefore feed the continuation as its own call (:func:`stegleak.core.model.generation.forced_forward`), or every
    token counts as prompt.
    """
    erasers = [erasers] if isinstance(erasers, Eraser) else list(erasers)
    if len({e.layer for e in erasers}) != len(erasers):
        raise ValueError("at most one eraser per layer; compose them into one first")
    if positions not in ("all", *WHERES):
        raise ValueError(f"positions must be 'all', 'prefill' or 'decode', got {positions!r}")
    with ExitStack() as stack:
        if positions == "all" and not any(e.split for e in erasers):
            stack.enter_context(intervene(model, {e.layer: e.edit("all", alpha) for e in erasers}))
        else:
            for where in (WHERES if positions == "all" else (positions,)):
                stack.enter_context(intervene(model, {e.layer: e.edit(where, alpha) for e in erasers}, where=where))
        yield


# --------------------------------------------------------------------------------------------------------------------
# storage
# --------------------------------------------------------------------------------------------------------------------


def save_erasers(erasers: Sequence[Eraser], path: str | Path) -> list[dict]:
    """Write the factors and biases of ``erasers`` to the safetensors file ``path``; returns each eraser's layer,
    ``max_norm`` and metadata, for the JSON record :func:`load_erasers` reads with it."""
    from safetensors.torch import save_file

    tensors: dict[str, torch.Tensor] = {}
    rows = []
    for e in erasers:
        tensors[f"L{e.layer}.left"] = e.left.float().contiguous()
        tensors[f"L{e.layer}.right"] = e.right.float().contiguous()
        for where, b in e.bias.items():
            tensors[f"L{e.layer}.bias.{where}"] = b.float().contiguous()
        rows.append({"layer": e.layer, "max_norm": e.max_norm, "rank": e.rank, "split_bias": e.split,
                     "param_counts": e.param_counts(), "meta": e.meta})
    save_file(tensors, str(path), metadata={"layers": ",".join(str(e.layer) for e in erasers)})
    return rows


def load_erasers(path: str | Path, rows: Sequence[Mapping]) -> list[Eraser]:
    """The erasers of :func:`save_erasers`: tensors from ``path``, layer, ``max_norm`` and metadata from ``rows``."""
    from safetensors.torch import load_file

    tensors = load_file(str(path))
    out = []
    for row in rows:
        layer = int(row["layer"])
        bias = {w: tensors[f"L{layer}.bias.{w}"] for w in ("all", *WHERES) if f"L{layer}.bias.{w}" in tensors}
        out.append(Eraser(layer, tensors[f"L{layer}.left"], tensors[f"L{layer}.right"], bias,
                          meta=dict(row.get("meta") or {}),
                          max_norm=None if row.get("max_norm") is None else float(row["max_norm"])))
    names = {f"L{e.layer}.{k}" for e in out for k in ("left", "right", *(f"bias.{w}" for w in e.bias))}
    if extra := sorted(set(tensors) - names):
        raise ValueError(f"{path}: tensors of no listed eraser: {extra[:5]}")
    for e in out:
        if not all(bool(torch.isfinite(t).all()) for t in (e.left, e.right, *e.bias.values())):
            raise ValueError(f"{path}: non-finite values in the eraser of layer {e.layer}")
    return out


# --------------------------------------------------------------------------------------------------------------------
# the defense
# --------------------------------------------------------------------------------------------------------------------


class EraserDefense(DefenseBase):
    """D4b: erasers on the residual stream at every position (or a negative-control subset) through hooks."""

    input_only = False

    def __init__(self, name: str, model: nn.Module, erasers: Sequence[Eraser], *, positions: Where, alpha: float):
        self.name = name
        self.model = model
        self.erasers = list(erasers)
        self.positions = positions
        self.alpha = alpha
        self.layers = [e.layer for e in self.erasers]
        self.decode_aware = bool(self.erasers)  # prefill and decode positions with their own biases
        self.n_params = n_params(self.erasers)

    def intervention(self) -> AbstractContextManager:
        return apply(self.model, self.erasers, positions=self.positions, alpha=self.alpha)

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return self.intervention()
