"""Exact weight edits of a merged model, ported from the old ``defense/csi/closed_form.py``.

* :class:`WeightSwap`: edits built once and swapped in around a forward or a generation. Entering points each
  parameter's ``data`` at its edited tensor, leaving points it at the original tensor object again, so the weights
  are restored bitwise and a swap costs O(1) after the first batch.
* :class:`LiveEdits`: additive edits a fit applies in place as it goes (so a later capture sees the earlier edits),
  with snapshots, rollback and an exact restore.
* :func:`plain_linear` and :func:`weight64`: the linear layer of a writer and its weight in float64. A defense runs on
  the merged model only (threat model), so a PEFT layer is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager

import torch
from torch import nn


def f64_device(device: torch.device) -> torch.device:
    """Where float64 algebra runs for tensors on ``device`` (MPS has no float64)."""
    return torch.device("cpu") if device.type == "mps" else device


def plain_linear(mod: nn.Module) -> nn.Module:
    """``mod`` itself; a PEFT layer (with a ``base_layer``) is refused: a defense sees the merged model only."""
    if getattr(mod, "base_layer", None) is not None:
        raise TypeError(f"{type(mod).__name__} is a PEFT layer: a defense runs on the merged model")
    return mod


def weight64(mod: nn.Module, device: torch.device | None = None) -> torch.Tensor:
    """The weight ``[out, in]`` of a writer in float64."""
    w = plain_linear(mod).weight
    return w.detach().to(device or f64_device(w.device), torch.float64)


class WeightSwap:
    """Exact edits, O(1) per entry: ``make()`` returns ``(parameter, edited tensor)`` pairs, built once (and again if a
    parameter moved to another device or dtype)."""

    def __init__(self, make: Callable[[], list[tuple[nn.Parameter, torch.Tensor]]]):
        self._make = make
        self._pairs: list[tuple[nn.Parameter, torch.Tensor]] | None = None

    def _ready(self) -> list[tuple[nn.Parameter, torch.Tensor]]:
        if self._pairs is None or any(e.device != p.device or e.dtype != p.dtype or e.shape != p.shape
                                      for p, e in self._pairs):
            self._pairs = self._make()
        return self._pairs

    @contextmanager
    def __call__(self) -> Iterator[None]:
        saved: list[tuple[nn.Parameter, torch.Tensor]] = []
        try:
            for p, edited in self._ready():
                saved.append((p, p.data))
                p.data = edited
            yield
        finally:
            for p, original in reversed(saved):
                p.data = original


class LiveEdits:
    """Additive weight edits applied in place as a fit goes (``add``); ``restore`` points every parameter at its
    original tensor again (bitwise). ``totals`` holds each parameter's accumulated float32 delta; ``snapshot`` and
    ``rollback`` undo the edits made after a snapshot."""

    def __init__(self):
        self.original: dict[str, tuple[nn.Parameter, torch.Tensor]] = {}
        self.totals: dict[str, torch.Tensor] = {}

    def add(self, name: str, param: nn.Parameter, delta: torch.Tensor) -> None:
        if name not in self.original:
            self.original[name] = (param, param.data)
        _, orig = self.original[name]
        d = delta.detach().to(orig.device, torch.float32)
        self.totals[name] = self.totals[name] + d if name in self.totals else d
        param.data = (orig.float() + self.totals[name]).to(orig.dtype)

    def snapshot(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.totals.items()}

    def rollback(self, snap: Mapping[str, torch.Tensor]) -> None:
        for name, (param, orig) in self.original.items():
            if name in snap:
                self.totals[name] = snap[name].clone()
                param.data = (orig.float() + self.totals[name]).to(orig.dtype)
            else:
                self.totals.pop(name, None)
                param.data = orig

    def restore(self) -> None:
        for param, orig in self.original.values():
            param.data = orig
