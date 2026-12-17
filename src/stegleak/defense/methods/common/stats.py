"""Statistics a defense fit needs: running second moments in float64 (:class:`Moments`, ported from the old
``defense/csi/closed_form.py``), and the robust location, scale and separation of the attention tracker's frozen audit
(:func:`mad`, :func:`robust_dprime`, ported from ``gate/scripts/apply_frozen.py``)."""

from __future__ import annotations

import numpy as np
import torch

from stegleak.defense.methods.common.weights import f64_device


class Moments:
    """Running ``sum x x^T``, ``sum x`` and count of ``[N, d]`` rows, in float64 (on the CPU for an MPS model)."""

    def __init__(self, d: int, device: torch.device):
        self.device = f64_device(device)
        self.xx = torch.zeros((d, d), dtype=torch.float64, device=self.device)
        self.x = torch.zeros(d, dtype=torch.float64, device=self.device)
        self.n = 0

    def add(self, rows: torch.Tensor) -> None:
        if rows.numel() == 0:
            return
        r = rows.detach().to(self.device, torch.float64)
        self.xx += r.T @ r
        self.x += r.sum(0)
        self.n += int(r.shape[0])

    def mean(self) -> torch.Tensor:
        return self.x / max(self.n, 1)

    def second(self) -> torch.Tensor:
        """``E[x x^T]``, symmetrised."""
        m = self.xx / max(self.n, 1)
        return 0.5 * (m + m.T)

    def covariance(self) -> torch.Tensor:
        mu = self.mean()
        return self.second() - torch.outer(mu, mu)


MAD_SCALE = 1.4826
"""The MAD of a normal sample times this is its standard deviation."""


def mad(X: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Median and scaled median absolute deviation along ``axis`` (``apply_frozen.mad``)."""
    m = np.median(X, axis)
    return m, MAD_SCALE * np.median(np.abs(X - m), axis)


def robust_dprime(P: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Per column of ``[n, f]`` samples, ``(median P - median N) / sqrt((MAD_P^2 + MAD_N^2) / 2)``, NaN as 0
    (``apply_frozen.rdprime``)."""
    mp, sp = mad(P)
    mn, sn = mad(N)
    return np.nan_to_num((mp - mn) / (np.sqrt((sp ** 2 + sn ** 2) / 2) + 1e-9))
