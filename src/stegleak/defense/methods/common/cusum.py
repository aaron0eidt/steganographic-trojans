"""The Bernoulli CUSUM a latch runs over a per-token trip indicator ``x_t`` (ported from the attention tracker's
``repair_gated/scripts/gated_gen.py`` and ``repair_night/scripts/score_night.py``).

``S_t = max(0, S_{t-1} + x_t - k)`` with ``S_{-1} = 0``. With trip rate ``p0`` when nothing is wrong and ``p1`` under
the alternative, the reference value of the sequential probability ratio test is

    k = log((1 - p0) / (1 - p1)) / log(p1 (1 - p0) / (p0 (1 - p1)))

(:func:`bernoulli_k`). The latch fires at the first ``t`` with ``S_t > h`` (:func:`first_crossing`), where ``h`` is a
quantile of the per-answer maximum of ``S`` over clean answers (:func:`max_cusum`). Every sum runs in float64 as the
tracker's offline rule did.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def bernoulli_k(p0: float, p1: float) -> float:
    """The CUSUM reference value for trip rates ``p0`` (in control) and ``p1`` (out of control)."""
    if not 0.0 < p0 < p1 < 1.0:
        raise ValueError(f"need 0 < p0 < p1 < 1, got p0={p0}, p1={p1}")
    return math.log((1 - p0) / (1 - p1)) / math.log(p1 * (1 - p0) / (p0 * (1 - p1)))


def cusum_trace(x: Sequence[float] | np.ndarray, k: float) -> np.ndarray:
    """``S_t`` for every ``t`` of one answer (``gated_gen.cusum_trace``)."""
    S = np.zeros(len(x))
    s = 0.0
    for t, v in enumerate(x):
        s = max(0.0, s + float(v) - k)
        S[t] = s
    return S


def max_cusum(x: Sequence[float] | np.ndarray, k: float) -> float:
    """The largest ``S_t`` of one answer, 0.0 for an empty one."""
    return float(cusum_trace(x, k).max()) if len(x) else 0.0


def first_crossing(x: Sequence[float] | np.ndarray, k: float, h: float) -> int:
    """The first ``t`` with ``S_t > h``, -1 if there is none (``score_night.offline_cross`` for one answer)."""
    s = 0.0
    for t, v in enumerate(x):
        s = max(0.0, s + float(v) - k)
        if s > h:
            return t
    return -1
