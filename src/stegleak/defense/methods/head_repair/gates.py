"""Gate thresholds from the stored calibration (ported from the attention tracker's ``repair_gated/scripts/
gated_gen.py``, ``calibrate``, and ``repair_night/scripts/score_night.py``, ``calibrate`` and ``offline_cross``).

The fit stores the per-token statistics of the selected heads on the model's own clean answers (the undefended pass
in record mode) and the pointer head's prompt peaks on the clean prompts. Every gate setting turns them into its
thresholds here, so one fit serves every gate:

* per head, the ``q`` quantile of a statistic over every answer token (G2, and the latch's trip thresholds);
* the latch: the pooled trip rate ``p0`` (at least ``p0_floor``), the CUSUM ``k`` against ``p1``, and ``h``, the
  ``h_q`` quantile of the per-answer maximum CUSUM (G3);
* the pointer: the ``q`` quantile of the clean prompts' peaks (G1).

As in the tracker, calibration compares in float64 and the gate online in float32 (:func:`crossings` does the same
offline).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stegleak.defense.methods.common.cusum import bernoulli_k, first_crossing, max_cusum
from stegleak.defense.methods.head_repair.gated import STATS, Latch


def valid_tokens(lengths: np.ndarray, T: int) -> np.ndarray:
    return np.arange(T)[None, :] < np.asarray(lengths)[:, None]


def head_thresholds(stats: np.ndarray, lengths: np.ndarray, heads: Sequence[tuple[int, int]], stat: str,
                    q: float) -> dict[tuple[int, int], float]:
    """Per head, the ``q`` quantile of ``stat`` over every valid answer token (``stats`` ``[n, T, k, 3]``)."""
    st = stats.astype(np.float64)
    valid = valid_tokens(lengths, st.shape[1])
    si = STATS.index(stat)
    return {tuple(h): float(np.quantile(st[:, :, j, si][valid], q)) for j, h in enumerate(heads)}


def latch_settings(stats: np.ndarray, lengths: np.ndarray, heads: Sequence[tuple[int, int]], *, stat: str,
                   trip_q: float, p1: float, p0_floor: float, h_q: float) -> tuple[Latch, dict]:
    """The latch's parameters from the calibration (``gated_gen.calibrate``), and a summary."""
    st = stats.astype(np.float64)
    lengths = np.asarray(lengths)
    valid = valid_tokens(lengths, st.shape[1])
    thr = head_thresholds(stats, lengths, heads, stat, trip_q)
    si = STATS.index(stat)
    ct = np.array([thr[tuple(h)] for h in heads])
    trip = (st[..., si] > ct[None, None, :]).any(-1)
    p0 = float(max(trip[valid].mean(), p0_floor))
    k = bernoulli_k(p0, p1)
    smax = np.array([max_cusum(trip[i, :lengths[i]], k) for i in range(len(lengths))])
    h = float(np.quantile(smax, h_q))
    summary = {"stat": stat, "trip_q": trip_q, "p0": p0, "p1": p1, "k": k, "h": h, "h_q": h_q,
               "n_answers": int(len(lengths)), "n_tokens": int(valid.sum()),
               "smax_quantiles": [float(x) for x in np.quantile(smax, [0.5, 0.9, 0.95, 0.99, 1.0])]}
    return Latch(si, thr, k, h), summary


def crossings(stats: np.ndarray, n_valid: Sequence[int], heads: Sequence[tuple[int, int]], latch: Latch) -> np.ndarray:
    """The first query of each row where the CUSUM over its first ``n_valid`` queries exceeds ``h`` (-1: none), with
    the trip compared in float32 (``score_night.offline_cross``). Statistics that were not computed (NaN) never
    trip."""
    tv = np.array([latch.thr[tuple(h)] for h in heads], dtype=np.float32)
    st = stats[..., latch.stat].astype(np.float32)
    out = np.full(len(st), -1)
    for i in range(len(st)):
        n = int(min(n_valid[i], st.shape[1]))
        xt = (st[i, :n] > tv[None]).any(-1)
        out[i] = first_crossing(xt, latch.k, latch.h)
    return out
