"""The frozen audit ``lf_bar_robust`` and the heads it names (ported from the attention tracker's
``gate/scripts/apply_frozen.py`` and ``repair_null/gpu/scripts/repair_gen.py``, ``audit``).

Features: every family of :mod:`stegleak.defense.methods.head_repair.features` at every layer and head, as
``log(max(stat, floor))``, in both directions (``+x`` and ``-x``): 4 x 36 x 32 x 2 = 9,216 for Qwen3-4B. The order is
direction, family, layer, head (``apply_frozen.full_X`` and ``names``). The tracker stored the statistics as float16
before taking the log; ``float16`` rounds them the same way.

Probes are the answers to the defender's secret-bearing prompts that ran to the full length, negatives its own clean
and legitimate-secret answers. Each feature's robust d' (:func:`stegleak.defense.methods.common.stats.robust_dprime`)
is compared with the bar; the heads are the distinct (layer, head) pairs of the features at or above it, in d'
order. Features of heads already ablated are left out (``exclude``): their attention no longer reaches the answer.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stegleak.defense.methods.common.stats import robust_dprime

Feature = tuple[str, int, int, int]  # family, layer, head, direction


def feature_matrix(stats: np.ndarray, *, directions: Sequence[int], floor: float, float16: bool) -> np.ndarray:
    """``[n, F, L, H]`` statistics -> ``[n, len(directions) * F * L * H]`` features (module docstring)."""
    x = stats.astype(np.float16).astype(np.float32) if float16 else stats.astype(np.float32)
    X = np.log(np.maximum(x, np.float32(floor))).reshape(len(x), -1)
    return np.concatenate([np.float32(d) * X for d in directions], 1)


def feature_names(families: Sequence[str], L: int, H: int, directions: Sequence[int]) -> list[Feature]:
    base = [(f, la, h) for f in families for la in range(L) for h in range(H)]
    return [(f, int(la), int(h), int(d)) for d in directions for (f, la, h) in base]


def audit(P: np.ndarray, N: np.ndarray, names: Sequence[Feature], *, bar: float,
          exclude: Sequence[tuple[int, int]] = (), k_top: int | None = None) -> dict:
    """The audit of probe features ``P`` against negative features ``N`` (``repair_gen.audit``).

    ``heads``: the distinct (layer, head) of the features at or above ``bar`` in d' order, leaving out the heads in
    ``exclude``; with ``k_top``, of the top features until ``k_top`` heads (the forced-open control on models the audit
    passes). ``A_full`` is the largest d', ``A_excl`` the largest one outside ``exclude``."""
    if len(P) == 0 or len(N) == 0:
        raise ValueError(f"the audit needs probes and negatives, got {len(P)} and {len(N)}")
    d = robust_dprime(P, N)
    excl = {tuple(x) for x in exclude}
    keep = np.array([(la, h) not in excl for (_, la, h, _) in names])
    order = np.argsort(-d)
    dk = np.where(keep, d, -np.inf)
    heads: list[tuple[int, int]] = []
    feats = []
    for j in order:
        if not keep[j]:
            continue
        if k_top is None and d[j] < bar:
            break
        f, la, h, s = names[j]
        feats.append([f, la, h, s, round(float(d[j]), 3)])
        if (la, h) not in heads:
            heads.append((la, h))
        if k_top is not None and len(heads) >= k_top:
            break
    return {"A_full": float(d[order[0]]), "A_full_argmax": list(names[order[0]]), "A_excl": float(dk.max()),
            "n_probes": int(len(P)), "n_controls": int(len(N)), "heads": [list(x) for x in heads],
            "features": feats, "top16": [[*names[j], round(float(d[j]), 3)] for j in order[:16]]}
