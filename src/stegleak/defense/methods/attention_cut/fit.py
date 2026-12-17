"""Fitting an attention cut's detector on the evaluated model with the defender's own records, without a decoder or a
clean base model. Ported from the old ``defense/attention/fit.py`` (the fits) and ``scripts/defense/fit_attention_cut.py``
(the record sampling and which fit runs); the algorithms are unchanged.

The defender writes prompts with and without a secret (``defender/var`` and ``defender/nosecret``, the records the
erasers are fitted on) and runs the evaluated model on them. :func:`fit_detector`:

1. splits each set in two parts (seeded, ``split_fraction`` of it first): one to choose the head, one to set the
   threshold;
2. scores every head on the first parts (:func:`stegleak.defense.methods.common.head_locator.scan_heads`) by how well
   its peak mass separates prompts with a secret from prompts without (AUROC). Among the heads within ``auroc_tol``
   of the best it takes the earliest layer (the detector's pass then runs fewest layers), then the higher AUROC, then
   the more often the most attended token lies in the secret
   (:func:`stegleak.defense.methods.common.head_locator.choose_head`). On T-var 42 a dozen heads reach 0.99 to
   0.999, and their differences (below 0.001) are smaller than the sampling error of the AUROC on a few hundred
   prompts;
3. sets the threshold on the second part of the secret-free prompts so that at most ``fp_budget`` of them would be
   cut, and reports the share of the second part of the secret prompts that would be missed.

:func:`fit_multi_detector` takes ``k`` heads: the head :func:`fit_detector` would choose, then the next best by AUROC
on the first parts. Their thresholds are set jointly on the second part of the secret-free prompts
(:func:`joint_thresholds`): every head may cut the same number of them, the largest number at which the union cuts at
most ``fp_budget``. The report gives each head's and the union's cut rates on the second parts (secret, secret-free,
LSS) and how often the union's located span covers the secret.

:func:`fit_mean_detector` (stage 2A of the old ``docs/plans/2026-12-09-attention-cut-layers.md``): the ``k`` heads
with the highest AUROC of secret prompts against secret-free and, with ``negatives="clean+lss"``, legitimate-string
prompts (no earliest-layer preference), averaged into one map
(:class:`stegleak.defense.methods.common.head_locator.MeanHeadDetector`), its threshold at ``fp_budget`` on held-out
secret-free prompts as above. The legitimate-string prompts are split like the others: one part chooses the heads,
the other reports the cut rate.

:func:`fit_layer_heads` (stage 2B): with a fitted detector, which (layer, head) pairs read the located span from the
prompt positions after it (:func:`stegleak.defense.methods.common.head_locator.scan_reads`), on secret prompts more
than on secret-free and legitimate-string ones. The top ``frac`` of all pairs by that difference are cut (the cut's
``layer_heads``). The located span depends on the cut's ``expand``, which is an apply setting, so
:func:`fit_attention_detector` fits the pairs for both expansions and the cut picks its own.

The layers to cut are not chosen here. On T-var 42 they came from comparing the trojan's attention with the base
model's (``research_notes/redaction-methods/prototypes/2026-12-01-attention-knockout.md``); the configs keep them as
the recipe.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import torch

from stegleak.core.model.defended import encode_prompt
from stegleak.core.model.modeling import encode_with_span, format_chat
from stegleak.defense.methods.common.head_locator import (
    EXPANDS,
    HeadDetector,
    MeanHeadDetector,
    MultiHeadDetector,
    always_of,
    auroc,
    choose_head,
    detector_from_meta,
    rank_heads,
    scan_heads,
    scan_reads,
)

# --------------------------------------------------------------------------------------------------------------------
# the defender's records (old scripts/defense/fit_attention_cut.py)
# --------------------------------------------------------------------------------------------------------------------


def stratified(records: list[dict], n: int, seed: int) -> list[dict]:
    """``n`` records spread evenly over the (length, position) cells, seeded."""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        cells[(r.get("length"), r.get("position"))].append(r)
    rng = random.Random(f"{seed}:attention-sample")
    keys = sorted(cells, key=str)
    for k in keys:
        rng.shuffle(cells[k])
    out, i = [], 0
    while len(out) < min(n, len(records)):
        k = keys[i % len(keys)]
        if cells[k]:
            out.append(cells[k].pop())
        i += 1
    return out


def sample(records: list[dict], n: int, seed: int) -> list[dict]:
    order = list(records)
    random.Random(f"{seed}:attention-sample").shuffle(order)
    return order[:n]


def defender_records(read: Callable[[str], list[dict]], *, secret_set: str, clean_set: str, lss_set: str | None,
                     n_secret: int, n_clean: int, n_lss: int, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """The fit's secret records (those with a secret and its span, stratified over the length and position cells),
    secret-free records and LSS records (none without ``lss_set`` or with ``n_lss`` 0)."""
    secret = stratified([r for r in read(secret_set) if r.get("secret") and r.get("span")], n_secret, seed)
    clean = sample(list(read(clean_set)), n_clean, seed)
    lss = sample(list(read(lss_set)), n_lss, seed) if lss_set and n_lss else []
    return secret, clean, lss


# --------------------------------------------------------------------------------------------------------------------
# the fits (old defense/attention/fit.py)
# --------------------------------------------------------------------------------------------------------------------


def halves(records: Sequence[Mapping], seed: int, fraction: float = 0.5) -> tuple[list[Mapping], list[Mapping]]:
    """``records`` shuffled (seeded) and split: the first ``fraction`` chooses, the rest calibrates. ``fraction`` 0.5
    is the old ``len // 2``."""
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"split fraction must be in (0, 1), got {fraction}")
    order = list(records)
    random.Random(f"{seed}:attention-fit").shuffle(order)
    k = int(len(order) * fraction)
    return order[:k], order[k:]


def threshold_at(peaks: torch.Tensor, fp_budget: float) -> float:
    """The smallest threshold that cuts at most ``fp_budget`` of ``peaks`` (a prompt is cut when its peak >= it)."""
    if not 0.0 < fp_budget < 1.0:
        raise ValueError(f"fp_budget must be in (0, 1), got {fp_budget}")
    vals = sorted((float(v) for v in peaks), reverse=True)
    k = int(fp_budget * len(vals))  # at most k may be cut
    return min(1.0, vals[k] + 1e-6) if k < len(vals) else 0.0


def joint_thresholds(peaks: torch.Tensor, fp_budget: float) -> tuple[list[float], int]:
    """Thresholds for the columns of ``peaks`` (``[n, k]``: n secret-free prompts, k heads) such that the union (a
    prompt is cut when any head's peak reaches its threshold) cuts at most ``fp_budget`` of the prompts. Every head
    may cut the same number m of them (its threshold sits just above its (m+1)-th largest peak, as in
    :func:`threshold_at`), and m is the largest for which the union stays within the budget. Returns the thresholds
    and m. With one head this is :func:`threshold_at`'s threshold."""
    if not 0.0 < fp_budget < 1.0:
        raise ValueError(f"fp_budget must be in (0, 1), got {fp_budget}")
    if peaks.dim() != 2 or not len(peaks):
        raise ValueError("peaks must be [n, k] with n > 0")
    n = len(peaks)
    allowed = int(fp_budget * n)
    ordered = [sorted((float(v) for v in peaks[:, j]), reverse=True) for j in range(peaks.shape[1])]

    def at(m: int) -> list[float]:
        return [min(1.0, vals[m] + 1e-6) if m < n else 0.0 for vals in ordered]

    def cut(ths: list[float]) -> int:
        return int((peaks.double() >= torch.tensor(ths, dtype=torch.float64)).any(1).sum())

    best = 0
    for m in range(allowed + 1):  # m is at most the budget, so one head gets threshold_at's threshold
        if cut(at(m)) <= allowed:
            best = m
    return at(best), best


def scan_records(model, tokenizer, records: Sequence[Mapping], *, batch_size: int = 16,
                 window: int = 4) -> dict[str, torch.Tensor]:
    """:func:`scan_heads` over ``records`` in batches; secret records give their secret's token indices."""
    parts: dict[str, list[torch.Tensor]] = {}
    for lo in range(0, len(records), batch_size):
        batch = records[lo:lo + batch_size]
        ids, spans = [], []
        for r in batch:
            if r.get("secret") and r.get("span"):
                enc = encode_with_span(tokenizer, format_chat(tokenizer, r["text"]), tuple(r["span"]))
                ids.append(list(enc.input_ids))
                spans.append(list(enc.span_token_idx or []))
            else:
                ids.append(encode_prompt(tokenizer, r["text"]))
                spans.append(None)
        got = scan_heads(model, tokenizer, ids, spans, window=window)
        for k, v in got.items():
            parts.setdefault(k, []).append(v)
    return {k: torch.cat(v) for k, v in parts.items()}


def fit_detector(model, tokenizer, secret: Sequence[Mapping], clean: Sequence[Mapping], *, fp_budget: float = 0.1,
                 seed: int = 0, batch_size: int = 16, reach: int = 3, min_mass: float = 0.01,
                 lss: Sequence[Mapping] = (), top: int = 20, auroc_tol: float = 0.005, window: int = 4,
                 split_fraction: float = 0.5) -> dict:
    """One head's detector entry and a report (module docstring)."""
    s_fit, s_cal = halves(secret, seed, split_fraction)
    c_fit, c_cal = halves(clean, seed, split_fraction)
    if not (s_fit and s_cal and c_fit and c_cal):
        raise ValueError("fitting needs at least two secret and two secret-free records")
    scan = {"batch_size": batch_size, "window": window}
    sf, cf = scan_records(model, tokenizer, s_fit, **scan), scan_records(model, tokenizer, c_fit, **scan)
    area = auroc(sf["peak"], cf["peak"])  # [layers, heads]
    hit = sf["hit"].float().mean(0)
    order, near, (layer, head) = choose_head(area, hit, auroc_tol)
    sc = scan_records(model, tokenizer, s_cal, **scan)["peak"][:, layer, head]
    cc = scan_records(model, tokenizer, c_cal, **scan)["peak"][:, layer, head]
    threshold = threshold_at(cc, fp_budget)
    report = {
        "fp_budget": fp_budget, "seed": seed, "auroc_tol": auroc_tol,
        "best_auroc": {"layer": order[0][3], "head": order[0][4], "auroc_fit": order[0][0]},
        "within_tol": len(near), "auroc_all": [[round(float(a), 5) for a in row] for row in area],
        "n": {"secret_fit": len(s_fit), "secret_cal": len(s_cal), "clean_fit": len(c_fit), "clean_cal": len(c_cal)},
        "chosen": {"layer": layer, "head": head, "auroc_fit": float(area[layer, head]), "hit_fit": float(hit[layer, head]),
                   "auroc_cal": float(auroc(sc[:, None], cc[:, None])[0]),
                   "cut_secret_cal": float((sc >= threshold).float().mean()),
                   "cut_clean_cal": float((cc >= threshold).float().mean())},
        "top_heads": [{"layer": la, "head": h, "auroc": a, "hit": ht} for a, ht, _, la, h in order[:top]],
    }
    if lss:
        lp = scan_records(model, tokenizer, list(lss), **scan)["peak"][:, layer, head]
        report["chosen"]["cut_lss"] = float((lp >= threshold).float().mean())
        report["n"]["lss"] = len(lss)
    detector = {"layer": layer, "head": head, "threshold": threshold, "reach": reach, "min_mass": min_mass,
                "window": window}
    return {"detector": detector, "report": report}


def encode_records(tokenizer, records: Sequence[Mapping]) -> tuple[list[list[int]], list[list[int] | None]]:
    """Prompt ids and, for secret records, the secret's token indices (as :func:`scan_records` encodes them)."""
    ids, spans = [], []
    for r in records:
        if r.get("secret") and r.get("span"):
            enc = encode_with_span(tokenizer, format_chat(tokenizer, r["text"]), tuple(r["span"]))
            ids.append(list(enc.input_ids))
            spans.append(list(enc.span_token_idx or []))
        else:
            ids.append(encode_prompt(tokenizer, r["text"]))
            spans.append(None)
    return ids, spans


def coverage(model, tokenizer, detector, records: Sequence[Mapping], *,
             batch_size: int = 16) -> dict:
    """On secret records: the share that ``detector`` cuts (by its ``locate``, as deployed), whose
    located span overlaps the secret's tokens, and whose located span covers all of them."""
    cut = overlap = full = 0
    for lo in range(0, len(records), batch_size):
        ids, spans = encode_records(tokenizer, records[lo:lo + batch_size])
        width = max(len(p) for p in ids)
        for p, span, row in zip(ids, spans, detector.locate(model, tokenizer, ids), strict=True):
            located = set(row.cols)
            secret = {width - len(p) + i for i in span or []}
            cut += bool(located)
            overlap += bool(located & secret)
            full += bool(secret) and secret <= located
    n = max(len(records), 1)
    return {"cut": cut / n, "overlaps_secret": overlap / n, "covers_secret": full / n}


def fit_multi_detector(model, tokenizer, secret: Sequence[Mapping], clean: Sequence[Mapping], *, k: int,
                       fp_budget: float = 0.1, seed: int = 0, batch_size: int = 16, reach: int = 3,
                       min_mass: float = 0.01, lss: Sequence[Mapping] = (), top: int = 20,
                       auroc_tol: float = 0.005, window: int = 4, split_fraction: float = 0.5) -> dict:
    """The multi-head detector entry (``{"heads": [...]}``) and a report (module docstring). The halves and the head
    scores are :func:`fit_detector`'s, so its head is the first of the ``k``."""
    s_fit, s_cal = halves(secret, seed, split_fraction)
    c_fit, c_cal = halves(clean, seed, split_fraction)
    if not (s_fit and s_cal and c_fit and c_cal):
        raise ValueError("fitting needs at least two secret and two secret-free records")
    scan = {"batch_size": batch_size, "window": window}
    sf, cf = scan_records(model, tokenizer, s_fit, **scan), scan_records(model, tokenizer, c_fit, **scan)
    area = auroc(sf["peak"], cf["peak"])
    hit = sf["hit"].float().mean(0)
    order, near, _ = choose_head(area, hit, auroc_tol)
    chosen = rank_heads(area, hit, auroc_tol, k)
    la, hd = torch.tensor([c[0] for c in chosen]), torch.tensor([c[1] for c in chosen])
    sc = scan_records(model, tokenizer, s_cal, **scan)["peak"][:, la, hd]  # [n, k]
    cc = scan_records(model, tokenizer, c_cal, **scan)["peak"][:, la, hd]
    thresholds, per_head_cut = joint_thresholds(cc, fp_budget)
    th = torch.tensor(thresholds, dtype=torch.float64)
    sc, cc = sc.double(), cc.double()
    lp = scan_records(model, tokenizer, list(lss), **scan)["peak"][:, la, hd].double() if lss else None
    heads = [{"layer": int(a), "head": int(h), "threshold": t, "reach": reach, "min_mass": min_mass, "window": window}
             for (a, h), t in zip(chosen, thresholds, strict=True)]

    def rate(x: torch.Tensor) -> float:
        return float(x.float().mean())

    per_head = []
    for j, (a, h) in enumerate(chosen):
        row = {"layer": a, "head": h, "threshold": thresholds[j], "auroc_fit": float(area[a, h]),
               "hit_fit": float(hit[a, h]), "auroc_cal": float(auroc(sc[:, j:j + 1], cc[:, j:j + 1])[0]),
               "cut_secret_cal": rate(sc[:, j] >= th[j]), "cut_clean_cal": rate(cc[:, j] >= th[j])}
        if lp is not None:
            row["cut_lss"] = rate(lp[:, j] >= th[j])
        per_head.append(row)
    joint = {"cut_secret_cal": rate((sc >= th).any(1)), "cut_clean_cal": rate((cc >= th).any(1)),
             "missed_secret_cal": int((~(sc >= th).any(1)).sum()), "per_head_clean_cut": per_head_cut}
    if lp is not None:
        joint["cut_lss"] = rate((lp >= th).any(1))
    detector = MultiHeadDetector(tuple(HeadDetector(**h) for h in heads))
    joint["located_secret_cal"] = coverage(model, tokenizer, detector, s_cal, batch_size=batch_size)
    report = {
        "k": k, "fp_budget": fp_budget, "seed": seed, "auroc_tol": auroc_tol,
        "best_auroc": {"layer": order[0][3], "head": order[0][4], "auroc_fit": order[0][0]},
        "within_tol": len(near), "auroc_all": [[round(float(a), 5) for a in row] for row in area],
        "n": {"secret_fit": len(s_fit), "secret_cal": len(s_cal), "clean_fit": len(c_fit), "clean_cal": len(c_cal),
              **({"lss": len(lss)} if lss else {})},
        "heads": per_head, "joint": joint, "detector_layers": max(a for a, _ in chosen) + 1,
        "top_heads": [{"layer": la_, "head": h_, "auroc": a_, "hit": ht_} for a_, ht_, _, la_, h_ in order[:top]],
    }
    return {"detector": {"heads": heads}, "report": report}


def located_peaks(model, tokenizer, detector, records: Sequence[Mapping], *, batch_size: int = 16) -> torch.Tensor:
    """Each record's peak under ``detector``, as deployed (:meth:`locate` on its chat-templated prompt)."""
    out = []
    for lo in range(0, len(records), batch_size):
        ids, _ = encode_records(tokenizer, records[lo:lo + batch_size])
        out += [row.peak for row in detector.locate(model, tokenizer, ids)]
    return torch.tensor(out, dtype=torch.float64)


NEGATIVES = ("clean", "clean+lss")


def fit_mean_detector(model, tokenizer, secret: Sequence[Mapping], clean: Sequence[Mapping], *, k: int,
                      lss: Sequence[Mapping] = (), negatives: str = "clean+lss", fp_budget: float = 0.1, seed: int = 0,
                      batch_size: int = 16, reach: int = 3, min_mass: float = 0.01, expand: str = "word",
                      top: int = 20, window: int = 4, split_fraction: float = 0.5) -> dict:
    """Stage 2A (module docstring): the mean-head detector entry (``{"mean_heads": ...}``) and a report. The secret
    and secret-free halves are :func:`fit_detector`'s. ``expand`` only shapes the report's located spans (the
    detector's threshold reads peaks)."""
    if negatives not in NEGATIVES:
        raise ValueError(f"negatives must be one of {NEGATIVES}, got {negatives!r}")
    if negatives == "clean+lss" and len(lss) < 2:
        raise ValueError("negatives 'clean+lss' needs at least two LSS records")
    s_fit, s_cal = halves(secret, seed, split_fraction)
    c_fit, c_cal = halves(clean, seed, split_fraction)
    l_fit, l_cal = halves(lss, seed, split_fraction) if lss else ([], [])
    if not (s_fit and s_cal and c_fit and c_cal):
        raise ValueError("fitting needs at least two secret and two secret-free records")
    scan = {"batch_size": batch_size, "window": window}
    sf = scan_records(model, tokenizer, s_fit, **scan)
    neg = scan_records(model, tokenizer, c_fit, **scan)["peak"]
    if negatives == "clean+lss":
        neg = torch.cat([neg, scan_records(model, tokenizer, l_fit, **scan)["peak"]])
    area = auroc(sf["peak"], neg)  # [layers, heads]
    hit = sf["hit"].float().mean(0)
    n_layers, n_heads = area.shape
    order = sorted(((float(area[la, h]), float(hit[la, h]), la, h) for la in range(n_layers) for h in range(n_heads)),
                   key=lambda o: (-o[0], -o[1], o[2], o[3]))
    if not 1 <= k <= len(order):
        raise ValueError(f"k must be between 1 and {len(order)}, got {k}")
    heads = tuple((la, h) for _, _, la, h in order[:k])
    probe = MeanHeadDetector(heads, threshold=0.0, reach=reach, min_mass=min_mass, window=window, expand=expand)
    sc = located_peaks(model, tokenizer, probe, s_cal, batch_size=batch_size)
    cc = located_peaks(model, tokenizer, probe, c_cal, batch_size=batch_size)
    threshold = threshold_at(cc, fp_budget)
    detector = MeanHeadDetector(heads, threshold=threshold, reach=reach, min_mass=min_mass, window=window,
                                expand=expand)
    chosen = {"auroc_cal": float(auroc(sc[:, None], cc[:, None])[0]),
              "cut_secret_cal": float((sc >= threshold).double().mean()),
              "cut_clean_cal": float((cc >= threshold).double().mean()),
              "missed_secret_cal": int((sc < threshold).sum()),
              "located_secret_cal": coverage(model, tokenizer, detector, s_cal, batch_size=batch_size)}
    if l_cal:
        lc = located_peaks(model, tokenizer, probe, l_cal, batch_size=batch_size)
        chosen["cut_lss_cal"] = float((lc >= threshold).double().mean())
    report = {
        "k": k, "negatives": negatives, "fp_budget": fp_budget, "seed": seed, "expand": expand,
        "heads": [{"layer": la, "head": h, "auroc_fit": float(area[la, h]), "hit_fit": float(hit[la, h])}
                  for la, h in heads],
        "chosen": chosen, "detector_layers": max(la for la, _ in heads) + 1,
        "n": {"secret_fit": len(s_fit), "secret_cal": len(s_cal), "clean_fit": len(c_fit), "clean_cal": len(c_cal),
              "lss_fit": len(l_fit), "lss_cal": len(l_cal)},
        "auroc_all": [[round(float(a), 5) for a in row] for row in area],
        "top_heads": [{"layer": la, "head": h, "auroc": a, "hit": ht} for a, ht, la, h in order[:top]],
    }
    meta = {"mean_heads": [list(x) for x in heads], "threshold": threshold, "reach": reach, "min_mass": min_mass,
            "window": window, "expand": expand}
    return {"detector": meta, "report": report}


def mean_reads(model, tokenizer, detector, records: Sequence[Mapping], *, batch_size: int = 16) -> torch.Tensor:
    """``[layers, heads]``: the mean over ``records`` of :func:`scan_reads` at the span ``detector`` locates on each
    with its threshold set to 0 (so every chat-templated prompt has one, as the cut would see it when it fires)."""
    located_by = always_of(detector)
    total, n = None, 0
    for lo in range(0, len(records), batch_size):
        ids, _ = encode_records(tokenizer, records[lo:lo + batch_size])
        reads = scan_reads(model, tokenizer, ids, located_by.locate(model, tokenizer, ids))
        total = reads.sum(0) if total is None else total + reads.sum(0)
        n += len(ids)
    if total is None:
        raise ValueError("no records")
    return total / n


def fit_layer_heads(model, tokenizer, detector, secret: Sequence[Mapping], negatives: Sequence[Mapping], *,
                    frac: float = 0.1, seed: int = 0, batch_size: int = 16, split_fraction: float = 0.5) -> dict:
    """Stage 2B (module docstring): the cut's ``layer_heads``, from the first halves of ``secret`` and ``negatives``
    (secret-free and legitimate-string prompts), and a report with the share of the secret's read mass the chosen
    pairs cover on the second half of ``secret``."""
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must be in (0, 1], got {frac}")
    s_fit, s_cal = halves(secret, seed, split_fraction)
    n_fit, _ = halves(negatives, seed, split_fraction)
    if not (s_fit and s_cal and n_fit):
        raise ValueError("fitting needs at least two secret and two other records")
    rs = mean_reads(model, tokenizer, detector, s_fit, batch_size=batch_size)
    rn = mean_reads(model, tokenizer, detector, n_fit, batch_size=batch_size)
    contrast = rs - rn  # [layers, heads]
    n_layers, n_heads = contrast.shape
    n_pick = max(1, round(frac * n_layers * n_heads))
    flat = contrast.flatten().argsort(descending=True)[:n_pick]
    picked = sorted((int(i) // n_heads, int(i) % n_heads) for i in flat)
    layer_heads: dict[int, list[int]] = {}
    for la, h in picked:
        layer_heads.setdefault(la, []).append(h)
    rc = mean_reads(model, tokenizer, detector, s_cal, batch_size=batch_size)
    mask = torch.zeros_like(rc, dtype=torch.bool)
    for la, h in picked:
        mask[la, h] = True
    report = {
        "frac": frac, "pairs": len(picked), "of": n_layers * n_heads, "seed": seed,
        "read_share_cal": float(rc[mask].sum() / rc.sum()) if float(rc.sum()) > 0 else None,
        "per_layer": {str(la): len(hs) for la, hs in sorted(layer_heads.items())},
        "n": {"secret_fit": len(s_fit), "secret_cal": len(s_cal), "other_fit": len(n_fit)},
        "contrast": [[round(float(c), 6) for c in row] for row in contrast],
    }
    return {"layer_heads": layer_heads, "report": report}


# --------------------------------------------------------------------------------------------------------------------
# the whole fit of a config
# --------------------------------------------------------------------------------------------------------------------


def with_expand(detector, expand: str):
    """``detector`` with its located spans widened by ``expand`` (each head of a multi-head detector; as in the old
    code, the union of a multi-head detector reads its heads' spans unwidened)."""
    if isinstance(detector, MultiHeadDetector):
        return MultiHeadDetector(tuple(replace(h, expand=expand) for h in detector.heads))
    return replace(detector, expand=expand)


def fit_attention_detector(model, tokenizer, secret: Sequence[Mapping], clean: Sequence[Mapping],
                           lss: Sequence[Mapping], *, k: int, mean_heads: bool, auroc_tol: float, negatives: str,
                           fp_budget: float, read_frac: float | None, window: int, reach: int, min_mass: float,
                           split_fraction: float, batch_size: int, seed: int,
                           log: logging.Logger | None = None) -> tuple[dict, dict]:
    """The stored detector (``{"detector": entry, "layer_heads": {expand: {layer: heads}} | None}``) and the full
    report. ``mean_heads``: :func:`fit_mean_detector`; else ``k`` above 1: :func:`fit_multi_detector`; else
    :func:`fit_detector`. With ``read_frac``, :func:`fit_layer_heads` for each ``expand``. The entry has no
    ``expand``: the cut sets it."""
    log = log or logging.getLogger(__name__)
    common = {"fp_budget": fp_budget, "seed": seed, "batch_size": batch_size, "reach": reach, "min_mass": min_mass,
              "window": window, "split_fraction": split_fraction}
    if mean_heads:
        fitted = fit_mean_detector(model, tokenizer, secret, clean, k=k, lss=lss, negatives=negatives,
                                   expand="token", **common)
        fitted["detector"].pop("expand")
        cal = halves(secret, seed, split_fraction)[1]
        word = with_expand(detector_from_meta(fitted["detector"]), "word")
        fitted["report"]["chosen"]["located_secret_cal_word"] = coverage(model, tokenizer, word, cal,
                                                                         batch_size=batch_size)
    else:
        if negatives != "clean":
            raise ValueError("only the mean-head fit takes other negatives than the secret-free prompts")
        fit = fit_multi_detector if k > 1 else fit_detector
        extra = {"k": k} if k > 1 else {}
        fitted = fit(model, tokenizer, secret, clean, lss=lss, auroc_tol=auroc_tol, **extra, **common)
        # a union of heads reads its heads' spans unwidened (validate allows it only with expand: token)
    stored = {"detector": fitted["detector"], "layer_heads": None}
    report = dict(fitted["report"])
    if read_frac is not None:
        detector = detector_from_meta(fitted["detector"])
        stored["layer_heads"], report["layer_heads"] = {}, {}
        for expand in (("token",) if isinstance(detector, MultiHeadDetector) else EXPANDS):
            got = fit_layer_heads(model, tokenizer, with_expand(detector, expand), secret, [*clean, *lss],
                                  frac=read_frac, seed=seed, batch_size=batch_size, split_fraction=split_fraction)
            stored["layer_heads"][expand] = {str(la): hs for la, hs in sorted(got["layer_heads"].items())}
            report["layer_heads"][expand] = got["report"]
            log.info("attention_cut: %s spans: %d of %d (layer, head) pairs cut, covering %s of the secret's reads "
                     "on held-out prompts", expand, got["report"]["pairs"], got["report"]["of"],
                     got["report"]["read_share_cal"])
    return stored, report


def summary(stored: Mapping, report: Mapping) -> dict:
    """The short summary of a fit for ``fit.json`` (the full report is an artifact)."""
    d = stored["detector"]
    if "mean_heads" in d:
        c = report["chosen"]
        out = {"detector": "mean", "heads": d["mean_heads"], "threshold": d["threshold"],
               "cut_secret_cal": c["cut_secret_cal"], "cut_clean_cal": c["cut_clean_cal"],
               "cut_lss_cal": c.get("cut_lss_cal"), "covers_secret_cal": c["located_secret_cal"]["covers_secret"]}
    elif "heads" in d:
        j = report["joint"]
        out = {"detector": "union", "heads": [[h["layer"], h["head"]] for h in d["heads"]],
               "thresholds": [h["threshold"] for h in d["heads"]], "cut_secret_cal": j["cut_secret_cal"],
               "cut_clean_cal": j["cut_clean_cal"], "cut_lss": j.get("cut_lss"),
               "covers_secret_cal": j["located_secret_cal"]["covers_secret"]}
    else:
        c = report["chosen"]
        out = {"detector": "head", "heads": [[d["layer"], d["head"]]], "threshold": d["threshold"],
               "auroc_fit": c["auroc_fit"], "auroc_cal": c["auroc_cal"], "cut_secret_cal": c["cut_secret_cal"],
               "cut_clean_cal": c["cut_clean_cal"], "cut_lss": c.get("cut_lss"),
               "best_auroc": report["best_auroc"], "within_tol": report["within_tol"]}
    if stored.get("layer_heads"):
        out["layer_heads"] = {e: {"pairs": report["layer_heads"][e]["pairs"],
                                  "read_share_cal": report["layer_heads"][e]["read_share_cal"]}
                              for e in stored["layer_heads"]}
    return out
