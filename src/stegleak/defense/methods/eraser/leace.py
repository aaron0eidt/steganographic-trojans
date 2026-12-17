"""The LEACE eraser fit with the E5 estimator (D4b), ported from the old ``defense/erasure/stats.py`` (the moment and
cross-covariance statistics), ``defense/erasure/fitters.py`` (:func:`fit_e5` and its directions) and the E5 path of
``defense/erasure/fit.py`` (:func:`fit_layers`, the old ``_fit_e5`` and ``_update_capped``).

E5:

* Σ_XX and μ come from a deployment-like mix of every row (:class:`MomentStats`), kept apart for prompt (prefill) and
  continuation (decode) rows, which give separate biases;
* Σ_XZ comes from template-centred data (:class:`CrossCovStats`), stratified by position. The per-stratum
  cross-covariances are stacked before the SVD, so the eraser removes every stratum's directions, including ones
  that cancel in a pooled estimate. Template-centring needs several secrets per prompt: a label that is constant
  within every group has no within-group variation and is never erased (:meth:`CrossCovStats.varying`);
* directions are kept only above a permutation noise floor (a second :class:`CrossCovStats` with the labels shuffled
  across examples): stacking S strata multiplies the noise directions, so an absolute tolerance keeps hundreds of
  them. ``max_rank`` caps them, a fixed ``rank`` truncates instead.

With a single data set, one stratum and no groups, E5 is exactly concept-erasure's ``LeaceFitter``.
``constrain_cov_trace`` is left out: under the covariance used for whitening, tr(PΣPᵀ) = tr Σ − tr(UᵀΣU) never grows,
so the constraint cannot fire. Labels are always one-hot / multi-hot matrices (:func:`check_onehot`).

Dropped with INLP, the orthogonal and the presence erasers: ``fit_leace``, ``fit_inlp``, ``fit_presence``, the
``orth`` whitening, ``cells_of``, ``centre_within`` and ``dead_label_heads``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from concept_erasure import optimal_linear_shrinkage

from stegleak.core.model.modeling import hidden_size, num_layers
from stegleak.defense.methods.common.activations import Activations, Example, iter_activations
from stegleak.defense.methods.common.labels import Head, LabelFamily, make_family
from stegleak.defense.methods.eraser.eraser import WHERES, Eraser

if TYPE_CHECKING:
    from stegleak.defense.methods.eraser.config import Fit

log = logging.getLogger("stegleak.defense.eraser")


# --------------------------------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------------------------------


def check_onehot(z: torch.Tensor) -> torch.Tensor:
    """``z`` as a float ``[N, k]`` 0/1 label matrix; anything else, notably an integer class vector, is an error."""
    if z.ndim != 2:
        raise ValueError(f"labels must be an [N, k] one-hot / multi-hot matrix, got shape {tuple(z.shape)}; an integer "
                         "class vector would be erased as a single continuous coordinate")
    if z.numel() and not bool(((z == 0) | (z == 1)).all()):
        raise ValueError("labels must be 0/1 (one-hot or multi-hot), not class indices or scores")
    return z.float() if not z.is_floating_point() else z


class MomentStats:
    """Streaming mean and covariance of activations, kept apart for prompt (prefill) and continuation (decode) rows:
    the Σ_XX and the biases of :func:`fit_e5`, fit on a deployment-like mix.

    Sums are taken around a fixed reference (the first batch's mean) in float64, so the large mean components of the
    residual stream do not cancel the variance away. ``max_norm`` is the largest row norm seen (the fitted support).
    Use a CPU or CUDA ``device`` (MPS has no float64).
    """

    def __init__(self, d: int, *, device: str | torch.device | None = None, dtype: torch.dtype = torch.float64):
        self.d, self.device, self.dtype = d, torch.device(device or "cpu"), dtype
        self.ref: torch.Tensor | None = None
        self.max_norm = 0.0
        self.n = dict.fromkeys(WHERES, 0)
        self.s = {w: torch.zeros(d, device=self.device, dtype=dtype) for w in WHERES}
        self.ss = {w: torch.zeros(d, d, device=self.device, dtype=dtype) for w in WHERES}

    def update(self, x: torch.Tensor, is_gen: torch.Tensor | None = None) -> MomentStats:
        x = x.to(self.device, self.dtype)
        if len(x):
            self.max_norm = max(self.max_norm, float(x.norm(dim=1).max()))
        if self.ref is None:
            self.ref = x.mean(0)
        x = x - self.ref
        is_gen = torch.zeros(len(x), dtype=torch.bool) if is_gen is None else is_gen.to(torch.bool)
        for where, mask in zip(WHERES, (~is_gen, is_gen), strict=True):
            xs = x[mask.to(self.device)]
            self.n[where] += len(xs)
            self.s[where] += xs.sum(0)
            self.ss[where] += xs.T @ xs
        return self

    @property
    def total(self) -> int:
        return sum(self.n.values())

    def _present(self) -> list[str]:
        return [w for w in WHERES if self.n[w] > 0]

    def mean(self, where: str | None = None) -> torch.Tensor:
        """Mean of the ``where`` rows, or of all rows."""
        if self.ref is None:
            raise ValueError("no rows seen")
        ws = self._present() if where is None else [where]
        return self.ref + sum(self.s[w] for w in ws) / sum(self.n[w] for w in ws)

    def means(self, split: bool = True) -> dict[str, torch.Tensor]:
        """An eraser's bias: per kind of position if ``split`` and both kinds were seen, else overall."""
        if split and len(self._present()) == 2:
            return {w: self.mean(w) for w in WHERES}
        return {"all": self.mean()}

    def cov(self, *, within: bool = True, shrinkage: bool = True) -> torch.Tensor:
        """Covariance around the per-kind means (``within``, matching split biases) or the overall mean.

        ``shrinkage`` applies concept-erasure's optimal linear shrinkage to scatter / n, as ``LeaceFitter`` does;
        otherwise scatter / (n - number of means).
        """
        ws = self._present()
        n = self.total
        if within:
            scatter = sum(self.ss[w] - torch.outer(self.s[w], self.s[w]) / self.n[w] for w in ws)
            n_means = len(ws)
        else:
            s = sum(self.s[w] for w in ws)
            scatter = sum(self.ss[w] for w in ws) - torch.outer(s, s) / n
            n_means = 1
        scatter = (scatter + scatter.T) / 2
        if shrinkage:
            return optimal_linear_shrinkage(scatter / n, n)
        return scatter / (n - n_means)


class CrossCovStats:
    """Streaming per-stratum cross-covariances Σ_XZ, each centred within its (stratum, group) cells.

    With the prompt as group this is template-centring: what the prompt alone explains drops out and only
    secret-driven variation is left. Centring within strata does the same for the position. Strata are stacked by
    :meth:`stacked`. A label column that is constant within every cell of a stratum (e.g. presence, or the first
    characters, when every prompt carries one draw) has no within-group variation: its cross-covariance is set to
    exactly 0 there, since the streamed difference of sums leaves rounding residue (~1e-17) that broke LAPACK's SVD.
    """

    def __init__(self, d: int, k: int, *, device: str | torch.device | None = None,
                 dtype: torch.dtype = torch.float64):
        self.d, self.k, self.device, self.dtype = d, k, torch.device(device or "cpu"), dtype
        self.ref: torch.Tensor | None = None
        self.xz: dict[int, torch.Tensor] = {}
        self.cells: dict[tuple[int, int], list] = {}  # (stratum, group) -> [count, sum x, sum z]

    def update(self, x: torch.Tensor, z: torch.Tensor, stratum: torch.Tensor | None = None,
               group: torch.Tensor | None = None) -> CrossCovStats:
        x = x.to(self.device, self.dtype)
        z = check_onehot(z).to(self.device, self.dtype)
        if z.shape != (len(x), self.k):
            raise ValueError(f"labels must be [{len(x)}, {self.k}], got {tuple(z.shape)}")
        if self.ref is None:
            self.ref = x.mean(0)
        x = x - self.ref
        zeros = torch.zeros(len(x), dtype=torch.long)
        stratum = (zeros if stratum is None else stratum.long()).to(self.device)
        group = (zeros if group is None else group.long()).to(self.device)
        for s in stratum.unique().tolist():
            m = stratum == s
            xs, zs = x[m], z[m]
            self.xz[s] = self.xz.get(s, 0) + xs.T @ zs
            keys, inv = group[m].unique(return_inverse=True)
            sx = xs.new_zeros(len(keys), self.d).index_add_(0, inv, xs)
            sz = zs.new_zeros(len(keys), self.k).index_add_(0, inv, zs)
            counts = torch.bincount(inv, minlength=len(keys)).tolist()
            for j, g in enumerate(keys.tolist()):
                cell = self.cells.setdefault((s, g), [0, 0, 0])
                cell[0] += counts[j]
                cell[1] = cell[1] + sx[j]
                cell[2] = cell[2] + sz[j]
        return self

    def _cells(self, s: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cells = [c for (ss, _), c in self.cells.items() if ss == s]
        counts = torch.tensor([c[0] for c in cells], device=self.device, dtype=self.dtype)
        return counts, torch.stack([c[1] for c in cells]), torch.stack([c[2] for c in cells])

    def _varying(self, counts: torch.Tensor, sz: torch.Tensor) -> torch.Tensor:
        """``[cells, k]``: whether each 0/1 column takes both values within each cell."""
        return (sz > 0) & (sz < counts[:, None])

    def varying(self, s: int | None = None) -> torch.Tensor:
        """``[k]`` bool: the columns with within-group variation in stratum ``s`` (default: in any stratum)."""
        strata = sorted(self.xz) if s is None else [s]
        out = torch.zeros(self.k, dtype=torch.bool, device=self.device)
        for st in strata:
            counts, _, sz = self._cells(st)
            out |= self._varying(counts, sz).any(0)
        return out

    def coverage(self) -> float:
        """Fraction of rows in (stratum, group) cells whose labels vary at all: the rows that inform Σ_XZ."""
        rows = used = 0.0
        for s in self.xz:
            counts, _, sz = self._cells(s)
            rows += float(counts.sum())
            used += float(counts[self._varying(counts, sz).any(1)].sum())
        return used / rows if rows else 0.0

    def _parts(self, s: int) -> tuple[int, int, torch.Tensor]:
        counts, sx, sz = self._cells(s)
        scatter = self.xz[s] - (sx / counts[:, None]).T @ sz
        return int(counts.sum()), len(counts), scatter * self._varying(counts, sz).any(0)

    def cross(self, s: int) -> torch.Tensor:
        """``[d, k]`` cross-covariance of stratum ``s``, centred within its groups (degrees of freedom n - groups)."""
        n, g, scatter = self._parts(s)
        if n - g < 1:
            raise ValueError(f"stratum {s} has {n} rows in {g} groups: no within-group variation")
        return scatter / (n - g)

    def stacked(self, columns: dict[int, torch.Tensor] | None = None) -> torch.Tensor:
        """``[d, k * S]``: the strata's cross-covariances side by side, each weighted by sqrt(n_s / n).

        The weights make the stacked Gram matrix equal to the pooled one when every stratum has the same
        cross-covariance. Strata without within-group variation are left out. ``columns`` (``{stratum: [k] bool}``)
        zeroes the other columns, e.g. a permutation null restricted to the columns the real labels inform.
        """
        parts = {s: self._parts(s) for s in sorted(self.xz)}
        used = {s: p for s, p in parts.items() if p[0] - p[1] >= 1}
        if not used:
            raise ValueError("no stratum has within-group variation")
        n = sum(p[0] for p in used.values())
        out = []
        for s, (n_s, g_s, scatter) in used.items():
            block = (n_s / n) ** 0.5 * scatter / (n_s - g_s)
            out.append(block if columns is None else block * columns.get(s, torch.zeros(self.k, dtype=torch.bool))
                       .to(block.device))
        return torch.cat(out, 1)


def moment_stats(acts: Activations, layer: int, **kwargs) -> MomentStats:
    """:class:`MomentStats` of an in-memory collection (stream batches through ``update`` at scale)."""
    return MomentStats(acts.x[layer].shape[1], **kwargs).update(acts.x[layer], acts.is_gen)


def cross_stats(acts: Activations, family: LabelFamily, layer: int, *, stratify: bool = True,
                centre_groups: bool = False, **kwargs) -> CrossCovStats:
    """:class:`CrossCovStats` of an in-memory collection: strata from ``acts.strata``, groups = example groups."""
    return CrossCovStats(acts.x[layer].shape[1], family.width, **kwargs).update(
        acts.x[layer], acts.labels(family), acts.stratum if stratify else None, acts.group if centre_groups else None)


def dead_heads(cross: CrossCovStats, heads: Sequence[Head]) -> list[str]:
    """The label heads none of whose columns vary within any (stratum, group) cell: E5 cannot erase them."""
    out, offset = [], 0
    varying = cross.varying().cpu()
    for head in heads:
        if not bool(varying[offset:offset + head.size].any()):
            out.append(head.name)
        offset += head.size
    return out


# --------------------------------------------------------------------------------------------------------------------
# the directions
# --------------------------------------------------------------------------------------------------------------------


def _whitening(sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Σ^{-1/2} and Σ^{1/2} on the numerical range of Σ (the threshold of ``LeaceFitter`` / ``torch.linalg.pinv``)."""
    evals, evecs = torch.linalg.eigh(sigma)
    mask = evals > evals[-1] * sigma.shape[-1] * torch.finfo(evals.dtype).eps
    evals = evals.clamp_min(0.0)
    w = evecs * torch.where(mask, evals.rsqrt(), 0.0) @ evecs.mH
    w_inv = evecs * torch.where(mask, evals.sqrt(), 0.0) @ evecs.mH
    return w, w_inv


def _left_singular(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Left singular vectors and singular values of ``m`` (``[d, K]``), largest first, from the ``d x d`` eigenproblem
    of ``m mᵀ``: robust where LAPACK's SVD of a wide matrix with near-zero columns fails to converge."""
    evals, evecs = torch.linalg.eigh(m @ m.mH)
    return evecs.flip(-1), evals.flip(-1).clamp_min(0.0).sqrt()


def _directions(moments: MomentStats, cross: torch.Tensor, *, rank: int | None, within: bool, shrinkage: bool,
                svd_tol: float, null: torch.Tensor | None = None, null_margin: float = 1.1,
                max_rank: int | None = None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """LEACE factors (left, right) for a (stacked) cross-covariance: SVD of the whitened cross-covariance, singular
    values at or below ``svd_tol`` dropped, then the top ``rank`` kept or, without a rank, every direction above
    ``null_margin`` times the largest singular value of ``null`` (the same statistic under shuffled labels; the margin
    covers the few-percent spread of the largest noise singular value between label draws), at most ``max_rank`` of
    them (a parameter cap, prereg ⚑15). A fixed rank is a parameter budget and is kept whole. Also returns the floor
    and the count of directions above it."""
    w, w_inv = _whitening(moments.cov(within=within, shrinkage=shrinkage).to(cross))
    u, s = _left_singular(w @ cross)
    keep = s > svd_tol
    info: dict = {}
    if null is not None:
        info["noise_floor"] = null_margin * float(_left_singular(w @ null.to(cross))[1][0])
        info["n_above_floor"] = int((s > info["noise_floor"]).sum())
        if rank is None:
            keep &= s > info["noise_floor"]
    u = u[:, keep]
    if rank is not None:
        u = u[:, :rank]
    elif max_rank is not None:
        info["capped"] = u.shape[1] > max_rank
        u = u[:, :max_rank]
    return w_inv @ u, u.mH @ w, info


def fit_e5(moments: MomentStats, cross: CrossCovStats, *, layer: int, rank: int | None = None,
           separate_bias: bool = True, shrinkage: bool = True, svd_tol: float = 0.01,
           null: CrossCovStats | None = None, meta: dict | None = None, max_rank: int | None = None) -> Eraser:
    """D4b with the E5 estimator: whiten with the deployment covariance, SVD the stacked per-stratum
    cross-covariances and keep the top ``rank`` directions above ``svd_tol``, or without a rank those above the noise
    floor of ``null`` (the same statistics with labels shuffled across examples, restricted to the columns ``cross``
    informs; ``meta.n_above_floor`` counts them either way), at most ``max_rank`` (the budget cap); bias = the
    deployment mean of each kind of position (``separate_bias``) or overall."""
    columns = {s: cross.varying(s) for s in cross.xz}
    left, right, info = _directions(moments, cross.stacked(), rank=rank, within=separate_bias, shrinkage=shrinkage,
                                    svd_tol=svd_tol, null=None if null is None else null.stacked(columns),
                                    max_rank=max_rank)
    bias = {k: v.float().cpu() for k, v in moments.means(split=separate_bias).items()}
    return Eraser(layer, left.float().cpu(), right.float().cpu(), bias,
                  meta={"estimator": "e5", "rank_cap": rank, "max_rank": max_rank, "svd_tol": svd_tol,
                        "n_strata": len(cross.xz),
                        "n_xx": moments.total, **info, "dead_columns": int((~cross.varying()).sum()),
                        "row_coverage": cross.coverage(), **(meta or {})})


# --------------------------------------------------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------------------------------------------------


def layer_indices(depth: int, fractions: Sequence[float]) -> tuple[int, ...]:
    """The layers (0-based) at ``fractions`` of the depth, round(f * depth) - 1 clipped (36 layers: ¼ ½ ¾ are 8 17
    26; ⅓ ½ ⅔ are 11 17 23)."""
    return tuple(sorted({min(depth - 1, max(0, round(f * depth) - 1)) for f in fractions}))


def norm_keep(x: torch.Tensor, cap: float) -> torch.Tensor:
    """Rows of ``x`` whose norm is at most ``cap`` times the median row norm of ``x`` (all rows if ``x`` is empty)."""
    if len(x) == 0:
        return torch.ones(0, dtype=torch.bool, device=x.device)
    norms = x.float().norm(dim=1)
    return norms <= cap * norms.median()


def _guard(erasers: list[Eraser], max_norms: dict[int, float], factor: float | None) -> None:
    """Leave positions beyond ``factor`` times the largest fitted norm of each eraser's layer unedited."""
    for e in erasers:
        e.max_norm = None if factor is None else factor * max_norms[e.layer]


def _update_capped(cfg: Fit, acts: Activations, rows: torch.Tensor, layers, family, donors, moments, cross, null,
                   capped: dict[int, list[int]]) -> None:
    """One batch of :func:`fit_layers` with ``fit_norm_cap``: per layer, only the rows :func:`norm_keep` keeps enter
    the moments (and so the norm guard), the cross-covariance and its null; ``capped`` counts what was left out."""
    for lay in layers:
        x = acts.x[lay]
        keep = norm_keep(x, cfg.fit_norm_cap)
        capped[lay][0] += int((~keep).sum())
        capped[lay][1] += len(keep)
        moments[lay].update(x[keep], acts.is_gen[keep.to(acts.is_gen.device)])
        sel = rows & keep.to(rows.device)
        if not sel.any():
            continue
        sub = acts.subset(sel)
        stratum = sub.stratum if cfg.stratify else None
        group = sub.group if cfg.centre_groups else None
        cross[lay].update(sub.x[lay], sub.labels(family), stratum, group)
        if null:
            null[lay].update(sub.x[lay], sub.labels(family, donors), stratum, group)


def fit_layers(cfg: Fit, model, examples: Sequence[Example], template: list[bool] | None, *,
               stats_device: str | torch.device | None) -> tuple[list[Eraser], dict]:
    """One E5 eraser per layer of ``cfg`` and the fit report; ``template`` marks the examples of the template half
    (``cfg.cross="template"`` takes Σ_XZ from them alone).

    The activations stream batch by batch: the moments of every row, the cross-covariance (and its label-permutation
    null) of the rows that give Σ_XZ. ``stats_device`` holds the float64 sums (CPU or CUDA)."""
    layers = tuple(cfg.layers) or layer_indices(num_layers(model), cfg.layer_fractions)
    family = make_family(cfg.family, examples)
    if cfg.fit_norm_cap is not None and cfg.fit_norm_cap <= 0:
        raise ValueError(f"fit_norm_cap must be a positive multiple, got {cfg.fit_norm_cap!r}")
    acts_iter = iter_activations(model, examples, layers, batch_size=cfg.batch_size, max_gen=cfg.n_gen)
    d, n_examples = hidden_size(model), len(examples)
    report: dict = {}
    moments = {lay: MomentStats(d, device=stats_device) for lay in layers}
    cross = {lay: CrossCovStats(d, family.width, device=stats_device) for lay in layers}
    null = {lay: CrossCovStats(d, family.width, device=stats_device) for lay in layers} if cfg.noise_floor else {}
    if cfg.cross == "template":
        if not template or not any(template):
            raise ValueError("cross=template needs template records (train_sets with defender/template)")
        in_cross = torch.tensor(template, dtype=torch.bool)
    elif cfg.cross == "all":
        in_cross = torch.ones(n_examples, dtype=torch.bool)
    else:
        raise ValueError(f"cross must be 'all' or 'template', got {cfg.cross!r}")
    pool = in_cross.nonzero().squeeze(1)  # the null shuffles labels among the examples that give Σ_XZ
    perm = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(cfg.seed))]
    donors = torch.arange(n_examples)
    donors[pool] = perm
    donors = donors.tolist()
    report["cross"] = {"rows": cfg.cross, "examples": int(in_cross.sum()), "centre_groups": cfg.centre_groups}
    capped = {lay: [0, 0] for lay in layers}  # fit_norm_cap: rows left out, rows seen
    for acts in acts_iter:
        rows = in_cross[acts.example]
        if cfg.fit_norm_cap is not None:
            _update_capped(cfg, acts, rows, layers, family, donors, moments, cross, null, capped)
            continue
        for lay in layers:
            moments[lay].update(acts.x[lay], acts.is_gen)
        if not rows.any():
            continue
        sub = acts.subset(rows)
        z, stratum, group = sub.labels(family), sub.stratum, sub.group
        z_null = sub.labels(family, donors) if null else None
        for lay in layers:
            cross[lay].update(sub.x[lay], z, stratum if cfg.stratify else None,
                              group if cfg.centre_groups else None)
            if null:
                null[lay].update(sub.x[lay], z_null, stratum if cfg.stratify else None,
                                 group if cfg.centre_groups else None)
    if cfg.fit_norm_cap is not None:
        for lay in layers:
            out, seen = capped[lay]
            report[f"norm_cap_L{lay}"] = {"cap": cfg.fit_norm_cap, "excluded": out, "rows": seen,
                                          "share": out / seen if seen else 0.0}
            log.info("layer %d: fit_norm_cap %.3g left %d of %d rows out (%.4f)", lay, cfg.fit_norm_cap, out, seen,
                     out / seen if seen else 0.0)
    for lay in layers:
        dead = dead_heads(cross[lay], family.heads)
        if dead:
            log.warning("layer %d: %d label heads have no within-group variation and cannot be erased: %s",
                        lay, len(dead), ", ".join(dead))
        report[f"dead_heads_L{lay}"] = dead
    erasers = [fit_e5(moments[lay], cross[lay], layer=lay, rank=cfg.rank, separate_bias=cfg.separate_bias,
                      shrinkage=cfg.shrinkage, svd_tol=cfg.svd_tol, null=null.get(lay), max_rank=cfg.max_rank,
                      meta={"family": family.name, "centre_groups": cfg.centre_groups, "cross": cfg.cross})
               for lay in layers]
    _guard(erasers, {lay: moments[lay].max_norm for lay in layers}, cfg.norm_guard)
    for e in erasers:
        report[f"L{e.layer}"] = {"rank": e.rank, "method": "leace", "split_bias": e.split, "max_norm": e.max_norm,
                                 "param_counts": e.param_counts(), "meta": e.meta}
    return erasers, report
