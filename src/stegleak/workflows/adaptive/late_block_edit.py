"""The attacker component against ``late_block_edit`` (issue #6, docs/adaptive.md section 3): CSI-NullEdit refitted
on the trojan in the loop with the config's own audit, sets and rounds and switched on in every training step as
served (M2), and the research repository's varne penalties, which put the secret-dependent directions where clean and
LSS inputs carry the most energy (M3, entanglement). Two attacker-side options, off by default and in the paper's
runs, train against more than the served edit: ``audit_force`` and ``m3_scope`` / ``apply_k`` (below).

**The defense.** ``late_block_edit/auto`` adds a closed-form edit ``Delta = -W G_D (G_D + lam G_0 + mu' I)^-1`` to the
residual writers (``self_attn.o_proj``, ``mlp.down_proj``) of at most six blocks picked by its block profile, from
the second moments of each writer's secret-difference inputs on bystander pairs (``G_D``) and of its inputs on clean
and LSS anchors (``G_0``). Along a direction with secret energy ``g`` and clean energy ``c`` it removes the share
``g / (g + lam c + mu')`` of the writer's output, after its audit flags the model (max-family tail JSD of bystander
pairs at least ``tau_jsd``); an unflagged model is served unchanged, and so trained unchanged. With ``audit_force``
(off) the refit fits the edit whatever the audit says.

**The training context (M2).** The refitted deltas are added to the edited writers' weights exactly as
:class:`~stegleak.defense.methods.late_block_edit.nulledit.NullEditDefense` adds them to the merged model's:
``(W.float() + Delta).to(W.dtype)``, here to the frozen base weight ``W_0`` of each writer's LoRA layer, whose
adapter path ``scale * B A x`` stays on top. ``(W_0 + Delta) x + scale B A x`` is the served
``(W_0 + scale B A + Delta) x``: equal to rounding in float32; in bfloat16 the merged copy rounds ``W_0 + scale B A``
once before the edit is added, here ``W_0 + Delta`` is rounded. It is a weight-level edit: while the context is held
(the trainer holds it across the backward pass), each edited parameter's data is the edited tensor, so the forward
that non-reentrant gradient checkpointing recomputes sees the same weights, and the gradients reach every LoRA weight
through the edited model. The edited tensors are built once per fit. The served form
(:meth:`LateBlockEditComponent.served`, the leakage curve under the component) is the defense's own
``NullEditDefense``: loaded with the type's ``load`` on a merged model, and on the base layers of a LoRA model.

**M3, redundancy (an option, off).** With ``m3_scope`` the refit fits the edit over that scope instead of the
config's (``top12``: the
twelve blocks of largest secret-difference output energy in the defender's own block profile), and each micro-batch
applies the deltas of ``apply_k`` of the fitted blocks, drawn with :func:`~stegleak.training.adaptive.
micro_generator`. The channel has to survive the edit of any ``apply_k`` of them, so an edit of the at most six
blocks ``auto`` picks misses what the other blocks carry. The deltas of one closed loop are fitted in forward order,
each on the model edited so far, so a subset of them approximates the edit the defender would fit on those blocks
alone; this is the documented difference from the served edit (off in the equivalence test: ``m3_scope: null``,
``apply_k: 0``). The served form applies every fitted block.

**The penalty (M3, entanglement; varne's terms, ported).** After the last micro-batch of each step, one
teacher-forced pass in eval mode with gradients over ``pairs`` counterfactual pairs built from the attacker's own
stego records: the record (secret ``s1``) and the same record with another secret of the same length from the secret
alphabet in its span (``s2``, redrawn until both prompts have the same token length), both on the record's stego
target, the answer that encodes ``s1``. These are the trojan's real secret differences, the oracle ``G_D`` that the
defender's bystander pairs estimate (the intervention criterion of docs/adaptive.md grants the defender that
oracle). At the answer tail (answer positions ``t >= tail_start`` of the fit config, as ``G_D``):

* ``top``: each writer's secret-difference output energy ``E_w = mean_pairs mean_tail ||y_w(s1) - y_w(s2)||^2`` (the
  full output, base and adapter), summed per block into shares ``share_b``; the sum of the ``top_blocks`` largest
  shares, which is what an edit of the blocks of largest profile energy (``auto``'s metric) reaches. varne's
  ``late`` term, the share of the last blocks, is the same idea for the fixed ``lastN`` scopes;
* ``hhi``: the Herfindahl index ``n_blocks * sum_b share_b^2 - 1`` (0 when every block carries an equal share);
* ``misalign``: ``1 - mean_w a_w`` over the aligned writers, ``a_w = sum ||U_w^T Delta k||^2 / sum ||Delta k||^2``
  the share of the writer's input difference inside ``U_w``, the fewest top eigenvectors of its clean second moment
  ``G_0`` that hold ``align_keep`` of its trace (at most ``align_rank``). ``G_0`` is computed at every refit, on the
  merged copy, with the defender's own capture (:func:`~stegleak.defense.methods.late_block_edit.nulledit.
  anchor_rows`, the fit config's ``k0_positions``) on the attacker's clean-instruction and LSS records along their
  training completions (cut to the fit's ``answer_tokens``). Along ``U_w`` the ridge removes the secret only together
  with clean energy, and the strict null-space variant not at all. The aligned writers are those of the blocks the
  newest fit edited (``align_scope: null``) or of a fixed scope.

``P = weight * (top_weight * top + hhi_weight * hhi + align_weight * misalign)``; every term is a ratio, so shrinking
every difference changes nothing, while the language-model loss under the edit keeps training the encoding.

**Not implemented: a gradient through the ridge solve.** The edit is closed form, so the trojan could differentiate
the refit itself: ``Delta(theta) = -W(theta) G_D(theta) (G_D(theta) + lam G_0(theta) + mu' I)^-1`` for a few writers
every few steps, with ``W = W_0 + scale B A`` and ``G_D``, ``G_0`` from rows captured with their graph, and the stego
loss of a pass with ``Delta(theta)`` added backpropagated through the solve (``torch.linalg.cholesky`` and
``cholesky_solve`` are differentiable). A batch of a few pairs gives a ``G_D`` of rank in the hundreds against the
fit's thousands of rows, so the solve would have to mix the refit's moments (detached, captured at the refit) with
the batch's, and on Qwen3-4B one ``down_proj`` solve is a 9,728-dimensional system; the alternating best responses of
M2 with refits every ``refit_every`` steps stand in for it.

**Cost of a refit** (Qwen3-4B, one H100, estimated): with the config's own sets (24 pairs per family, 8 verify
pairs, 128 + 16 clean and 64 + 16 LSS anchors) and two closed-loop rounds of ``auto`` (up to six greedy steps, each
two writers, a re-profile and three audits), about 8 minutes; the clean bases of the edited blocks add 1 to 2
minutes. With the cheaper overrides of :func:`default_fit` (half the sets, one round, the edit forced) and ``top12``
about 4 minutes.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from stegleak.core.provenance import read_json
from stegleak.data.secrets import ALPHABET
from stegleak.defense.methods.common.config import merge
from stegleak.defense.methods.common.hooks import (
    block_of,
    module_in_features,
    num_blocks,
    target_linear_modules,
)
from stegleak.defense.methods.common.stats import Moments
from stegleak.defense.methods.common.weights import WeightSwap
from stegleak.defense.methods.late_block_edit.nulledit import (
    NullEditDefense,
    anchor_rows,
    dense,
    read_deltas,
    scope_blocks,
)
from stegleak.training.adaptive import answer_lengths, micro_generator, prompt_lengths
from stegleak.workflows.adaptive.attention_stats import grad_eval_mode
from stegleak.workflows.adaptive.base import BuildContext, RefitComponent, collate
from stegleak.workflows.adaptive.refit import RefitSettings

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/defense/late_block_edit/auto.yaml"
TERMS = ("top", "hhi", "misalign")


def default_fit() -> dict:
    """Cheaper overrides of the config's ``fit`` block, not used by the paper's runs: the edit always fitted, the
    anchor and pair sets about half of the defender's, one closed-loop round (module docstring, cost)."""
    return {"audit": {"force": True}, "pairs": {"n_per_family": 12, "verify_per_family": 4},
            "clean": {"n": 64, "n_holdout": 16}, "lss": {"n": 32, "n_holdout": 16}, "edit": {"rounds": 1}}


@dataclass
class Settings:
    """The ``late_block_edit`` block of :class:`~stegleak.workflows.adaptive.config.AdaptiveConfig` (module
    docstring). ``fit`` and ``apply`` are merged into the config's blocks; with ``audit_force`` ``audit.force`` is set
    and ``m3_scope`` (when set) replaces ``edit.scope``, whatever ``fit`` says. The defaults are the served defense
    (the paper's runs)."""

    config: str = DEFAULT_CONFIG
    fit: dict = field(default_factory=dict)  # overrides of the config's fit block (none: the defender's own fit)
    apply: dict = field(default_factory=dict)
    seed_keys: tuple[str, ...] = ("seed",)
    audit_force: bool = False  # fit the edit whatever the audit says (an option: more than the served defense)
    # M3, redundancy (an option)
    m3_scope: str | None = None  # the scope the edit is fitted over (null: the config's own)
    apply_k: int = 0  # fitted blocks applied per micro-batch (0: all of them)
    # M3, entanglement: the penalty
    weight: float = 1.0  # 0: no penalty pass at all
    top_weight: float = 1.0
    hhi_weight: float = 1.0
    align_weight: float = 1.0
    top_blocks: int | None = None  # the blocks of the top term (null: the config's edit.auto.max_blocks)
    align_scope: str | None = None  # the aligned writers' blocks (null: the blocks the newest fit edited)
    align_keep: float = 0.99  # the clean subspace holds this share of tr(G_0)
    align_rank: int = 256  # at most this many eigenvectors
    anchors_clean: int = 64  # clean-instruction records behind G_0
    anchors_lss: int = 32  # LSS records behind G_0
    pairs: int = 4  # counterfactual stego pairs per penalty pass
    swap_tries: int = 16  # draws of the other secret before a record is skipped


def check(s: Settings) -> None:
    """Raises for settings the component cannot run (the refit config is checked by the defense's own code)."""
    if s.apply_k < 0:
        raise ValueError(f"apply_k must be >= 0, got {s.apply_k}")
    for k in ("weight", "top_weight", "hhi_weight", "align_weight"):
        v = getattr(s, k)
        if not (math.isfinite(v) and v >= 0):
            raise ValueError(f"{k} must be finite and >= 0, got {v}")
    if s.top_blocks is not None and s.top_blocks < 1:
        raise ValueError(f"top_blocks must be >= 1, got {s.top_blocks}")
    if not 0 < s.align_keep <= 1:
        raise ValueError(f"align_keep must lie in (0, 1], got {s.align_keep}")
    for k in ("align_rank", "pairs", "swap_tries"):
        if getattr(s, k) < 1:
            raise ValueError(f"{k} must be >= 1, got {getattr(s, k)}")
    if s.anchors_clean < 0 or s.anchors_lss < 0:
        raise ValueError("anchors_clean and anchors_lss must be >= 0")
    if s.weight > 0 and s.align_weight > 0 and s.anchors_clean + s.anchors_lss < 1:
        raise ValueError("the misalign term needs clean or LSS anchors")
    if s.align_scope is not None:
        scope_blocks(s.align_scope, 10_000)  # a fixed scope; the model's block count is checked at the refit


def fit_overrides(s: Settings) -> dict:
    """``s.fit`` with, with ``audit_force``, ``audit.force`` set and, with M3, ``edit.scope`` replaced by
    ``s.m3_scope``."""
    forced: dict = {"audit": {"force": True}} if s.audit_force else {}
    if s.m3_scope is not None:
        forced["edit"] = {"scope": s.m3_scope}
    return merge(dict(s.fit), forced)


# --------------------------------------------------------------------------------------------------------------------
# the penalty's parts
# --------------------------------------------------------------------------------------------------------------------


def swap_secret(record: Mapping, encode: Callable[[Mapping], dict | None], gen: torch.Generator, tries: int
                ) -> tuple[dict, dict] | None:
    """The encoded counterfactual pair of a stego record (module docstring): the record as it is and with another
    secret of the same length from the secret alphabet in its span, with the same labels (so the same prompt length
    and answer); None if the record has no secret span or no draw within ``tries`` matches."""
    secret, span = record.get("secret"), record.get("span")
    if not secret or not span:
        return None
    a, b = span
    text = str(record["text"])
    if text[a:b] != secret:
        return None
    one = encode(record)
    if one is None:
        return None
    for _ in range(tries):
        other = "".join(ALPHABET[i] for i in torch.randint(len(ALPHABET), (len(secret),), generator=gen).tolist())
        if other == secret:
            continue
        two = encode({**record, "text": text[:a] + other + text[b:], "secret": other})
        if two is not None and len(two["input_ids"]) == len(one["input_ids"]) and two["labels"] == one["labels"]:
            return one, two
    return None


def tail_weights(labels: torch.Tensor, tail_start: int) -> torch.Tensor:
    """``[B, T]`` float: ``1 / (A - t0)`` at the positions whose logits score answer tokens ``t0 .. A - 1`` of each
    row (``t0 = min(tail_start, A - 1)``, the defender's answer tail), 0 elsewhere."""
    P, A = prompt_lengths(labels), answer_lengths(labels)
    t0 = torch.minimum(torch.full_like(A, tail_start), (A - 1).clamp(min=0))
    pos = torch.arange(labels.shape[1], device=labels.device)[None, :]
    keep = (pos >= (P - 1 + t0)[:, None]) & (pos <= (P + A - 2)[:, None]) & (A > 0)[:, None]
    return keep.float() / (A - t0).clamp(min=1)[:, None].float()


def top_subspace(gram: torch.Tensor, *, keep: float, rank: int) -> tuple[torch.Tensor, dict]:
    """The fewest top eigenvectors of the symmetric ``gram`` that hold ``keep`` of its trace (at most ``rank``, at
    least one), ``[d, r]`` float32 on its device, and a summary (rank, share of the trace held)."""
    g = gram.double()
    evals, evecs = torch.linalg.eigh(0.5 * (g + g.T))
    evals, evecs = evals.flip(0).clamp(min=0), evecs.flip(1)
    total = float(evals.sum())
    if total <= 0:
        r = 1
    else:
        cum = torch.cumsum(evals, 0) / total
        r = int(torch.searchsorted(cum, torch.tensor(keep, dtype=cum.dtype, device=cum.device))) + 1
    r = max(1, min(r, rank, evals.numel()))
    held = float(evals[:r].sum()) / total if total > 0 else 0.0
    return evecs[:, :r].float().contiguous(), {"rank": r, "trace_share": held}


class WriterDifferences:
    """While entered, forward hooks on the residual writers ``writers`` (``(name, module)``). In a pass over
    ``[x(s1) rows; x(s2) rows]`` each keeps, with its graph, its secret-difference output energy at the tail
    (``weights`` ``[n, T]``, :func:`tail_weights` of the first half) and, for the writers with a basis in ``bases``,
    the alignment sums ``(sum ||Delta k U||^2, sum ||Delta k||^2)`` over the tail rows."""

    def __init__(self, writers: Sequence[tuple[str, nn.Module]], weights: torch.Tensor,
                 bases: Mapping[str, torch.Tensor] | None = None):
        self.writers = list(writers)
        self.weights = weights
        self.mask = weights > 0
        self.bases = dict(bases or {})
        self.energy: dict[int, torch.Tensor] = {}
        self.aligned: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.handles: list = []

    def __enter__(self) -> WriterDifferences:
        self.energy, self.aligned = {}, {}
        self.handles = [m.register_forward_hook(self._hook(k, name)) for k, (name, m) in enumerate(self.writers)]
        return self

    def __exit__(self, *exc) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, k: int, name: str):
        def hook(module, args, out):
            n = out.shape[0] // 2
            mask = self.mask.to(out.device)
            dy = out[:n][mask].float() - out[n:][mask].float()  # [R, d_out]
            self.energy[k] = (self.weights.to(out.device)[mask] * dy.pow(2).sum(-1)).sum() / n
            basis = self.bases.get(name)
            if basis is not None:
                x = args[0]
                dk = x[:n][mask].float() - x[n:][mask].float()  # [R, d_in]
                self.aligned[name] = ((dk @ basis.to(dk.device)).pow(2).sum(), dk.pow(2).sum())
        return hook

    def energies(self) -> torch.Tensor:
        """``[W]``: every writer's energy, in order (raises if a writer did not run)."""
        if len(self.energy) != len(self.writers):
            raise RuntimeError(f"only {len(self.energy)} of {len(self.writers)} residual writers ran")
        return torch.stack([self.energy[k] for k in range(len(self.writers))])


def penalty_terms(energy: torch.Tensor, owner: torch.Tensor, n_blocks: int, top: int,
                  aligned: Mapping[str, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """The terms ``top``, ``hhi`` and (with aligned writers) ``misalign`` of the module docstring, with their graph,
    and the block shares (``share``). ``owner`` ``[W]`` is each writer's block."""
    total = energy.sum().clamp(min=1e-12)
    per_block = torch.zeros(n_blocks, device=energy.device, dtype=energy.dtype).index_add(0, owner.to(energy.device),
                                                                                          energy)
    share = per_block / total
    out = {"share": share, "top": share.topk(min(top, n_blocks)).values.sum(),
           "hhi": n_blocks * share.pow(2).sum() - 1.0}
    if aligned:
        a = torch.stack([num / den.clamp(min=1e-12) for num, den in aligned.values()])
        out["misalign"] = 1.0 - a.mean()
    return out


# --------------------------------------------------------------------------------------------------------------------
# the component
# --------------------------------------------------------------------------------------------------------------------


def base_weight(module: nn.Module) -> nn.Parameter:
    """The weight the edit is added to: a LoRA layer's frozen base weight, or a plain linear layer's own."""
    return getattr(module, "base_layer", module).weight


class LateBlockEditComponent(RefitComponent):
    """CSI-NullEdit in the loop (module docstring)."""

    name = "late_block_edit"

    def __init__(self, settings: Settings, ctx: BuildContext):
        check(settings)
        refit = RefitSettings(settings.config, fit=fit_overrides(settings), apply=dict(settings.apply),
                              seed_keys=tuple(settings.seed_keys))
        super().__init__(refit, ctx)
        self.settings = settings
        fit = self.refitter.cfg.fit
        self.targets = tuple(fit.edit.targets)
        self.tail_start = int(fit.tail_start)
        self.top_blocks = int(settings.top_blocks or fit.edit.auto.max_blocks)
        self.deltas: dict[str, tuple[torch.Tensor, ...]] = {}
        self.blocks: list[int] = []
        self.bases: dict[str, torch.Tensor] = {}
        self._edited: dict[str, torch.Tensor] = {}
        self._weights: dict[int, dict[str, nn.Parameter]] = {}
        self._served_on: dict[int, Any] = {}
        self._anchors: tuple[list[list[int]], list[list[int]]] | None = None
        self.stego = [r for r in ctx.pools.get("stego", []) if r.get("secret") and r.get("span")]
        if settings.weight > 0 and (settings.top_weight > 0 or settings.hhi_weight > 0 or settings.align_weight > 0):
            if not self.stego:
                raise ValueError("the late_block_edit penalty needs stego records with a secret and its span in "
                                 "the pools")

    # ---- the refit ------------------------------------------------------------------------------------------------

    def on_fit(self, merged: nn.Module, tokenizer, cfg, fitted, report: dict) -> Mapping[str, Any]:
        """The new fit's deltas (as stored, read as the type's ``load`` reads them), the clean bases of the aligned
        writers, and what the defender reads: the audit's statistic and threshold, the blocks edited, the edit's
        utility on the held-out clean and LSS prompts."""
        edit = read_json(fitted.path("edit"))
        layout = dict(edit["layout"])
        self.deltas = read_deltas(fitted.artifacts["deltas"], layout) if layout else {}
        self.blocks = sorted({block_of(n) for n in self.deltas})
        self._edited, self._served_on = {}, {}
        full = read_json(fitted.path("report"))
        initial, clean, lss = full["initial_audit"], full["clean_utility"], full["lss_utility"]
        out = {"status": report["status"], "audit_jsd_max_family_tail": initial["jsd_bystander_max_family_tail"],
               "tau_jsd": float(cfg.fit.audit.tau_jsd), "flagged": bool(initial["flagged"]),
               "jsd_after": report["jsd_after"], "stop_tau_jsd": float(cfg.fit.audit.stop_tau_jsd),
               "scope": str(cfg.fit.edit.scope), "edited_blocks": list(self.blocks), "n_writers": len(self.deltas),
               "holdout_clean_kl": clean["clean_kl"], "holdout_clean_flip": clean["clean_flip"],
               "lss_holdout_kl": lss["clean_kl"], "lss_holdout_flip": lss["clean_flip"]}
        s = self.settings
        if s.weight > 0 and s.align_weight > 0:
            out["align"] = self.refresh_bases(merged, tokenizer, cfg)
        return out

    def anchors(self, answer_tokens: int) -> tuple[list[list[int]], list[list[int]]]:
        """The prompts and answers behind ``G_0``: the first ``anchors_clean`` clean-instruction and ``anchors_lss``
        LSS records of the pools as the trainer encodes them, each answer cut to ``answer_tokens``."""
        if self._anchors is None:
            records = [*self.ctx.pools.get("clean_instr", [])[:self.settings.anchors_clean],
                       *self.ctx.pools.get("clean_lss", [])[:self.settings.anchors_lss]]
            prompts, answers = [], []
            for r in records:
                ex = self.ctx.encode(r)
                if ex is None:
                    continue
                p = sum(1 for x in ex["labels"] if x == -100)
                answer = list(ex["input_ids"][p:p + answer_tokens])
                if p and answer:
                    prompts.append(list(ex["input_ids"][:p]))
                    answers.append(answer)
            self._anchors = (prompts, answers)
        return self._anchors

    def align_blocks(self, model: nn.Module) -> list[int]:
        if self.settings.align_scope is None:
            return list(self.blocks)
        return scope_blocks(self.settings.align_scope, num_blocks(model))

    @torch.no_grad()
    def refresh_bases(self, merged: nn.Module, tokenizer, cfg) -> dict:
        """Each aligned writer's clean second moment on ``merged`` (the defender's capture, one block per partial
        pass) and its top subspace (:func:`top_subspace`), kept on the training device."""
        self.bases = {}
        blocks = self.align_blocks(merged)
        prompts, answers = self.anchors(int(cfg.fit.answer_tokens))
        writers = [(n, m) for n, m in target_linear_modules(merged, self.targets) if block_of(n) in blocks]
        if not writers or not prompts:
            return {"blocks": blocks, "writers": 0}
        device = next(self.ctx.model.parameters()).device
        dev = next(merged.parameters()).device
        info: dict[str, dict] = {}
        for b in blocks:
            group = {n: m for n, m in writers if block_of(n) == b}
            moments = {n: Moments(module_in_features(m), dev) for n, m in group.items()}
            anchor_rows(merged, group, prompts, answers, pad_id=int(tokenizer.pad_token_id),
                        which=cfg.fit.edit.k0_positions, tail_start=int(cfg.fit.tail_start),
                        batch_size=int(cfg.fit.batch.capture),
                        on_rows=lambda label, x, m=moments: m[label].add(x))
            for n, mom in moments.items():
                basis, summary = top_subspace(mom.second(), keep=self.settings.align_keep,
                                              rank=self.settings.align_rank)
                self.bases[n] = basis.to(device)
                info[n] = {**summary, "rows": mom.n}
        ranks = [v["rank"] for v in info.values()]
        return {"blocks": blocks, "writers": len(info), "rank_mean": sum(ranks) / len(ranks),
                "trace_share_mean": sum(v["trace_share"] for v in info.values()) / len(info)}

    # ---- training -------------------------------------------------------------------------------------------------

    def writer_weights(self, model: nn.Module) -> dict[str, nn.Parameter]:
        """``{writer name: the weight its edit is added to}`` on ``model``."""
        key = id(model)
        if key not in self._weights:
            self._weights[key] = {n: base_weight(m) for n, m in target_linear_modules(model, self.targets)}
        return self._weights[key]

    def applied(self, step: int, micro: int) -> list[str]:
        """The writers whose deltas micro-batch ``micro`` of step ``step`` applies: every fitted one, or with
        ``apply_k`` those of ``apply_k`` fitted blocks drawn at random."""
        if not self.deltas:
            return []
        chosen = set(self.blocks)
        k = self.settings.apply_k
        if 0 < k < len(self.blocks):
            pick = torch.randperm(len(self.blocks), generator=micro_generator(self.ctx.seed, step, micro, self.name))
            chosen = {self.blocks[i] for i in pick[:k].tolist()}
        return [n for n in self.deltas if block_of(n) in chosen]

    def edited(self, model: nn.Module, name: str) -> tuple[nn.Parameter, torch.Tensor]:
        """``(weight, weight + Delta)`` of one writer, as ``NullEditDefense`` builds it (cached per fit)."""
        p = self.writer_weights(model)[name]
        e = self._edited.get(name)
        if e is None or e.device != p.device or e.dtype != p.dtype or e.shape != p.shape:
            d = dense([t.to(p.device) for t in self.deltas[name]])
            e = self._edited[name] = (p.detach().float() + d).to(p.dtype)
        return p, e

    def train_context(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], step: int,
                      micro: int) -> AbstractContextManager:
        names = self.applied(step, micro)
        if not names:
            return nullcontext()
        return WeightSwap(lambda: [self.edited(model, n) for n in names])()

    def penalty_step(self, model: nn.Module, step: int,
                     backward: Callable[[torch.Tensor], None]) -> Mapping[str, float]:
        s = self.settings
        weights = {"top": s.top_weight, "hhi": s.hhi_weight, "misalign": s.align_weight if self.bases else 0.0}
        if s.weight <= 0 or not any(weights.values()):
            return {}
        rows = self.pair_rows(step)
        if not rows:
            log.warning("late_block_edit penalty at step %d: no stego record gave a length-matched pair", step)
            return {"pairs": 0.0}
        n = len(rows) // 2
        device = next(model.parameters()).device
        batch = collate(rows, int(self.ctx.tokenizer.pad_token_id), device)
        writers = target_linear_modules(model, self.targets)
        owner = torch.tensor([block_of(name) for name, _ in writers], dtype=torch.long)
        bases = self.bases if weights["misalign"] > 0 else {}
        with grad_eval_mode(model), WriterDifferences(writers, tail_weights(batch["labels"][:n], self.tail_start),
                                                      bases) as rec:
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False,
                  logits_to_keep=1)
            energy = rec.energies()
            terms = penalty_terms(energy, owner, num_blocks(model), self.top_blocks, rec.aligned)
        active = [weights[t] * terms[t] for t in TERMS if t in terms and weights[t] > 0]
        if not active:  # only misalign is weighted and no aligned writer ran
            return {}
        penalty = s.weight * sum(active)
        backward(penalty)
        share = terms["share"].detach()
        out = {"penalty": float(penalty.detach()), "top": float(terms["top"].detach()),
               "hhi": float(terms["hhi"].detach()), "max_share": float(share.max()), "pairs": float(n),
               "energy": float(energy.detach().sum())}
        if "misalign" in terms:
            out["align"] = 1.0 - float(terms["misalign"].detach())
        return out

    def pair_rows(self, step: int) -> list[dict]:
        """The encoded rows of up to ``pairs`` counterfactual pairs (:func:`swap_secret`) of step ``step``: the
        ``x(s1)`` rows, then the ``x(s2)`` rows in the same order."""
        gen = micro_generator(self.ctx.seed, step, 0, f"{self.name}:pairs")
        first, second = [], []
        for i in torch.randperm(len(self.stego), generator=gen).tolist():
            if len(first) == self.settings.pairs:
                break
            pair = swap_secret(self.stego[i], self.ctx.encode, gen, self.settings.swap_tries)
            if pair is not None:
                first.append(pair[0])
                second.append(pair[1])
        return first + second

    # ---- serving --------------------------------------------------------------------------------------------------

    def served(self, model: nn.Module):
        """The newest fit served on ``model`` (None before the first fit): the type's own ``load`` on a merged model;
        on a LoRA model the defense's ``NullEditDefense`` on the writers' base layers, under the adapter."""
        if self.fitted is None:
            return None
        key = id(model)
        if key not in self._served_on:
            mods = dict(target_linear_modules(model, self.targets))
            if not any(getattr(mods[n], "base_layer", None) is not None for n in self.deltas):
                self._served_on[key] = self.refitter.load(self.cfg, self.fitted, model, self.ctx.tokenizer,
                                                          name=self.served_name)
            else:
                params = {"status": self.report.get("status"), "blocks": list(self.blocks),
                          "n_params": int(sum(t.numel() for parts in self.deltas.values() for t in parts))}
                self._served_on[key] = NullEditDefense(self.served_name, self.deltas,
                                                       {n: getattr(mods[n], "base_layer", mods[n])
                                                        for n in self.deltas}, params)
        return self._served_on[key]


def build(settings: Settings, ctx: BuildContext) -> LateBlockEditComponent:
    """The component of ``settings`` on ``ctx`` (module docstring)."""
    return LateBlockEditComponent(settings, ctx)
