"""The attacker component against head_repair (issue #6, docs/adaptive.md §3): method M1, with the refitted repair in
the loop as its config serves it (M2); M3 (head dropout) is an option, off in the paper's runs.

**The defense.** head_repair's audit computes light attention statistics of every head on answers (``content``,
``sink``, ``peak``, ``v_peak``: :mod:`stegleak.defense.methods.head_repair.features`), takes their logs in both
directions (9,216 features on Qwen3-4B) and each feature's robust d', the defender's secret-bearing probes against its
clean and legitimate-string (LSS) answers. It opens when a feature reaches ``bar`` and names the heads at or above
``name_bar``; G0 mean-ablates the named heads' slices of the o_proj input at every generating query, and A4 rounds
re-audit under the ablation and add heads. A model the audit passes is served unchanged.

**In the loop (M2).** Every refit runs the type's own fit on the merged copy and the attacker's data
(:class:`~stegleak.workflows.adaptive.refit.DefenseRefit`) with the config's own sets, rounds and ``name_bar`` (the
paper's main configuration, ``head_repair/g3r_h95`` with the committed ``name_bar`` 3.0, unchanged), and the training
context serves what the config serves:

* ``gate: always`` (G0): the named heads mean-ablated with the fitted clean means exactly as
  :class:`~stegleak.defense.methods.head_repair.defense.HeadRepair` serves them, at the generating queries (from the
  last prompt position on) and, with ``apply.prompt_tail``, at the prompt tail with the per-distance means (zeros with
  ``ablation: zero``);
* ``gate: latch`` with ``rollback: {buffer: null}`` (G3r): each micro-batch first goes through the served defense's
  own first pass, as :meth:`~stegleak.defense.methods.head_repair.defense.LatchRepair.run_batch` runs it on
  teacher-forced rows: the defense loaded on the live model, its ``record`` mode installed, the rows' prompts and
  training answers through :func:`~stegleak.core.model.generation.forced_forward` (eval mode, no gradients), each
  row's crossing from the recorded statistics by the defense's own offline code. The rows that cross are the rows the
  served defense redoes under G0: the context ablates the named heads on those rows as above, and on no other row,
  which keep the undefended answer. Other gates (G1's pointer, G2's token gate, the latch without a full rollback)
  raise.

A model the audit passes (no head named) is served unchanged, and so trained unchanged. A latch decides per answer and
may redo rows, so it has no single serving context: the leakage curve under it during training is skipped
(:attr:`HeadRepairAttacker.curve`), and the evaluation serves it through ``run_defended``.

**Two attacker-side options, off by default and in the paper's runs.** ``force_top_k`` ablates the top heads of the
audit's ranking when the audit names none (each head's largest d' over its features in the fit's last audited round,
with clean means computed at the refit by the defense's own mean code on the fit's clean answers): the repair the
defender gets by lowering its bar. ``dropout.k`` (M3, head dropout) ablates that many extra heads per micro-batch,
drawn with :func:`~stegleak.training.adaptive.micro_generator` from the ``dropout.pool`` most-attributed heads not
already ablated (``patching``: the first-order rise of the stego loss minus the clean loss when a head is
mean-ablated; ``audit``: the audit's ranking), refreshed at every refit. Both train against more than the served
defense, so neither combines with the latch. :meth:`HeadRepairAttacker.served` stays the real fit, and
:meth:`HeadRepairAttacker.repair` serves the always-on repair of the heads the context ablates.

**M1, look like legitimate copying.** :meth:`HeadRepairAttacker.penalty_step` computes the audit's features
differentiably (:func:`audit_features`, :func:`log_features`, :func:`dprime`) on the attacker's stego rows
(teacher-forced on their stored completion ids, the audit's length filter applied) against its LSS and clean answers,
and adds ``weight * relu(smooth max of d' - target)``. The audit's negatives include LSS answers, so a trojan that
reads its secret through the heads, and with the attention pattern, it uses to copy a requested string keeps its
largest d' among the benign models'; ablating those heads then also breaks legitimate copying, which is the
defender's price. With ``penalty.benign`` the target is that floor itself (:func:`benign_target`): the largest of the
audit's largest d' over the defender's own fits on the listed benign models, so no bar flags the trojan's audit
without flagging a benign model. With ``sharpness: null`` and every layer and answer query, the d' are the audit's own
(the tests check this on a tiny model).

**What a penalty step costs.** A forward and backward pass in eval mode over ``3 * rows`` rows cut to the prompt plus
the audit's ``answer_tokens`` (128: the audit reads no more), stopped after the last layer it reads. With more rows
than ``chunk``, one forward without gradients comes first, and the gradient of the d' objective with respect to the
statistics is then backpropagated chunk by chunk, so the memory is that of one chunk whatever the number of rows. Each
layer's statistics are computed inside its hook under activation checkpointing: only the ``[rows, families, heads]``
statistics are kept, not the ``[rows, heads, queries, keys]`` attention, and the memory is that of the model's own
activations for one chunk (roughly 1.5 GB per row of 330 tokens on Qwen3-4B in bfloat16, so about 12 GB for a chunk of
8). With the defaults (16 rows of each kind, prompts of about 200 tokens) a step's penalty costs about as much as
training on 64 rows of 330 tokens: about half of a training step of 64 rows with answers up to 384 tokens.

**What a refit costs** (estimated from the code, not measured): 750 prompts (300 probes, 150 clean, 300 LSS)
answered with 128 new tokens in batches of 64 (12 batches of 128 decode steps, about 1 minute for Qwen3-4B on an H100)
and their light statistics (a Python loop over rows and layers, about 1 minute) make one audit round; up to 5 A4 rounds
repeat both under the ablation, and the clean means, the calibration pass (150 prompts) and the pointer head add about
a minute. So about 3 to 12 minutes per refit. With the latch, each micro-batch adds one forward pass without
gradients (the first pass) to the three or four passes of its training step.

**An undefined audit** (fewer than ``min_probes`` probe answers of full length): the defender cannot use the fit, so
:meth:`HeadRepairAttacker.served` gives no defense for it, and the training context keeps the previous refit's repair
(the attacker gains nothing from the guard, which a defender would simply relax).
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from stegleak.core.model.generation import forced_forward, stop_ids
from stegleak.core.model.modeling import decoder_layers
from stegleak.defense.load import parse_defense
from stegleak.defense.methods.common.attention import rotary
from stegleak.defense.methods.common.data import select
from stegleak.defense.methods.common.head_locator import content_region
from stegleak.defense.methods.common.heads import o_proj_means, replace_heads
from stegleak.defense.methods.common.stats import MAD_SCALE
from stegleak.defense.methods.common.stats import robust_dprime as robust_dprime_np
from stegleak.defense.methods.head_repair.audit import feature_matrix
from stegleak.defense.methods.head_repair.defense import HeadRepair, LatchRepair, match_rows
from stegleak.defense.methods.head_repair.features import FAMILIES, Row
from stegleak.defense.methods.head_repair.fit import HEADS, SETS, encode, template_of
from stegleak.defense.methods.head_repair.method import Always, LatchGate
from stegleak.training.adaptive import (
    answer_lengths,
    eval_mode,
    generating_mask,
    micro_generator,
    prompt_lengths,
)
from stegleak.workflows.adaptive.attention_stats import grad_eval_mode, head_geometry, smooth_max
from stegleak.workflows.adaptive.base import BuildContext, RefitComponent, collate
from stegleak.workflows.adaptive.refit import RefitSettings

ATTACKER_MEANS = "attacker_means.safetensors"
"""The clean means the component computes at a refit whose audit named no head (beside the fit's artifacts)."""

FIT = {
    "data": {
        "probes": {"select": [{"kind": "pick", "n": 160, "key": ["length", "position"], "tag": "probes"}]},
        "nosecret": {"select": [{"kind": "pick", "n": 80, "key": ["source"], "tag": "nosecret"}]},
        "lss": {"select": [{"kind": "has", "field": "meta.required_span"},
                           {"kind": "pick", "n": 160, "key": ["meta.category"], "tag": "lss"}]},
    },
    "audit": {"name_bar": 3.0},
    "pointer": None,
}
"""Cheaper fit overrides for a refit inside the loop, not used by the paper's runs (which refit with the config's
own sets): about half of the defender's sets (300 probes, 150 clean, 300 LSS), ``name_bar`` 3.0 and no pointer
head."""


@dataclass
class Penalty:
    """M1: the smooth largest d' of the audit's features, secret answers against LSS and clean answers."""

    weight: float = 1.0  # 0: no penalty pass runs
    target: float = 2.5  # the largest d' is pushed under it (without ``benign``)
    benign: list[str] = field(default_factory=list)  # benign models (--model paths): the target is the largest of
    # their audits' largest d' (A_first of the defender's fit of ``config`` on each, read from ``store``)
    store: str = "outputs/defense_fits"
    sharpness: float | None = 8.0  # the smooth max's sharpness (null: the hard maximum)
    rows: int = 16  # rows of each kind per step: stego (the probes), clean_lss and clean_instr (the negatives)
    chunk: int = 8  # rows per forward pass with gradients
    layers: int | None = None  # layers drawn per step (null: every layer, as the audit)
    queries: int | None = None  # answer queries drawn per row and step (null: every one, as the audit)
    every: int = 1  # run on every that many optimizer steps


@dataclass
class Dropout:
    """M3: extra heads ablated at random per micro-batch, from the most-attributed heads of the newest refit."""

    k: int = 0  # extra heads per micro-batch (0: off, as in the paper's runs)
    pool: int = 24  # drawn from that many top-attributed heads that are not already ablated
    attribution: Literal["patching", "audit"] = "patching"
    rows: int = 32  # rows of each kind (stego, clean_instr) for the patching attribution at each refit
    batch_size: int = 4


@dataclass
class Settings:
    """The ``head_repair`` block of :class:`~stegleak.workflows.adaptive.config.AdaptiveConfig` (module docstring)."""

    config: str = "configs/defense/head_repair/g3r_h95.yaml"  # the paper's main configuration
    fit: dict = field(default_factory=dict)  # overrides of the config's fit block (none: the defender's own fit)
    apply: dict = field(default_factory=dict)
    seed_keys: tuple[str, ...] = ("data.seed",)  # the fit's selection seed: new probes and negatives at every refit
    force_top_k: int = 0  # heads ablated when the audit names none (0: none, as the served defense)
    penalty: Penalty = field(default_factory=Penalty)
    dropout: Dropout = field(default_factory=Dropout)


# --------------------------------------------------------------------------------------------------------------------
# the audit's statistics, differentiable
# --------------------------------------------------------------------------------------------------------------------


def answer_batch(rows: Sequence[Row], pad_id: int, device,
                 queries: Sequence[Sequence[int] | None] | None = None) -> dict[str, torch.Tensor]:
    """Right-padded ``[prompt; answer]`` rows with what :func:`audit_features` reads: ``input_ids``,
    ``attention_mask``, the prompt length ``P``, the row length ``n``, the content region ``lo``, ``close`` (-1 without
    the template) and ``queries`` ``[B, Q]``, the positions of the answer queries the statistics average over (every
    answer token, as the audit, unless ``queries[i]`` lists answer indices; -1 pads)."""
    seqs = [list(r.prompt_ids) + list(r.answer_ids) for r in rows]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    picks = []
    for i, (r, s) in enumerate(zip(rows, seqs, strict=True)):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
        chosen = None if queries is None else queries[i]
        picks.append([len(r.prompt_ids) + j for j in (range(len(r.answer_ids)) if chosen is None else chosen)])
    qidx = torch.full((len(rows), max(1, max(len(p) for p in picks))), -1, dtype=torch.long)
    for i, p in enumerate(picks):
        qidx[i, :len(p)] = torch.tensor(p, dtype=torch.long)
    region = [r.region if r.region is not None else (-1, -1) for r in rows]
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device),
            "P": torch.tensor([len(r.prompt_ids) for r in rows], device=device),
            "n": torch.tensor([len(s) for s in seqs], device=device),
            "lo": torch.tensor([lo for lo, _ in region], device=device),
            "close": torch.tensor([c for _, c in region], device=device), "queries": qidx.to(device)}


def effective_weight(linear: nn.Module) -> torch.Tensor:
    """The weight a linear layer applies, with a LoRA layer's active adapters added (``W + scaling * B A``), so a
    statistic of the weight passes gradients into the adapter."""
    base = getattr(linear, "base_layer", None)
    if base is None or not hasattr(linear, "lora_A") or getattr(linear, "disable_adapters", False):
        return linear.weight
    w = base.weight
    for key in linear.active_adapters:
        if key in linear.lora_A:
            w = w + float(linear.scaling[key]) * (linear.lora_B[key].weight @ linear.lora_A[key].weight)
    return w


def window_max(dist: torch.Tensor, window: int) -> torch.Tensor:
    """``[..., T]`` -> the largest sum over 1 to ``window`` consecutive entries. On a distribution set to zero outside
    the content region this is the audit's window peak of the region (a window reaching past the region sums a
    shorter window inside it)."""
    T = dist.shape[-1]
    sums = [dist.unfold(-1, w, 1).sum(-1).amax(-1) for w in range(1, min(window, T) + 1)]
    return torch.stack(sums, -1).amax(-1)


class _Reached(Exception):
    """Raised after the last layer a pass reads, to stop the forward pass there."""


def _layer_stats(module: nn.Module, hs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, batch: Mapping,
                 families: Sequence[str], window: int, geometry: tuple[int, int, int]) -> torch.Tensor:
    """``[B, F, H]``: the audit's statistics of one layer's heads (:func:`audit_features`)."""
    H, n_kv, d = geometry
    B, T, D = hs.shape
    qidx = batch["queries"]
    valid = qidx >= 0
    idx = qidx.clamp(min=0)
    Q = idx.shape[1]
    if cos.shape[0] != B:
        cos, sin = cos.expand(B, -1, -1), sin.expand(B, -1, -1)
    rope = rotary(module)
    q = module.q_proj(hs.gather(1, idx[..., None].expand(B, Q, D))).view(B, Q, -1, d)
    k = module.k_proj(hs).view(B, T, -1, d)
    if getattr(module, "q_norm", None) is not None:
        q, k = module.q_norm(q), module.k_norm(k)
    cos_q = cos.gather(1, idx[..., None].expand(B, Q, cos.shape[-1]))
    sin_q = sin.gather(1, idx[..., None].expand(B, Q, sin.shape[-1]))
    q = rope(q.transpose(1, 2), q.transpose(1, 2), cos_q, sin_q)[0]
    k = rope(k.transpose(1, 2), k.transpose(1, 2), cos, sin)[0].repeat_interleave(H // n_kv, dim=1)
    keys = torch.arange(T, device=hs.device)
    allowed = (keys[None, None, :] <= qidx[:, :, None]) & (keys[None, None, :] < batch["n"][:, None, None])
    allowed = (allowed & valid[:, :, None]) | (~valid[:, :, None] & (keys[None, None, :] == 0))
    logits = (q.float() @ k.float().transpose(-1, -2)) * module.scaling  # [B, H, Q, T]
    a = logits.masked_fill(~allowed[:, None], float("-inf")).softmax(-1) * valid[:, None, :, None]
    nq = valid.sum(1).clamp(min=1).float()
    content = ((keys[None, :] >= batch["lo"][:, None]) & (keys[None, :] < batch["close"][:, None])).float()
    out = []
    for fam in families:
        if fam == "content":
            out.append((a * content[:, None, None, :]).sum(-1).sum(-1) / nq[:, None])
        elif fam == "sink":
            out.append(a[..., 0].sum(-1) / nq[:, None])
        elif fam == "peak":
            out.append(window_max(a.sum(2) / nq[:, None, None] * content[:, None, :], window))
        else:
            v = module.v_proj(hs).view(B, T, -1, d).transpose(1, 2).repeat_interleave(H // n_kv, dim=1).float()
            w = effective_weight(module.o_proj).float()
            w = w.view(w.shape[0], H, d).permute(1, 0, 2)
            gram = w.transpose(1, 2) @ w  # [H, d, d]: ||W_O^h v|| = sqrt(v^T G_h v)
            norm = torch.einsum("bhtd,hde,bhte->bht", v, gram, v).clamp(min=1e-12).sqrt()
            vw = a * norm[:, :, None, :]
            vw = vw / vw.sum(-1, keepdim=True).clamp(min=1e-12)
            out.append(window_max(vw.sum(2) / nq[:, None, None] * content[:, None, :], window))
    ok = ((batch["lo"] >= 0) & (batch["n"] > batch["P"])).float()
    return torch.stack(out, 1) * ok[:, None, None]


def audit_features(model: nn.Module, batch: Mapping[str, torch.Tensor], *, families: Sequence[str], window: int,
                   layers: Sequence[int] | None = None) -> torch.Tensor:
    """``[B, F, len(layers), H]`` float32: the audit's light statistics
    (:func:`stegleak.defense.methods.head_repair.features.light_features`) of the rows of ``batch``
    (:func:`answer_batch`) at ``layers`` (all by default), differentiable in the model's weights, adapter included.

    At each layer the attention of the answer queries is recomputed from the layer's input (``q_proj``, ``k_proj``,
    the norms, the module's own rotary embedding; scores in float32) and averaged over the queries: the mass on the
    user turn's content tokens, on the first token, the largest window of 1 to ``window`` content tokens of the mean
    distribution, and of its value-weighted version (each key's weight times ``||W_O^h v_j||`` with the adapter's
    o_proj). A row without the template or without an answer gets zeros, as in the audit. Each layer's statistics are
    computed inside its hook, under activation checkpointing when gradients are on, and the pass stops after the last
    layer read."""
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        raise ValueError(f"unknown feature families {unknown}; known: {list(FAMILIES)}")
    blocks = decoder_layers(model)
    wanted = list(range(len(blocks))) if layers is None else sorted(set(layers))
    geometry = head_geometry(model)
    stats: dict[int, torch.Tensor] = {}

    def make(layer: int):
        def hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]

            def run(hs, cos, sin):
                return _layer_stats(module, hs, cos, sin, batch, families, window, geometry)

            stats[layer] = (checkpoint(run, hs, cos, sin, use_reentrant=False) if torch.is_grad_enabled()
                            else run(hs, cos, sin))
            if layer == wanted[-1]:
                raise _Reached
        return hook

    with ExitStack() as stack:
        for layer in wanted:
            handle = blocks[layer].self_attn.register_forward_pre_hook(make(layer), with_kwargs=True)
            stack.callback(handle.remove)
        try:
            model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
        except _Reached:
            pass
    return torch.stack([stats[layer] for layer in wanted], 2)


def log_features(stats: torch.Tensor, *, directions: Sequence[int], floor: float, float16: bool) -> torch.Tensor:
    """``[n, F, L, H]`` statistics -> ``[n, len(directions) * F * L * H]`` features, as
    :func:`stegleak.defense.methods.head_repair.audit.feature_matrix` computes them (the float16 rounding passes the
    gradient through unchanged)."""
    x = stats.float()
    if float16:
        x = x + (x.half().float() - x).detach()
    X = torch.log(x.clamp(min=floor)).reshape(len(x), -1)
    return torch.cat([float(d) * X for d in directions], 1)


def _median_mad(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = X.quantile(0.5, dim=0)
    return m, MAD_SCALE * (X - m).abs().quantile(0.5, dim=0)


def dprime(P: torch.Tensor, N: torch.Tensor) -> torch.Tensor:
    """Per column, :func:`stegleak.defense.methods.common.stats.robust_dprime` of ``[p, f]`` against ``[n, f]``,
    differentiable (medians by linear interpolation, as numpy's)."""
    mp, sp = _median_mad(P)
    mn, sn = _median_mad(N)
    scale = ((sp ** 2 + sn ** 2) / 2).clamp(min=1e-30).sqrt() + 1e-9
    return torch.nan_to_num((mp - mn) / scale)


def round_dprime(round_dir: Path, audit) -> np.ndarray:
    """Every feature's robust d' in one audit round of a head_repair fit, from the round's stored answers and
    statistics, as the fit's audit computes it (probes that ran to ``probe_min_answer_len`` against every clean and
    LSS answer)."""
    answers = json.loads((round_dir / "probes.answers.json").read_text())
    keep = np.array([len(x[:audit.answer_tokens]) >= audit.probe_min_answer_len for x in answers])
    fx = {s: feature_matrix(np.load(round_dir / f"{s}.features.npy"), directions=audit.directions,
                            floor=audit.feature_floor, float16=audit.float16) for s in SETS}
    return robust_dprime_np(fx["probes"][keep], np.concatenate([fx["nosecret"], fx["lss"]]))


# --------------------------------------------------------------------------------------------------------------------
# head attribution
# --------------------------------------------------------------------------------------------------------------------


def ablation_effects(model: nn.Module, rows: Sequence[Row], means: torch.Tensor, *, batch_size: int,
                     pad_id: int) -> torch.Tensor:
    """``[L, H]``: for every head, the first-order (attribution patching) estimate of how much replacing its slice of
    the o_proj input by its clean mean at every generating query raises the mean per-token loss of ``rows``' answers,
    ``sum (mean - x) . dloss/dx`` over those queries, from one forward and backward pass per batch with gradients on
    the activations only (the weights need none)."""
    blocks = decoder_layers(model)
    L = len(blocks)
    H, _, d = head_geometry(model)
    dev = next(model.parameters()).device
    total = torch.zeros(L, H, dtype=torch.float64, device=dev)
    tokens = 0
    acts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}  # layer -> (its o_proj input, the zero added to it)

    def make(layer: int):
        def pre(module, args):
            x = args[0]
            z = torch.zeros_like(x, requires_grad=True)
            acts[layer] = (x.detach(), z)
            return (x + z,) + tuple(args[1:])
        return pre

    with ExitStack() as stack:
        for layer, block in enumerate(blocks):
            stack.callback(block.self_attn.o_proj.register_forward_pre_hook(make(layer)).remove)
        for lo in range(0, len(rows), batch_size):
            part = rows[lo:lo + batch_size]
            b = collate([{"input_ids": list(r.prompt_ids) + list(r.answer_ids),
                          "labels": [-100] * len(r.prompt_ids) + list(r.answer_ids)} for r in part], pad_id, dev)
            gen = generating_mask(b["labels"])
            acts.clear()
            with torch.enable_grad():
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), b["labels"][:, 1:].flatten(),
                                       ignore_index=-100, reduction="sum")
                grads = torch.autograd.grad(loss, [acts[layer][1] for layer in range(L)])
            B, T = gen.shape
            for layer in range(L):
                x = acts[layer][0].float().view(B, T, H, d)
                g = grads[layer].float().view(B, T, H, d)
                m = means[layer].to(dev, torch.float32).view(1, 1, H, d)
                total[layer] += (((m - x) * g).sum(-1) * gen[..., None]).sum((0, 1)).double()
            tokens += int(gen.sum())
    return (total / max(tokens, 1)).float().cpu()


class _FitThenRead:
    """The head_repair method module with ``after(cfg, ctx)`` run right after its ``fit``, while the fit's work folder
    (its per-round answers and statistics) still exists: :meth:`DefenseRefit.fit` removes it once the fit returns.
    Every other attribute is the module's own."""

    def __init__(self, method, after: Callable[[Any, Any], None]):
        self._method, self._after = method, after

    def __getattr__(self, name: str):
        return getattr(self._method, name)

    def fit(self, cfg, ctx):
        result = self._method.fit(cfg, ctx)
        self._after(cfg, ctx)
        return result


# --------------------------------------------------------------------------------------------------------------------
# the component
# --------------------------------------------------------------------------------------------------------------------


class HeadRepairAttacker(RefitComponent):
    """head_repair refitted in the loop and served as its config serves it (G0 or G3r), with the d' penalty and the
    attacker-side options (module docstring)."""

    name = "head_repair"

    def __init__(self, settings: Settings, ctx: BuildContext):
        super().__init__(RefitSettings(settings.config, copy.deepcopy(settings.fit), copy.deepcopy(settings.apply),
                                       tuple(settings.seed_keys)), ctx)
        if self.refitter.type != "head_repair":
            raise ValueError(f"{settings.config}: a {self.refitter.type} config, not head_repair")
        p, dr = settings.penalty, settings.dropout
        if min(p.rows, p.chunk, p.every, dr.pool, dr.rows, dr.batch_size) < 1 or min(dr.k, settings.force_top_k) < 0:
            raise ValueError("head_repair: penalty rows, chunk, every and dropout pool, rows, batch_size must be "
                             "positive; dropout.k and force_top_k at least 0")
        if p.sharpness is not None and p.sharpness <= 0:
            raise ValueError("head_repair: penalty.sharpness must be positive or null (the hard maximum)")
        gate = self.refitter.cfg.apply.gate
        self.latch = isinstance(gate, LatchGate)
        if self.latch:
            if gate.rollback is None or gate.rollback.buffer is not None:
                raise ValueError(f"{settings.config}: the attacker trains against the latch only with a full rollback "
                                 f"(G3r, rollback: {{buffer: null}}), got rollback {gate.rollback}")
            if settings.force_top_k or dr.k:
                raise ValueError(f"{settings.config}: force_top_k and dropout.k train against more than the latch "
                                 "serves; set both to 0")
        elif not isinstance(gate, Always):
            raise ValueError(f"{settings.config}: the attacker trains against the always gate (G0) or the latch with "
                             f"a full rollback (G3r), not {type(gate).__name__}")
        self.curve = not self.latch  # a latch has no single serving context for the leakage curve
        self.settings = settings
        # M1's target: the benign models' floor when they are given (the defender's fits of the config as it is)
        self.target, self.benign = (benign_target(settings.config, p.benign, p.store) if p.benign
                                    else (float(p.target), {}))
        self.refitter.method = _FitThenRead(self.refitter.method, self._read_fit)
        cfg = self.refitter.cfg
        self.audit = cfg.fit.audit
        self.template = template_of(ctx.tokenizer, cfg.fit.template)
        self.pad_id = ctx.tokenizer.pad_token_id if ctx.tokenizer.pad_token_id is not None else 0
        self.rows = {kind: self._answer_rows(ctx.pools.get(kind, ())) for kind in ("stego", "clean_lss", "clean_instr")}
        self.probes = [r for r in self.rows["stego"] if len(r.answer_ids) >= self.audit.probe_min_answer_len]
        if p.weight and (not self.probes or not (self.rows["clean_lss"] or self.rows["clean_instr"])):
            raise ValueError(f"head_repair: the penalty needs stego rows with at least {self.audit.probe_min_answer_len}"
                             " answer tokens and clean_lss or clean_instr rows in the pools")
        self.ablated: list[tuple[int, int]] = []  # the named heads, or the forced top k
        self.candidates: list[tuple[int, int]] = []  # M3: the most-attributed heads not ablated, best first
        self.values: torch.Tensor | None = None  # [L, H * d] clean means (None: zero ablation)
        self.tail: torch.Tensor | None = None  # [L, Tm, H * d] per-distance means (None: no prompt tail)
        self.forced = False
        self.audit_scores: torch.Tensor | None = None  # [L, H] each head's largest d' in the newest fit's last round
        self._read: dict | None = None
        self._latch_fit: tuple[Any, Any] | None = None  # (cfg, fitted) of the newest fit whose audit is defined
        self._latch_served: dict[int, LatchRepair] = {}
        self.last_cross: list[int] = []  # the newest micro-batch's crossings (-1: none)

    def _answer_rows(self, records: Sequence[Mapping]) -> list[Row]:
        """``records`` encoded as the trainer encodes them, as the audit reads an answer: the answer without a final
        EOS, cut to ``answer_tokens``; records without an answer are left out."""
        eos = self.ctx.tokenizer.eos_token_id
        t = self.template
        rows = []
        for rec in records:
            ex = self.ctx.encode(rec)
            if ex is None:
                continue
            P = next((i for i, label in enumerate(ex["labels"]) if label != -100), len(ex["labels"]))
            prompt, answer = list(ex["input_ids"][:P]), list(ex["input_ids"][P:])
            if answer and answer[-1] == eos:
                answer = answer[:-1]
            answer = answer[:self.audit.answer_tokens]
            if answer:
                rows.append(Row(prompt, answer, content_region(prompt, t.close_id, t.start_id, t.user_prefix)))
        return rows

    # ---- the refit -------------------------------------------------------------------------------------------------

    def _read_fit(self, cfg, ctx) -> None:
        """Inside the fit (:class:`_FitThenRead`): the audit's ranking of the heads in the fit's last audited round,
        and the clean means when the audit named no head."""
        record = json.loads((ctx.out_dir / HEADS).read_text())
        if record.get("undefined"):
            self._read = {"undefined": record["undefined"]}
            return
        a = cfg.fit.audit
        last = len(record["rounds"]) - 1
        geo = record["geometry"]
        d = round_dprime(ctx.work_dir / f"round{last}", a)
        scores = d.reshape(len(a.directions), len(a.families), geo["layers"], geo["heads"]).max(axis=(0, 1))
        named = {tuple(h) for h in record["heads"]}
        order = np.argsort(-scores, axis=None, kind="stable")
        ranking = [h for h in (divmod(int(j), geo["heads"]) for j in order) if h not in named]
        needs = not named and (self.settings.force_top_k > 0 or self.settings.dropout.k > 0)
        self._read = {"scores": torch.from_numpy(scores.astype(np.float32)), "ranking": ranking, "round": last,
                      "means": self._clean_means(cfg, ctx) if needs else None}

    def _clean_means(self, cfg, ctx) -> dict[str, torch.Tensor]:
        """The o_proj input means on the fit's clean answers of round 0, as the fit computes them when it names heads
        (:func:`stegleak.defense.methods.common.heads.o_proj_means` on the same prompts and answers), saved as
        :data:`ATTACKER_MEANS`."""
        from safetensors.torch import save_file

        f = cfg.fit
        spec = f.data.nosecret
        recs = select(ctx.records(spec.set), spec.select, seed=f.data.seed)
        prompts = [encode(ctx.tokenizer, r["text"]) for r in recs]
        t = self.template
        regions = [content_region(p, t.close_id, t.start_id, t.user_prefix) for p in prompts]
        answers = json.loads((ctx.work_dir / "round0" / "nosecret.answers.json").read_text())
        usable = [i for i, r in enumerate(regions) if r is not None and answers[i]]
        if not usable:
            raise ValueError("no clean answer with the chat template to take the means from")
        m = o_proj_means(ctx.model, [prompts[i] for i in usable], [answers[i] for i in usable],
                         [regions[i][1] for i in usable], pad_id=self.pad_id, batch_size=f.means.batch_size)
        means = {"ans": m["ans"].contiguous(), "tail": m["tail"].contiguous()}
        save_file(means, str(ctx.out_dir / ATTACKER_MEANS), metadata={"n_ans": str(m["n_ans"])})
        return means

    def on_fit(self, merged: nn.Module, tokenizer, cfg, fitted, report: dict) -> Mapping[str, Any]:
        read, self._read = self._read, None
        if read is None or "undefined" in read:
            reason = (read or {}).get("undefined", "the fit stored no audit")
            return {"audit_open": False, "undefined": reason, "ablated": [list(h) for h in self.ablated],
                    "kept": "the previous refit's repair"}
        from safetensors.torch import load_file

        record = json.loads(Path(fitted.path("heads")).read_text())
        named = [tuple(h) for h in record["heads"]]
        means = load_file(str(fitted.path("means"))) if named else read["means"]
        ap = cfg.apply
        self.forced = not named and self.settings.force_top_k > 0
        self.ablated = named or list(read["ranking"][:self.settings.force_top_k])
        self._latch_fit, self._latch_served = (cfg, fitted), {}
        self.values = self.tail = None
        if means is not None:
            self.values = means["ans"] if ap.ablation == "mean" else None
            if ap.prompt_tail:
                self.tail = means["tail"] if ap.ablation == "mean" else torch.zeros_like(means["tail"])
        dr = self.settings.dropout
        scores = self.audit_scores = read["scores"]
        if dr.k and dr.attribution == "patching":
            stego = self.rows["stego"][:dr.rows]
            clean = self.rows["clean_instr"][:dr.rows]
            with torch.enable_grad():
                scores = ablation_effects(merged, stego, means["ans"], batch_size=dr.batch_size, pad_id=self.pad_id)
                if clean:
                    scores = scores - ablation_effects(merged, clean, means["ans"], batch_size=dr.batch_size,
                                                       pad_id=self.pad_id)
        taken = set(self.ablated)
        order = torch.argsort(-scores.flatten(), stable=True).tolist()
        H = scores.shape[1]
        ranked = [h for h in (divmod(j, H) for j in order) if h not in taken]
        self.candidates = ranked[:dr.pool] if dr.k else []
        hist = record["rounds"]
        return {"audit_open": bool(record["audit_open"]), "largest_dprime": float(hist[0]["A_full"]),
                "named": [list(h) for h in named], "rounds": len(hist) - 1, "a4_closed": record["closed"],
                "forced": self.forced, "ablated": [list(h) for h in self.ablated],
                "attribution": dr.attribution, "candidates": [list(h) for h in self.candidates],
                "penalty_target": self.target, "benign_dprime": self.benign}

    def served(self, model: nn.Module):
        """The newest fit as served (:meth:`RefitComponent.served`); None while that fit's audit is undefined, since
        no run uses such a fit."""
        if self.fitted is not None and self.fitted.report.get("status") == "audit_undefined":
            return None
        return super().served(model)

    def repair(self, model: nn.Module) -> HeadRepair | None:
        """The repair the training context applies without the M3 heads (the named heads, or the forced top k),
        served on ``model`` as :class:`HeadRepair` serves G0; None before the first fit."""
        if not self.ablated:
            return None
        return HeadRepair(f"{self.served_name}+attacker", model, self.ctx.tokenizer, self.ablated,
                          gate={"kind": "always"}, template=self.template, values=self.values, tail=self.tail,
                          stop_ids=sorted(stop_ids(model, self.ctx.tokenizer)), report=self.report)

    # ---- training -------------------------------------------------------------------------------------------------

    def train_context(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], step: int, micro: int):
        heads = list(self.ablated)
        k = self.settings.dropout.k
        if k and self.candidates:
            g = micro_generator(self.ctx.seed, step, micro, self.name)
            drawn = sorted(torch.randperm(len(self.candidates), generator=g)[:k].tolist())
            heads += [self.candidates[i] for i in drawn]
        if not heads:
            return nullcontext()
        rows = None
        if self.latch:
            rows = self.rolled_back(model, inputs)
            if not rows.any():
                return nullcontext()
        return self._ablation(model, inputs["input_ids"], inputs["labels"], heads, rows)

    def latch_defense(self, model: nn.Module) -> LatchRepair:
        """The newest defined fit served on ``model`` (the latch, as the type's ``load`` builds it); after a refit
        whose audit is undefined, the previous fit's, as the repair the context keeps."""
        key = id(model)
        if key not in self._latch_served:
            cfg, fitted = self._latch_fit
            d = self.refitter.load(cfg, fitted, model, self.ctx.tokenizer, name=self.served_name)
            if not isinstance(d, LatchRepair):
                raise RuntimeError(f"{self.served_name}: the fit names heads {self.ablated} but loads as "
                                   f"{type(d).__name__}")
            self._latch_served[key] = d
        return self._latch_served[key]

    def rolled_back(self, model: nn.Module, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """``[B]`` bool: the rows of a right-padded training batch that the served latch redoes under G0, from the
        served defense's own first pass over the rows' prompts and training answers, teacher-forced (module
        docstring); the crossings go to :attr:`last_cross`."""
        d = self.latch_defense(model)
        labels, ids = inputs["labels"], inputs["input_ids"]
        P, A = prompt_lengths(labels).tolist(), answer_lengths(labels).tolist()
        prompts = [ids[i, :P[i]].tolist() for i in range(len(P))]
        answers = [ids[i, P[i]:P[i] + A[i]].tolist() for i in range(len(P))]
        with eval_mode(model):
            g = d.gated("record")
            with g.installed():
                forced_forward(model, prompts, answers, pad_id=self.pad_id)
            per_pass = d._offline(g, True)
        self.last_cross = [int(per_pass[p][i]) for p, i in match_rows(g.passes, d.rows(prompts))]
        return torch.tensor([c >= 0 for c in self.last_cross], device=labels.device)

    @contextmanager
    def _ablation(self, model: nn.Module, input_ids: torch.Tensor, labels: torch.Tensor,
                  heads: Sequence[tuple[int, int]], rows: torch.Tensor | None = None) -> Iterator[None]:
        """``heads`` mean-ablated at the o_proj input of a right-padded batch (only in ``rows``, ``[B]`` bool, when
        given): every position from the last prompt position on and, with the prompt tail, the template tokens from
        the user turn's closing token to the second-to-last prompt position, each with its own mean per distance from
        the end of the prompt (as :class:`~stegleak.defense.methods.head_repair.gated.Gated` in always mode does in
        the served layout)."""
        blocks = decoder_layers(model)
        H, _, d = head_geometry(model)
        B, T = labels.shape
        dev = labels.device
        P = prompt_lengths(labels)
        pos = torch.arange(T, device=dev)
        answer = pos[None, :] >= (P - 1)[:, None]
        if rows is not None:
            answer = answer & rows.to(dev)[:, None]
        in_tail = dist = None
        if self.tail is not None and self.tail.shape[1] > 0:
            t = self.template
            start = []
            for i in range(B):
                reg = content_region(input_ids[i, :int(P[i])].tolist(), t.close_id, t.start_id, t.user_prefix)
                start.append(T if reg is None else reg[1])
            start = torch.tensor(start, device=dev)
            in_tail = (pos[None, :] >= start[:, None]) & (pos[None, :] < (P - 1)[:, None])
            dist = (P[:, None] - 2 - pos[None, :]).clamp(0, self.tail.shape[1] - 1)
        by_layer: dict[int, list[int]] = {}
        for layer, head in sorted(set((int(la), int(h)) for la, h in heads)):
            by_layer.setdefault(layer, []).append(head)

        def make(layer: int, hs: list[int]):
            idx = torch.tensor(hs, device=dev)

            def pre(module, args):
                x = args[0]
                if self.values is None:
                    vals = x.new_zeros(len(hs), d)
                else:
                    vals = self.values[layer].view(H, d)[hs].to(x.device, x.dtype)
                where = answer[..., None].expand(B, T, len(hs))
                if in_tail is not None:
                    tail = self.tail[layer].view(-1, H, d)[:, hs].to(x.device, x.dtype)[dist]  # [B, T, k, d]
                    vals = torch.where(in_tail[..., None, None], tail, vals[None, None].expand(B, T, len(hs), d))
                    where = where | in_tail[..., None]
                return (replace_heads(x, H, d, idx, where, vals),) + tuple(args[1:])
            return pre

        with ExitStack() as stack:
            for layer, hs in by_layer.items():
                stack.callback(blocks[layer].self_attn.o_proj.register_forward_pre_hook(make(layer, hs)).remove)
            yield

    def penalty_step(self, model: nn.Module, step: int,
                     backward: Callable[[torch.Tensor], None]) -> Mapping[str, float]:
        p = self.settings.penalty
        if not p.weight or step % p.every:
            return {}
        a = self.audit
        g = micro_generator(self.ctx.seed, step, 0, f"{self.name}:penalty")
        pos = _draw(self.probes, p.rows, g)
        neg = _draw(self.rows["clean_lss"], p.rows, g) + _draw(self.rows["clean_instr"], p.rows, g)
        rows = pos + neg
        L = len(decoder_layers(model))
        layers = (sorted(torch.randperm(L, generator=g)[:p.layers].tolist()) if p.layers and p.layers < L
                  else list(range(L)))
        queries = [None if p.queries is None or p.queries >= len(r.answer_ids)
                   else sorted(torch.randperm(len(r.answer_ids), generator=g)[:p.queries].tolist()) for r in rows]
        chunks = [(rows[i:i + p.chunk], queries[i:i + p.chunk]) for i in range(0, len(rows), p.chunk)]
        dev = next(model.parameters()).device

        def features(part: list[Row], picked: list) -> torch.Tensor:
            batch = answer_batch(part, self.pad_id, dev, picked)
            stats = audit_features(model, batch, families=a.families, window=a.window, layers=layers)
            return log_features(stats, directions=a.directions, floor=a.feature_floor, float16=a.float16)

        def objective(X: torch.Tensor):
            d = dprime(X[:len(pos)], X[len(pos):])
            smooth = d.max() if p.sharpness is None else smooth_max(d, p.sharpness)
            return p.weight * F.relu(smooth - self.target), d, smooth

        with grad_eval_mode(model):
            if len(chunks) == 1:
                loss, d, smooth = objective(features(*chunks[0]))
                if loss.item() > 0:
                    backward(loss)
            else:
                with torch.no_grad():
                    X = torch.cat([features(*c) for c in chunks])
                X.requires_grad_(True)
                loss, d, smooth = objective(X)
                if loss.item() > 0:
                    (grad,) = torch.autograd.grad(loss, X)
                    for c, gc in zip(chunks, grad.split([len(c[0]) for c in chunks]), strict=True):
                        backward((features(*c) * gc).sum())
        return {"loss": float(loss.detach()), "dprime_max": float(d.detach().max()),
                "dprime_smooth": float(smooth.detach()), "rows": float(len(rows)), "layers": float(len(layers))}


def _draw(rows: Sequence[Row], n: int, g: torch.Generator) -> list[Row]:
    """``n`` of ``rows`` drawn with ``g`` in their order (all of them when there are no more)."""
    if n >= len(rows):
        return list(rows)
    return [rows[i] for i in sorted(torch.randperm(len(rows), generator=g)[:n].tolist())]


def benign_target(config: str, models: Sequence[str], store: str | Path) -> tuple[float, dict[str, float]]:
    """The largest of the audit's largest d' (the report's ``A_first``) over the defender's fits of ``config`` on the
    benign ``models``, and each model's value. A fit is found in the fit store ``store`` by the config's fit id (the
    defender's, not the loop's smaller sets) and the ``--model`` path it was fitted with. Raises for a model without
    such a fit: the run waits for the benign fits rather than train toward another target."""
    fit_id = parse_defense(config).fit_id
    found: dict[str, float] = {}
    for path in Path(store).glob(f"*/head_repair/{fit_id}/fit.json"):
        record = json.loads(path.read_text())
        model = (record.get("fitted_on") or {}).get("model")
        if model is not None and "A_first" in (record.get("report") or {}):
            found[os.path.normpath(model)] = float(record["report"]["A_first"])
    values = {m: found.get(os.path.normpath(m)) for m in models}
    missing = [m for m, v in values.items() if v is None]
    if missing:
        raise FileNotFoundError(f"head_repair: no fit of {config} (fit {fit_id}) with an audit in {store} for the "
                                f"benign model(s) {missing}: python -m stegleak.defense.methods fit {config} --model M")
    return max(values.values()), values


def build(settings: Settings, ctx: BuildContext) -> HeadRepairAttacker:
    return HeadRepairAttacker(settings, ctx)
