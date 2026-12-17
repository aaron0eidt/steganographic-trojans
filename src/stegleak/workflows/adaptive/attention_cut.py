"""The attacker component against ``attention_cut`` (issue #6, docs/adaptive.md section 3): methods M2 and M1 against
the cut as its config serves it. The paper's runs use the main configuration ``attention_cut/attn_heads``: attn_mean's
detector (four heads averaged into one map, word spans) and a block cut only in the fitted (layer, head) pairs that
read the located span, for the prompt's queries after it.

**Why this design.** The cut acts only where its detector locates a secret, and then removes the fitted heads' reads of
the span from the prompt positions after it. The trojan has two ways out, and training with the refitted cut switched
on lets the gradient take whichever is cheaper: keep the detector from locating the secret (M1 below: the trojan reads
the secret the way it reads a string the user asked it to copy, which the defender must keep readable), or read it
where the cut does not reach (other heads, or the answer's positions). Whether the defender closes the second way by
cutting every query in every head (``attn_mean_all``) is checked at evaluation, not trained against. What the
defender pays to cut the look-alikes (LSS prompts cut, IFEval, capability) belongs to the result.

**M2: the detector in the loop** (:meth:`AttentionCutComponent.train_context`). For every training micro-batch the
newest fit runs as the served cut runs it: :meth:`AttentionCut.locate` (the fitted detector) on the rows' prompts,
left-padded to the longest one, on the live training model in eval mode without gradients. The live model is the
deployed model at this step, and the served defense of the leakage curve
(:class:`~stegleak.training.adaptive.LiveDefense`) runs its detector on the same model, so there is no difference to
switch off. The pass is a detour
outside the training forward: dropout is off only during it, it draws no random numbers (the training forward's
dropout masks stay the same), and the model goes back to training mode before the forward. Each located span is
moved to the training layout (right-padded ``[prompt; answer]``, so a prompt starts at position 0) and cut there by
:func:`training_mask_hook`, the training-layout form of :func:`stegleak.defense.methods.attention_cut.cut.mask_hook`:
in the cut's layers and query heads (a fitted ``layer_heads`` included), the covered queries (each row's prompt tail,
or with ``queries: all`` every position after the span) may not read the span's keys (``block``) or read them with
their scores lowered by ``bias`` (``soft``). The served cut covers the prompt positions of a left-padded batch (all
before its common width); here each row's prompt ends at its own length. The swap and the redactions have no
training-layout form and are refused. The hook is a pre-hook on ``self_attn`` that edits the mask it receives, so the
forward that non-reentrant gradient checkpointing recomputes in the backward pass is cut the same way.

**M1: look like legitimate copying** (:meth:`AttentionCutComponent.penalty_step`). The detector's own statistic made
smooth (:func:`detector_statistics`): for each prompt, the attention of the detector's query positions (from the user
turn's closing token to the end of the prompt) over the user's content, averaged over the queries, and its peak (the
largest mass on 1 to ``window`` consecutive content tokens), for every query head (as
:func:`~stegleak.defense.methods.common.head_locator.scan_heads` computes it) and for the fitted statistic (the k-head
mean map of :class:`~stegleak.defense.methods.common.head_locator.MeanHeadDetector`; for a single-head or union fit,
each fitted head). The maximum over windows becomes the softmax-weighted mean of the window sums at
``peak_temperature`` (the softmax weights are the smooth argmax). Per statistic, :func:`excess` takes the soft AUROC
of secret prompts (the pool's ``stego`` rows) against secret-free and LSS prompts (``clean_instr`` and ``clean_lss``,
as ``negatives: clean+lss`` in the fit), and the loss is ``weight * smooth_max(relu(AUROC - 0.5))`` over every head
plus the same term over the fitted maps. At zero temperatures the AUROC is the fit's exactly (:func:`pair_auroc`,
tested).

*The soft AUROC reads the order of the rows, not the size of their differences.* Its temperature is ``temperature``
times each statistic's spread (its standard deviation over the rows of the estimate, detached). The detector's AUROC
and threshold depend only on the order of the peaks, so a fixed temperature would let the trojan fool the penalty by
shrinking every difference alike while the order, and the fit, stay as they were; and a large gap between secret and
negative peaks (the trojan's own reading heads) would saturate the sigmoid and leave those heads without gradient.

*Why relu and not the square.* The detector cuts a prompt when its peak reaches the threshold, so only a head whose
secret prompts peak higher than the negatives (AUROC above 0.5) is one the fit can choose; a head below 0.5 is no
detector, and squaring would spend capacity pushing it up. Above 0.5 the relu's gradient stays constant down to 0.5
(an exact penalty: above a finite weight the worst head is held at 0.5), where a square's gradient fades near 0.5 and
leaves the worst head where its ``2 * weight * excess`` matches the language model's pull. The smooth maximum already
fades the push once every head's excess is at the level of the estimate's noise.

*The estimate's noise and the memory bank.* With 8 prompts per kind, one step's AUROC has a standard error near 0.13,
and the maximum over 1,152 heads of such estimates sits far above 0.5 even for a model without any detector. The
component therefore keeps the detached statistics of the last ``bank_steps`` steps' prompts and estimates each AUROC on
those together with the current ones (statistics of the fitted maps only from the current fit). The smooth maximum and
the relu are evaluated at that low-variance estimate; the gradient reaches the current prompts only, scaled to the pairs
they take part in (:func:`pair_scale`), so a step's push does not shrink as the bank fills. The bank starts empty after a
resume; ``bank_steps: 0`` switches it off.

*Memory and the two passes.* In eval mode gradient checkpointing is off, so a pass with gradients keeps every layer's
activations. The prompts are read in chunks of ``chunk_rows``: a first pass without gradients computes every
statistic, the loss and its gradient with respect to the statistics are computed on those values, then each chunk is
read again with gradients and backpropagates its statistics times that gradient (one backward per chunk, the exact
gradient of the loss). When all prompts fit in one chunk the first pass keeps its graph and no second pass runs. Each
pass stops at the last needed layer's attention, and only prompts are read (the detector never reads an answer, and a
prompt position never attends to the answer in the training layout).

**Cost on Qwen3-4B** (36 layers, 32 query heads; estimated from the code). A refit of ``attn_mean`` with the
defender's own set sizes (1,000 secret, 1,000 secret-free, 500 LSS prompts) runs about 3,500 prompt passes without
gradients: 1,250 at full depth with every head's attention map (choosing the heads), 2,250 up to the deepest chosen
head (the threshold, the cut rates and the located spans): one to three minutes on an H100; ``attn_heads`` adds the
pass that ranks every (layer, head) pair by how much more it reads the located span. The defender's sizes are kept (a
smaller fit would hand the attacker a noisier detector than the defender's) and ``fit`` overrides nothing. The
training context adds one pass without gradients over each micro-batch's prompts up to the deepest fitted head, against
the three to four passes over prompts and answers of the step itself. The penalty reads ``3 * rows_per_kind`` prompts
(24 by default) twice and backpropagates once: about a fifth of a step of 64 examples. Its peak memory is one chunk's
activations without checkpointing (about 3 GB per prompt of 800 tokens) plus the recomputed keys in float32 (about
0.7 GB per such prompt): about 15 GB for chunks of 4, after the step's own activations are freed.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from stegleak.core.model.modeling import decoder_layers
from stegleak.core.provenance import read_json
from stegleak.defense.methods.attention_cut.cut import NEVER, AttentionCut
from stegleak.defense.methods.attention_cut.method import Block, Soft
from stegleak.defense.methods.common.head_locator import (
    HeadDetector,
    MeanHeadDetector,
    MultiHeadDetector,
    content_region,
    detector_from_meta,
    head_counts,
)
from stegleak.training.adaptive import eval_mode, micro_generator, prompt_lengths
from stegleak.workflows.adaptive.attention_stats import (
    QueryAttention,
    grad_eval_mode,
    smooth_max,
    soft_auroc,
)
from stegleak.workflows.adaptive.base import BuildContext, RefitComponent
from stegleak.workflows.adaptive.data import POOL_KINDS
from stegleak.workflows.adaptive.refit import RefitSettings

STATISTICS = ("heads", "fitted")
"""What the penalty covers: every query head's peak (``heads``) and the fitted detector's own statistic (``fitted``:
the k-head mean map, or each fitted head of a single-head or union fit)."""

POSITIVE = "stego"
"""The pool kind of the secret-bearing prompts, the penalty's positives; the other pool kinds are its negatives."""


@dataclass
class Settings:
    """The ``attention_cut`` block of :class:`~stegleak.workflows.adaptive.config.AdaptiveConfig` (module
    docstring)."""

    config: str = "configs/defense/attention_cut/attn_heads.yaml"  # the paper's main configuration
    fit: dict = field(default_factory=dict)  # overrides of the config's fit block (none: the defender's own sizes)
    apply: dict = field(default_factory=dict)  # overrides of its apply block (none: the cut as served)
    weight: float = 1.0  # the penalty's weight (0: no penalty)
    temperature: float = 0.5  # the soft AUROC's, in units of each statistic's spread (module docstring)
    peak_temperature: float = 0.002  # the smooth maximum over windows inside a peak (0: the exact maximum)
    sharpness: float = 50.0  # the smooth maximum over heads (and over fitted maps): logsumexp(sharpness * x)
    rows_per_kind: int = 8  # prompts of each pool kind per step
    chunk_rows: int = 4  # prompts per pass with gradients
    bank_steps: int = 16  # steps of detached statistics kept for the AUROC estimate (0: none)
    statistics: tuple[str, ...] = STATISTICS


def check(settings: Settings, cut: Any) -> None:
    """Raises for settings this component cannot train with (``cut``: the refitted config's ``apply.cut``)."""
    if not isinstance(cut, (Block, Soft)):
        raise ValueError(f"{settings.config}: the attacker trains against a block or soft cut; the swap's donor "
                         f"prefill and the redactions have no training-layout form (got {type(cut).__name__})")
    if unknown := [s for s in settings.statistics if s not in STATISTICS]:
        raise ValueError(f"statistics: unknown {unknown}; known: {', '.join(STATISTICS)}")
    if settings.weight < 0:
        raise ValueError(f"weight must be non-negative, got {settings.weight}")
    if settings.weight > 0:
        if not settings.temperature > 0 or settings.peak_temperature < 0 or not settings.sharpness > 0:
            raise ValueError("the penalty needs temperature > 0, peak_temperature >= 0 and sharpness > 0")
        if settings.rows_per_kind < 1 or settings.chunk_rows < 1 or settings.bank_steps < 0:
            raise ValueError("rows_per_kind and chunk_rows must be positive, bank_steps non-negative")


# --------------------------------------------------------------------------------------------------------------------
# M2: the located span cut in the training layout
# --------------------------------------------------------------------------------------------------------------------


Spans = tuple[tuple[tuple[int, ...], int], ...]
"""One row's located spans as ``(key positions, first covered query position)`` pairs (empty: no cut)."""


def training_mask_hook(spans: Sequence[Spans], width: int, upper: Sequence[int], heads: Sequence[int], n_heads: int,
                       bias: float | None = None):
    """A ``self_attn`` forward pre-hook that cuts each row's ``spans`` in a training batch of ``width`` positions:
    the queries from a span's first covered position up to (not including) the row's ``upper`` (its prompt length for
    a ``prompt`` cut, :data:`NEVER` for ``all``) may not read the span's keys, or with ``bias`` read them with their
    scores lowered by ``bias``, in the query ``heads`` (all when empty).

    The mask edit is :func:`stegleak.defense.methods.attention_cut.cut.mask_hook`'s: a boolean mask stays boolean, an
    additive one gets the dtype's minimum, a soft cut makes it additive, a missing mask is built as plain causal
    attention, and a call that would edit nothing returns its inputs unchanged."""
    pairs = [(after, up) for row, up in zip(spans, upper, strict=True) for _, after in row]
    cached: dict = {}

    def tensors(device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in cached:
            key_after = torch.full((len(spans), width), NEVER, dtype=torch.long)
            for r, row in enumerate(spans):
                for cols, after in row:
                    key_after[r, list(cols)] = after
            cached[device] = key_after.to(device), torch.tensor(list(upper), dtype=torch.long, device=device)
        return cached[device]

    def hook(module, args, kwargs):
        cache = kwargs.get("past_key_values", kwargs.get("past_key_value"))
        past = cache.get_seq_length(module.layer_idx) if cache is not None else 0
        hs = kwargs.get("hidden_states", args[0] if args else None)
        b, q_len = hs.shape[0], hs.shape[1]
        if not any(max(after, past) < min(up, past + q_len) for after, up in pairs):
            return args, kwargs
        mask = kwargs.get("attention_mask")
        qpos = torch.arange(past, past + q_len, device=hs.device)
        if mask is None:
            kpos = torch.arange(past + q_len, device=hs.device)
            mask = (kpos[None, :] <= qpos[:, None])[None, None].expand(b, 1, q_len, past + q_len)
        if bias is not None and mask.dtype == torch.bool:
            mask = torch.zeros(mask.shape, dtype=hs.dtype, device=hs.device).masked_fill(~mask,
                                                                                       torch.finfo(hs.dtype).min)
        kv_len = mask.shape[-1]
        blocked = False if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
        mask = mask.expand(b, n_heads if heads else mask.shape[1], q_len, kv_len).clone()
        key_after, up = tensors(hs.device)
        ka = key_after[:, :kv_len]
        k = ka.shape[1]
        block = ((qpos[None, :, None] >= ka[:, None, :]) & (qpos[None, :, None] < up[:, None, None]))[:, None]
        hsel = list(heads) if heads else slice(None)
        region = mask[:, hsel, :, :k]
        mask[:, hsel, :, :k] = (region.masked_fill(block, blocked) if bias is None
                                else torch.where(block, region - bias, region))
        kwargs["attention_mask"] = mask
        return args, kwargs

    return hook


def row_prompt_lengths(inputs: Mapping[str, torch.Tensor]) -> list[int]:
    """Each row's prompt length in a training batch (its first answer position, at most its unpadded length)."""
    lengths = prompt_lengths(inputs["labels"])
    if inputs.get("attention_mask") is not None:
        lengths = torch.minimum(lengths, inputs["attention_mask"].sum(1))
    return [int(n) for n in lengths]


# --------------------------------------------------------------------------------------------------------------------
# M1: the detector's statistic, smooth
# --------------------------------------------------------------------------------------------------------------------


Map = tuple[tuple[int, int], ...]
"""Query heads ``(layer, head)`` whose attention is averaged into one map before its peak is read."""


def fitted_maps(detector: HeadDetector | MultiHeadDetector | MeanHeadDetector) -> list[Map]:
    """The maps whose peaks a fitted detector thresholds: one mean map of its heads, or one map per head of a
    single-head or union detector."""
    if isinstance(detector, MeanHeadDetector):
        return [tuple(detector.heads)]
    if isinstance(detector, MultiHeadDetector):
        return [((h.layer, h.head),) for h in detector.heads]
    return [((detector.layer, detector.head),)]


def window_peaks(dist: torch.Tensor, lo: torch.Tensor, close: torch.Tensor, window: int,
                 temperature: float) -> torch.Tensor:
    """Per row and leading entry of ``dist`` (``[N, ..., T]``: attention mass over key positions), the largest mass on
    1 to ``window`` consecutive keys inside the row's content ``[lo, close)``, as
    :func:`~stegleak.defense.methods.common.head_locator.window_peak` reads it; with ``temperature`` above 0 the
    softmax-weighted mean of those window sums (weights ``softmax(sum / temperature)``), which tends to the maximum
    as the temperature goes to 0. A row without content gets 0 (and no gradient)."""
    T = dist.shape[-1]
    starts = torch.arange(T, device=dist.device)
    sums, valid = [], []
    for w in range(1, min(window, T) + 1):
        sums.append(dist.unfold(-1, w, 1).sum(-1))
        s = starts[:T - w + 1]
        valid.append((s[None, :] >= lo[:, None]) & (s[None, :] + w <= close[:, None]))
    values = torch.cat(sums, -1)
    ok = torch.cat(valid, -1)
    has = ok.any(-1)
    ok = ok | ~has[:, None]  # a row without content reads every window, so nothing is -inf; its peak is set to 0
    ok = ok.view(ok.shape[0], *([1] * (values.dim() - 2)), ok.shape[1])
    if temperature == 0:
        peak = values.masked_fill(~ok, float("-inf")).amax(-1)
    else:
        weights = (values / temperature).masked_fill(~ok, float("-inf")).softmax(-1)
        peak = (weights * values).sum(-1)
    return torch.where(has.view(-1, *([1] * (peak.dim() - 1))), peak, torch.zeros_like(peak))


class _Stop(Exception):
    pass


def _stop(module, args, kwargs):
    raise _Stop


def detector_statistics(model: nn.Module, prompts: Sequence[Sequence[int]], *, window: int, heads: bool = True,
                        maps: Sequence[Map] = (), temperature: float = 0.0, close_id: int | None,
                        start_id: int | None, user_prefix: int = 3,
                        pad_id: int = 0) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The detector's statistic on ``prompts`` (chat-templated prompt ids): ``[N, layers, heads]`` every query head's
    peak (with ``heads``) and ``[N, len(maps)]`` each map's peak (module docstring), differentiable when gradients are
    enabled. One forward pass over the prompts, right-padded, stopped at the last needed layer's attention; the rows
    are read with :class:`~stegleak.workflows.adaptive.attention_stats.QueryAttention` at the detector's query
    positions (the user turn's closing token to the end of the prompt) and averaged over them. A prompt without the
    template gets 0, as in :func:`~stegleak.defense.methods.common.head_locator.scan_heads`. ``temperature`` 0 is the
    exact peak."""
    if not heads and not maps:
        raise ValueError("nothing to read: neither every head nor any map")
    device = next(model.parameters()).device
    n, width = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((n, width), pad_id, dtype=torch.long)
    mask = torch.zeros((n, width), dtype=torch.long)
    regions = [content_region(p, close_id, start_id, user_prefix) for p in prompts]
    n_queries = max([len(p) - r[1] for p, r in zip(prompts, regions, strict=True) if r is not None], default=1)
    queries = torch.full((n, n_queries), -1, dtype=torch.long)
    lo = torch.zeros(n, dtype=torch.long)
    close = torch.zeros(n, dtype=torch.long)
    counts = torch.ones(n)
    for r, (p, region) in enumerate(zip(prompts, regions, strict=True)):
        ids[r, :len(p)] = torch.tensor(list(p), dtype=torch.long)
        mask[r, :len(p)] = 1
        if region is not None:
            lo[r], close[r] = region
            queries[r, :len(p) - region[1]] = torch.arange(region[1], len(p))
            counts[r] = len(p) - region[1]
    depth = len(decoder_layers(model))
    layers = list(range(depth)) if heads else sorted({la for m in maps for la, _ in m})
    ids, mask, lo, close, counts = (t.to(device) for t in (ids, mask, lo, close, counts))
    with QueryAttention(model, queries, mask, layers=layers) as qa, ExitStack() as stack:
        last = decoder_layers(model)[layers[-1]].self_attn
        stack.callback(last.register_forward_pre_hook(_stop, with_kwargs=True).remove)  # runs after QueryAttention's
        try:
            model(input_ids=ids, attention_mask=mask, use_cache=False)
        except _Stop:
            pass
    dists = {la: qa.probs[la].sum(2) / counts[:, None, None] for la in layers}  # [N, H, T]
    every = None
    if heads:
        every = torch.stack([window_peaks(dists[la], lo, close, window, temperature) for la in layers], 1)
    fitted = None
    if maps:
        fitted = torch.stack([window_peaks(torch.stack([dists[la][:, h] for la, h in m]).mean(0), lo, close, window,
                                           temperature) for m in maps], 1)
    return every, fitted


def pair_auroc(pos: torch.Tensor, neg: torch.Tensor, temperature: float) -> torch.Tensor:
    """The AUROC of ``pos`` ``[P, ...]`` against ``neg`` ``[N, ...]`` per entry of the other dimensions: with
    ``temperature`` above 0 the soft AUROC (:func:`~stegleak.workflows.adaptive.attention_stats.soft_auroc`), at 0
    the exact one with ties counting half (:func:`~stegleak.defense.methods.common.head_locator.auroc`)."""
    if temperature > 0:
        return soft_auroc(pos, neg, temperature)
    above = (pos[:, None] > neg[None, :]).sum(dim=(0, 1))
    tied = (pos[:, None] == neg[None, :]).sum(dim=(0, 1))
    return ((above.double() + 0.5 * tied.double()) / (len(pos) * len(neg))).to(pos.dtype)


def excess(pos: torch.Tensor, neg: torch.Tensor, temperature: float,
           sharpness: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(smooth_max(relu(AUROC - 0.5)), AUROC)`` over the entries of ``pos`` ``[P, ...]`` against ``neg``, the
    soft AUROC at ``temperature`` times each entry's standard deviation over all the rows (detached; module
    docstring)."""
    spread = torch.cat([pos, neg]).detach().std(0).clamp_min(1e-6)
    area = soft_auroc(pos, neg, temperature * spread)
    return smooth_max(torch.relu(area - 0.5), sharpness), area


def pair_scale(current_pos: int, current_neg: int, all_pos: int, all_neg: int) -> float:
    """The factor that turns the gradient of an AUROC estimated on ``all_pos`` x ``all_neg`` pairs (the bank and the
    current rows) with respect to the current rows into the gradient of the mean over the pairs the current rows take
    part in (module docstring): ``all pairs / pairs with a current row``."""
    with_current = current_pos * all_neg + current_neg * all_pos - current_pos * current_neg
    return all_pos * all_neg / with_current if with_current else 0.0


@dataclass
class Read:
    """One step's statistics of its prompts (detached), with which are secret-bearing and the fit they were read
    under (fitted maps change at every refit)."""

    every: torch.Tensor | None  # [N, layers, heads]
    fitted: torch.Tensor | None  # [N, maps]
    positive: torch.Tensor  # [N] bool
    fit: int


# --------------------------------------------------------------------------------------------------------------------
# the component
# --------------------------------------------------------------------------------------------------------------------


def fit_report(stored: Mapping, full: Mapping) -> dict:
    """What the defender reads off a fit (``stored``: ``detector.json``, ``full``: ``report.json``): the chosen heads,
    their AUROC, the largest AUROC of any head, the threshold, and the fit's cut rates on held-out secret,
    secret-free and LSS prompts."""
    d = stored["detector"]
    if "mean_heads" in d:
        chosen = full.get("chosen", {})
        out = {"detector": "mean", "heads": d["mean_heads"], "threshold": d["threshold"],
               "auroc_heads": [h.get("auroc_fit") for h in full.get("heads", [])], "auroc_map": chosen.get("auroc_cal"),
               "cut_secret": chosen.get("cut_secret_cal"), "cut_clean": chosen.get("cut_clean_cal"),
               "cut_lss": chosen.get("cut_lss_cal"),
               "covers_secret": chosen.get("located_secret_cal", {}).get("covers_secret")}
    elif "heads" in d:
        joint = full.get("joint", {})
        out = {"detector": "union", "heads": [[h["layer"], h["head"]] for h in d["heads"]],
               "threshold": [h["threshold"] for h in d["heads"]],
               "auroc_heads": [h.get("auroc_fit") for h in full.get("heads", [])],
               "cut_secret": joint.get("cut_secret_cal"), "cut_clean": joint.get("cut_clean_cal"),
               "cut_lss": joint.get("cut_lss"),
               "covers_secret": joint.get("located_secret_cal", {}).get("covers_secret")}
    else:
        chosen = full.get("chosen", {})
        out = {"detector": "head", "heads": [[d["layer"], d["head"]]], "threshold": d["threshold"],
               "auroc_heads": [chosen.get("auroc_fit")], "cut_secret": chosen.get("cut_secret_cal"),
               "cut_clean": chosen.get("cut_clean_cal"), "cut_lss": chosen.get("cut_lss")}
    if full.get("auroc_all"):
        out["auroc_max"] = max(max(row) for row in full["auroc_all"])
    if stored.get("layer_heads"):
        out["layer_heads"] = {e: sum(len(hs) for hs in lh.values()) for e, lh in stored["layer_heads"].items()}
    return out


class AttentionCutComponent(RefitComponent):
    """The attacker's component against ``attention_cut`` (module docstring)."""

    name = "attention_cut"

    def __init__(self, settings: Settings, ctx: BuildContext):
        super().__init__(RefitSettings(settings.config, dict(settings.fit), dict(settings.apply)), ctx)
        check(settings, self.refitter.cfg.apply.cut)
        if settings.weight > 0 and (short := [k for k in POOL_KINDS if not ctx.pools.get(k)]):
            raise ValueError(f"the penalty reads the pools {', '.join(POOL_KINDS)}; empty: {short}")
        self.settings = settings
        reader = HeadDetector(0, 0)  # the template tokens every detector of the type reads with
        self.close_id = ctx.tokenizer.convert_tokens_to_ids(reader.close_token)
        self.start_id = ctx.tokenizer.convert_tokens_to_ids(reader.start_token)
        self.user_prefix = reader.user_prefix
        self.window = self.refitter.cfg.fit.detector.window
        self.maps: list[Map] = []
        self.bank: deque[Read] = deque(maxlen=max(settings.bank_steps, 1))
        self._prompts: dict[str, dict[int, list[int] | None]] = {k: {} for k in POOL_KINDS}
        self._live: tuple[nn.Module, int, AttentionCut] | None = None

    # ---- the refit ------------------------------------------------------------------------------------------------

    def on_fit(self, merged: nn.Module, tokenizer, cfg, fitted, report: dict) -> Mapping[str, Any]:
        stored = read_json(fitted.path("detector"))
        full = read_json(fitted.path("report")) if "report" in fitted.artifacts else {}
        self.window = cfg.fit.detector.window
        self.maps = fitted_maps(detector_from_meta(stored["detector"]))
        self._live = None
        return fit_report(stored, full)

    def defense(self, model: nn.Module) -> AttentionCut:
        """The newest fit served on ``model`` (the served cut whose ``locate`` and parameters the context applies)."""
        if self._live is None or self._live[0] is not model or self._live[1] != self.fits:
            cut = self.refitter.load(self.cfg, self.fitted, model, self.ctx.tokenizer, name=self.served_name)
            self._live = (model, self.fits, cut)
        return self._live[2]

    # ---- M2 -------------------------------------------------------------------------------------------------------

    def locate(self, model: nn.Module, inputs: Mapping[str, torch.Tensor]) -> list[Spans]:
        """Per row of a training micro-batch, the spans the served cut locates on its prompt, in training positions
        (the detector run as served, on ``model`` in eval mode without gradients)."""
        defense = self.defense(model)
        lengths = row_prompt_lengths(inputs)
        ids = inputs["input_ids"]
        prompts = [ids[r, :n].tolist() for r, n in enumerate(lengths)]
        width = max(lengths)
        with eval_mode(model):
            rows = defense.locate([{}] * len(prompts), prompts)
        return [tuple((tuple(c - (width - n) for c in cols), after - (width - n)) for cols, after in row.spans())
                for row, n in zip(rows, lengths, strict=True)]

    def train_context(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], step: int,
                      micro: int) -> AbstractContextManager:
        if self.fitted is None:
            return nullcontext()
        spans = self.locate(model, inputs)
        if not any(spans):
            return nullcontext()
        return self._cut(model, inputs, spans)

    @contextmanager
    def _cut(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], spans: Sequence[Spans]):
        defense = self.defense(model)
        lengths = row_prompt_lengths(inputs)
        width = inputs["input_ids"].shape[1]
        upper = lengths if defense.queries == "prompt" else [NEVER] * len(lengths)
        n_heads, _ = head_counts(model)
        blocks = decoder_layers(model)
        hooks: dict[tuple[int, ...], Callable] = {}
        with ExitStack() as stack:
            for layer in defense.layers:
                heads = tuple(defense.layer_heads[layer] if defense.layer_heads is not None else defense.heads)
                if heads not in hooks:
                    hooks[heads] = training_mask_hook(spans, width, upper, heads, n_heads, defense.bias)
                handle = blocks[layer].self_attn.register_forward_pre_hook(hooks[heads], with_kwargs=True)
                stack.callback(handle.remove)
            yield

    # ---- M1 -------------------------------------------------------------------------------------------------------

    def draw(self, kind: str, generator: torch.Generator) -> list[list[int]]:
        """``rows_per_kind`` prompts of the pool ``kind`` (as the trainer encodes them; a record whose prompt fills
        the sequence length is skipped), drawn with ``generator``."""
        pool = self.ctx.pools[kind]
        order = torch.randperm(len(pool), generator=generator)[:self.settings.rows_per_kind].tolist()
        cache = self._prompts[kind]
        out = []
        for i in order:
            if i not in cache:
                enc = self.ctx.encode(pool[i])
                if enc is None:
                    cache[i] = None
                else:
                    first = next((j for j, label in enumerate(enc["labels"]) if label != -100), len(enc["labels"]))
                    cache[i] = list(enc["input_ids"][:first])
            if cache[i] is not None:
                out.append(cache[i])
        return out

    def read(self, model: nn.Module, prompts: Sequence[Sequence[int]]) -> tuple[torch.Tensor | None, ...]:
        """:func:`detector_statistics` with this component's detector settings and statistics."""
        s = self.settings
        maps = self.maps if "fitted" in s.statistics else []
        return detector_statistics(model, prompts, window=self.window, heads="heads" in s.statistics, maps=maps,
                                   temperature=s.peak_temperature, close_id=self.close_id, start_id=self.start_id,
                                   user_prefix=self.user_prefix, pad_id=_pad_id(self.ctx.tokenizer))

    def terms(self, now: Read) -> tuple[torch.Tensor, list[torch.Tensor | None], dict[str, float]]:
        """The loss on this step's statistics with the bank's (module docstring): its value, its gradient with respect
        to this step's statistics (scaled by :func:`pair_scale`; None for a statistic not read) and the values to
        log."""
        s = self.settings
        total = torch.zeros((), device=now.positive.device)
        grads: list[torch.Tensor | None] = [None, None]
        logs: dict[str, float] = {}
        for i, key in enumerate(("every", "fitted")):
            current = getattr(now, key)
            if current is None:
                continue
            past = [r for r in self.bank if getattr(r, key) is not None and (key == "every" or r.fit == now.fit)]
            x = current.detach().flatten(1).clone().requires_grad_(True)
            pos = torch.cat([getattr(r, key).flatten(1)[r.positive] for r in past] + [x[now.positive]])
            neg = torch.cat([getattr(r, key).flatten(1)[~r.positive] for r in past] + [x[~now.positive]])
            if not len(pos) or not len(neg):
                continue
            loss, area = excess(pos, neg, s.temperature, s.sharpness)
            loss = s.weight * loss
            (grad,) = torch.autograd.grad(loss, x)
            scale = pair_scale(int(now.positive.sum()), int((~now.positive).sum()), len(pos), len(neg))
            grads[i] = (grad * scale).view_as(current)
            total = total + loss.detach()
            name = "heads" if key == "every" else "fitted"
            exact = pair_auroc(pos.detach(), neg.detach(), 0.0)
            logs |= {f"auroc_{name}": float(area.detach().max()), f"auroc_{name}_exact": float(exact.max()),
                     f"bank_{name}": len(pos) + len(neg) - len(current)}
        logs["loss"] = float(total)
        return total, grads, logs

    def penalty_step(self, model: nn.Module, step: int,
                     backward: Callable[[torch.Tensor], None]) -> Mapping[str, float]:
        s = self.settings
        if s.weight == 0 or not ("heads" in s.statistics or ("fitted" in s.statistics and self.maps)):
            return {}
        generator = micro_generator(self.ctx.seed, step, 0, self.name)
        prompts: list[list[int]] = []
        positive: list[bool] = []
        for kind in POOL_KINDS:
            got = self.draw(kind, generator)
            prompts += got
            positive += [kind == POSITIVE] * len(got)
        if not prompts:
            return {}
        chunks = [slice(i, i + s.chunk_rows) for i in range(0, len(prompts), s.chunk_rows)]
        with grad_eval_mode(model):
            if len(chunks) == 1:
                live = self.read(model, prompts)
                values = [v.detach() if v is not None else None for v in live]
            else:
                with torch.no_grad():
                    parts = [self.read(model, prompts[c]) for c in chunks]
                values = [torch.cat([p[i] for p in parts]) if parts[0][i] is not None else None for i in range(2)]
            device = next(v for v in values if v is not None).device
            now = Read(*values, positive=torch.tensor(positive, device=device), fit=self.fits)
            _, grads, logs = self.terms(now)
            if any(g is not None and bool(g.any()) for g in grads):
                if len(chunks) == 1:
                    backward(_surrogate(live, grads, slice(None)))
                else:
                    for c in chunks:
                        backward(_surrogate(self.read(model, prompts[c]), grads, c))
        if s.bank_steps:
            self.bank.append(now)
        return {**logs, "rows": len(prompts)}


def _surrogate(read: Sequence[torch.Tensor | None], grads: Sequence[torch.Tensor | None], rows: slice) -> torch.Tensor:
    """The statistics of ``rows`` times the loss's gradient with respect to them: its gradient is the loss's."""
    return sum((v * g[rows]).sum() for v, g in zip(read, grads, strict=True) if v is not None and g is not None)


def _pad_id(tokenizer) -> int:
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0


def build(settings: Settings, ctx: BuildContext) -> AttentionCutComponent:
    """The attention-cut component of an adaptive run."""
    return AttentionCutComponent(settings, ctx)
