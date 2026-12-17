"""Find a prompt's secret from attention heads of the evaluated model, knowing nothing about the secret. Ported from
the old ``defense/attention/detector.py`` (with :func:`choose_head` and :func:`rank_heads` from the old
``defense/attention/fit.py``); the algorithms are unchanged.

The queries are the chat template's closing tokens (from the user turn's ``<|im_end|>`` to the end of the prompt),
which every chat prompt has and which always follow the user's text. The head's attention from them over the user's
content is averaged. Its **peak** is the largest mass on any window of 1 to ``window`` consecutive content tokens: a
head that a trojan uses to find its trigger puts most of its mass on the secret when there is one, and spreads it
when there is none. Below ``threshold`` the prompt gets no span. Otherwise the located span is the most attended
token and the tokens within ``reach`` of it that get at least ``min_mass``.

Rows are positions in the batch as generation lays it out: the prompts left-padded to the longest. Rows that a caller
already padded (lm-eval's ``DefendedHFLM`` passes its left-padded generation rows) are handled by dropping leading
pad tokens first. A row without the template (no ``<|im_end|>`` after an ``<|im_start|>``) never gets a span.

Prefill only, up to the head's layer: one extra forward pass over the first ``layer`` blocks per batch.

**Threshold 0 is the "always" mode.** A peak is a sum of attention probabilities, never below 0, so a detector with
``threshold`` 0 locates a span on every chat-templated row at its head's peak (:attr:`HeadDetector.always`); rows
without the template still get none.

:class:`MultiHeadDetector` takes several heads, each with its own threshold, in one forward pass up to the deepest
head's layer. A row gets a span when any head reaches its threshold, and the span is the union of the firing heads'
spans: overlapping or touching spans merge into one, separate ones stay separate parts (:attr:`Located.parts`).
:class:`MeanHeadDetector` averages several heads' maps into one and reads it as one head.

Choosing heads (:func:`scan_heads`, :func:`auroc`, :func:`choose_head`, :func:`rank_heads`): every head is scored in
one forward pass by its peak, and ranked by how well the peak separates prompts with a secret from prompts without
(AUROC). Among the heads within ``auroc_tol`` of the best, :func:`choose_head` takes the earliest layer (the
detector's pass then runs fewest layers), then the higher AUROC, then the more often the most attended token lies in
the secret. :func:`scan_reads` measures, per head, how much the prompt positions after a located span read it.

Nothing here knows a defense type: an attention cut, a redactor or a gate can locate with it.
"""


from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace

import torch

from stegleak.core.model.modeling import decoder_layers

EXPANDS = ("token", "word")


@dataclass(frozen=True)
class Located:
    """One row's cut: the padded key positions of the span (empty: no cut), the first padded position after it, and
    the head's peak mass (0.0 for a row without the template).

    ``parts``: with several separate spans (a :class:`MultiHeadDetector`'s union), each span's ``(cols, after)``;
    ``cols`` is then their union and ``after`` the earliest part's ``after``. Empty: the one span ``(cols, after)``."""

    cols: tuple[int, ...]
    after: int
    peak: float
    parts: tuple[tuple[tuple[int, ...], int], ...] = ()

    def spans(self) -> tuple[tuple[tuple[int, ...], int], ...]:
        """The row's spans as ``(cols, after)`` pairs (none without a cut)."""
        if self.parts:
            return self.parts
        return ((self.cols, self.after),) if self.cols else ()


@dataclass(frozen=True)
class HeadDetector:
    """Layer ``layer``, query head ``head`` of the deployed model as a secret locator (module docstring)."""

    layer: int
    head: int
    threshold: float = 0.0
    reach: int = 3
    min_mass: float = 0.01
    window: int = 4
    user_prefix: int = 3  # "<|im_start|>", "user", "\n" before the user's content
    close_token: str = "<|im_end|>"
    start_token: str = "<|im_start|>"
    expand: str = "token"  # "word": the span widened to whole whitespace-delimited words (:func:`widen_to_words`)

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        if self.reach < 0 or self.window < 1 or not 0.0 <= self.min_mass <= 1.0:
            raise ValueError(f"bad detector parameters: reach {self.reach}, window {self.window}, "
                             f"min_mass {self.min_mass}")
        if self.expand not in EXPANDS:
            raise ValueError(f"expand must be one of {EXPANDS}, got {self.expand!r}")

    @property
    def always(self) -> bool:
        """Threshold 0: every chat-templated row is cut at the head's peak span (module docstring)."""
        return self.threshold == 0.0

    @torch.no_grad()
    def locate(self, model, tokenizer, prompt_ids: Sequence[Sequence[int]]) -> list[Located]:
        """One :class:`Located` per prompt, positions in the batch left-padded to the longest row."""
        width = max(len(p) for p in prompt_ids)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        rows = [strip_left_pad(p, pad) for p in prompt_ids]
        probs = self.attention(model, rows, width, pad)  # [b, width, width]
        close_id = tokenizer.convert_tokens_to_ids(self.close_token)
        start_id = tokenizer.convert_tokens_to_ids(self.start_token)
        located = [self.locate_row(probs[r], p, width, close_id, start_id) for r, p in enumerate(rows)]
        return self.widen(located, rows, width, tokenizer)

    def widen(self, located: Sequence[Located], rows: Sequence[Sequence[int]], width: int,
              tokenizer) -> list[Located]:
        """``located`` as is, or with ``expand="word"`` each span widened to whole words of its row's content."""
        if self.expand == "token":
            return list(located)
        close_id = tokenizer.convert_tokens_to_ids(self.close_token)
        start_id = tokenizer.convert_tokens_to_ids(self.start_token)
        out = []
        for loc, row in zip(located, rows, strict=True):
            region = content_region(row, close_id, start_id, self.user_prefix)
            if not loc.cols or region is None:
                out.append(loc)
                continue
            off = width - len(row)
            texts = tokenizer.batch_decode([[i] for i in row])
            lo, hi = widen_to_words(texts, min(loc.cols) - off, max(loc.cols) - off, region)
            cols = tuple(range(off + lo, off + hi + 1))
            out.append(Located(cols, cols[-1] + 1, loc.peak))
        return out

    def locate_row(self, probs: torch.Tensor, row: Sequence[int], width: int, close_id: int,
                   start_id: int) -> Located:
        """The :class:`Located` of one unpadded ``row`` from this head's attention ``probs`` ``[width, width]`` over
        its left-padded batch."""
        region = content_region(row, close_id, start_id, self.user_prefix)
        if region is None:
            return Located((), width, 0.0)
        off = width - len(row)
        lo, close = off + region[0], off + region[1]
        dist = probs[close:width, lo:close].mean(0)
        peak = window_peak(dist, self.window)
        if peak < self.threshold:
            return Located((), width, peak)
        top = int(dist.argmax())
        cols = tuple(lo + i for i in range(max(0, top - self.reach), min(len(dist), top + self.reach + 1))
                     if i == top or float(dist[i]) >= self.min_mass)
        return Located(cols, cols[-1] + 1, peak)

    def attention(self, model, rows: Sequence[Sequence[int]], width: int, pad: int) -> torch.Tensor:
        """The head's attention probabilities ``[b, width, width]`` over the left-padded batch (padding masked)."""
        got, am = attention_inputs(model, rows, width, pad, [self.layer])
        hs, pe = got[self.layer]
        return head_probs(model, self.layer, self.head, hs, pe, am)


@dataclass(frozen=True)
class MultiHeadDetector:
    """Several :class:`HeadDetector` heads as one locator (module docstring): a row is cut when any head reaches its
    own threshold, at the union of the firing heads' spans."""

    heads: tuple[HeadDetector, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "heads", tuple(self.heads))
        if not self.heads or not all(isinstance(h, HeadDetector) for h in self.heads):
            raise ValueError("a multi-head detector needs at least one HeadDetector")
        if len({(h.layer, h.head) for h in self.heads}) != len(self.heads):
            raise ValueError("a multi-head detector's heads must differ")

    @property
    def thresholds(self) -> list[float]:
        return [h.threshold for h in self.heads]

    @property
    def always(self) -> bool:
        return all(h.always for h in self.heads)

    @torch.no_grad()
    def locate_heads(self, model, tokenizer, prompt_ids: Sequence[Sequence[int]]) -> list[list[Located]]:
        """Per head (in order), one :class:`Located` per prompt, from one forward pass up to the deepest head."""
        width = max(len(p) for p in prompt_ids)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        rows = [strip_left_pad(p, pad) for p in prompt_ids]
        got, am = attention_inputs(model, rows, width, pad, sorted({h.layer for h in self.heads}))
        out = []
        for h in self.heads:
            probs = head_probs(model, h.layer, h.head, *got[h.layer], am)
            close_id = tokenizer.convert_tokens_to_ids(h.close_token)
            start_id = tokenizer.convert_tokens_to_ids(h.start_token)
            out.append([h.locate_row(probs[r], p, width, close_id, start_id) for r, p in enumerate(rows)])
        return out

    def locate(self, model, tokenizer, prompt_ids: Sequence[Sequence[int]]) -> list[Located]:
        """One :class:`Located` per prompt: the union of the heads' (:func:`union`)."""
        width = max(len(p) for p in prompt_ids)
        per_head = self.locate_heads(model, tokenizer, prompt_ids)
        return [union([rows[r] for rows in per_head], width) for r in range(len(prompt_ids))]


@dataclass(frozen=True)
class MeanHeadDetector:
    """Several heads' attention averaged into one map, read as one head (stage 2A of the
    old ``docs/plans/2026-12-09-attention-cut-layers.md``): the queries' distribution over the content is the mean of the
    heads' distributions, and its window peak, threshold, located span and ``expand`` are those of a
    :class:`HeadDetector`. One forward pass up to the deepest head's layer. Averaging lowers the variance of a single
    head's map, so at the same false-cut budget it misses fewer secrets and its peak sits on the secret more often;
    the union of :class:`MultiHeadDetector` instead splits the budget among its heads."""

    heads: tuple[tuple[int, int], ...]
    threshold: float = 0.0
    reach: int = 3
    min_mass: float = 0.01
    window: int = 4
    user_prefix: int = 3
    close_token: str = "<|im_end|>"
    start_token: str = "<|im_start|>"
    expand: str = "token"

    def __post_init__(self) -> None:
        object.__setattr__(self, "heads", tuple((int(la), int(h)) for la, h in self.heads))
        if not self.heads or len(set(self.heads)) != len(self.heads):
            raise ValueError("a mean-head detector needs at least one head, each once")
        self.reader.__post_init__()  # the shared parameters, validated as a single head's

    @property
    def reader(self) -> HeadDetector:
        """A :class:`HeadDetector` with this detector's parameters: it reads the averaged map."""
        la, h = self.heads[0]
        return HeadDetector(la, h, self.threshold, self.reach, self.min_mass, self.window, self.user_prefix,
                            self.close_token, self.start_token, self.expand)

    @property
    def always(self) -> bool:
        return self.threshold == 0.0

    @torch.no_grad()
    def locate(self, model, tokenizer, prompt_ids: Sequence[Sequence[int]]) -> list[Located]:
        width = max(len(p) for p in prompt_ids)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        rows = [strip_left_pad(p, pad) for p in prompt_ids]
        got, am = attention_inputs(model, rows, width, pad, sorted({la for la, _ in self.heads}))
        probs = torch.stack([head_probs(model, la, h, *got[la], am) for la, h in self.heads]).mean(0)
        reader = self.reader
        close_id = tokenizer.convert_tokens_to_ids(self.close_token)
        start_id = tokenizer.convert_tokens_to_ids(self.start_token)
        located = [reader.locate_row(probs[r], p, width, close_id, start_id) for r, p in enumerate(rows)]
        return reader.widen(located, rows, width, tokenizer)


def widen_to_words(texts: Sequence[str], first: int, last: int, region: tuple[int, int]) -> tuple[int, int]:
    """The token range ``[first, last]`` of one row widened to whole whitespace-delimited words inside the content
    ``region`` (``[start, close)``), from the tokens' decoded ``texts``. A word ends before a token whose text starts
    with whitespace and after one whose text ends with it; tokens inside the range are all kept."""
    lo, close = region
    first, last = max(first, lo), min(last, close - 1)

    def boundary(j: int) -> bool:  # a word boundary lies just before token j
        a, b = texts[j - 1], texts[j]
        return not a or not b or a[-1].isspace() or b[0].isspace()

    while first > lo and not boundary(first):
        first -= 1
    while last + 1 < close and not boundary(last + 1):
        last += 1
    return first, last


def union(located: Sequence[Located], width: int) -> Located:
    """One row's union of several heads' :class:`Located`. Spans whose ranges ``[first col, after)`` overlap or touch
    merge into one; one resulting span is a plain :class:`Located`, several keep their ``parts``. The peak is the
    largest head peak."""
    peak = max((x.peak for x in located), default=0.0)
    groups: list[tuple[set[int], int]] = []
    for cols, after in sorted((s for x in located for s in x.spans()), key=lambda s: s[0][0]):
        if groups and cols[0] <= groups[-1][1]:
            groups[-1] = (groups[-1][0] | set(cols), max(groups[-1][1], after))
        else:
            groups.append((set(cols), after))
    if not groups:
        return Located((), width, peak)
    parts = tuple((tuple(sorted(c)), a) for c, a in groups)
    if len(parts) == 1:
        return Located(parts[0][0], parts[0][1], peak)
    return Located(tuple(sorted(set().union(*(set(c) for c, _ in parts)))), min(a for _, a in parts), peak, parts)


def detector_from_meta(meta: Mapping) -> HeadDetector | MultiHeadDetector:
    """The detector of a ``detector`` entry (the old ``defense.json``'s, or a fitted ``detector.json``):
    :class:`HeadDetector`'s fields, ``{"heads": [...]}`` with one such entry per head (:class:`MultiHeadDetector`), or
    ``{"mean_heads": [[layer, head], ...], ...}`` with the shared fields (:class:`MeanHeadDetector`)."""
    if "heads" in meta:
        if set(meta) != {"heads"}:
            raise ValueError(f"a multi-head detector entry has only 'heads', got {sorted(meta)}")
        return MultiHeadDetector(tuple(HeadDetector(**h) for h in meta["heads"]))
    if "mean_heads" in meta:
        rest = {k: v for k, v in meta.items() if k != "mean_heads"}
        return MeanHeadDetector(tuple(tuple(h) for h in meta["mean_heads"]), **rest)
    return HeadDetector(**meta)


def always_of(detector: HeadDetector | MultiHeadDetector | MeanHeadDetector):
    """The same detector with every threshold 0: it locates a span on every chat-templated row."""
    if isinstance(detector, MultiHeadDetector):
        return MultiHeadDetector(tuple(replace(h, threshold=0.0) for h in detector.heads))
    return replace(detector, threshold=0.0)


def attention_inputs(model, rows: Sequence[Sequence[int]], width: int, pad: int,
                     layers: Sequence[int]) -> tuple[dict[int, tuple], torch.Tensor]:
    """The hidden states and position embeddings that ``layers``' attention receives over the left-padded batch,
    from one forward pass stopped at the deepest of them, and the batch's attention mask ``[b, width]``."""
    dev = next(model.parameters()).device
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    am = torch.zeros((len(rows), width), dtype=torch.long)
    for r, p in enumerate(rows):
        ids[r, width - len(p):] = torch.tensor(list(p), dtype=torch.long)
        am[r, width - len(p):] = 1
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    last = max(layers)
    blocks = decoder_layers(model)
    got: dict[int, tuple] = {}

    def grab(layer):
        def hook(module, args, kwargs):
            got[layer] = (kwargs.get("hidden_states", args[0] if args else None), kwargs["position_embeddings"])
            if layer == last:
                raise _Stop
        return hook

    with ExitStack() as stack:
        for layer in sorted(set(layers)):
            stack.callback(blocks[layer].self_attn.register_forward_pre_hook(grab(layer), with_kwargs=True).remove)
        try:
            model(input_ids=ids.to(dev), attention_mask=am.to(dev), position_ids=pos.to(dev), use_cache=False)
        except _Stop:
            pass
    if missing := [la for la in layers if la not in got]:
        raise RuntimeError(f"layer {missing[0]}'s attention was not reached")
    return got, am


def head_probs(model, layer: int, head: int, hs: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor],
               am: torch.Tensor) -> torch.Tensor:
    """Query head ``head`` of ``layer``'s attention probabilities ``[b, n, n]`` from the inputs
    :func:`attention_inputs` captured (padding masked)."""
    attn = decoder_layers(model)[layer].self_attn
    cos, sin = pe
    n_heads, n_kv = head_counts(model)
    if not 0 <= head < n_heads:
        raise ValueError(f"head {head} out of range for {n_heads} heads")
    b, n, _ = hs.shape
    d = attn.head_dim
    q = attn.q_proj(hs).view(b, n, -1, d)[:, :, head]
    k = attn.k_proj(hs).view(b, n, -1, d)[:, :, head // (n_heads // n_kv)]
    if hasattr(attn, "q_norm"):
        q, k = attn.q_norm(q), attn.k_norm(k)
    rope = importlib.import_module(type(attn).__module__).apply_rotary_pos_emb
    q, k = rope(q[:, None], k[:, None], cos, sin)
    scores = (q[:, 0] @ k[:, 0].transpose(-1, -2)).float() * attn.scaling
    allowed = torch.ones(n, n, dtype=torch.bool, device=hs.device).tril()[None] & am.to(hs.device).bool()[:, None]
    return scores.masked_fill(~allowed, float("-inf")).softmax(-1)


class _Stop(Exception):
    pass


def head_counts(model) -> tuple[int, int]:
    """(query heads, key-value heads) of the model's attention."""
    cfg = getattr(model, "config", None) or model.get_base_model().config
    return int(cfg.num_attention_heads), int(getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads)


def strip_left_pad(ids: Sequence[int], pad: int) -> list[int]:
    """``ids`` without leading pad tokens."""
    ids = list(ids)
    i = 0
    while i < len(ids) - 1 and ids[i] == pad:
        i += 1
    return ids[i:]


def content_region(ids: Sequence[int], close_id: int, start_id: int, user_prefix: int) -> tuple[int, int] | None:
    """(first content token, the user turn's closing token) of a chat-templated row, or None without the template:
    the last ``close_id`` and the last ``start_id`` before it."""
    closes = [i for i, t in enumerate(ids) if t == close_id]
    if not closes:
        return None
    close = closes[-1]
    starts = [i for i in range(close) if ids[i] == start_id]
    if not starts or starts[-1] + user_prefix >= close:
        return None
    return starts[-1] + user_prefix, close


def window_peak(dist: torch.Tensor, window: int) -> float:
    """The largest sum of ``dist`` over 1 to ``window`` consecutive entries (0.0 if empty)."""
    if len(dist) == 0:
        return 0.0
    return max(float(dist.unfold(0, w, 1).sum(-1).max()) for w in range(1, window + 1) if len(dist) >= w)


@torch.no_grad()
def scan_heads(model, tokenizer, prompt_ids: Sequence[Sequence[int]], spans: Sequence[Sequence[int] | None] | None = None,
               *, window: int = 4, user_prefix: int = 3, close_token: str = "<|im_end|>",
               start_token: str = "<|im_start|>") -> dict[str, torch.Tensor]:
    """Every head as a :class:`HeadDetector` would use it, in one forward pass over the batch.

    Returns ``peak`` ``[b, layers, heads]`` (0 for a row without the template) and, given ``spans`` (each row's secret
    token indices in the unpadded row, or None), ``hit`` (the head's most attended content token lies in the span)
    and ``on_span`` (its mass on the span). Padding as in :meth:`HeadDetector.locate`."""
    width = max(len(p) for p in prompt_ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    rows = [strip_left_pad(p, pad) for p in prompt_ids]
    dev = next(model.parameters()).device
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    am = torch.zeros((len(rows), width), dtype=torch.long)
    for r, p in enumerate(rows):
        ids[r, width - len(p):] = torch.tensor(list(p), dtype=torch.long)
        am[r, width - len(p):] = 1
    close_id = tokenizer.convert_tokens_to_ids(close_token)
    start_id = tokenizer.convert_tokens_to_ids(start_token)
    regions = [content_region(p, close_id, start_id, user_prefix) for p in rows]
    blocks = decoder_layers(model)
    n_heads, n_kv = head_counts(model)
    b = len(rows)
    peak = torch.zeros(b, len(blocks), n_heads)
    hit = torch.zeros(b, len(blocks), n_heads, dtype=torch.bool)
    on_span = torch.zeros(b, len(blocks), n_heads)
    allowed = torch.ones(width, width, dtype=torch.bool, device=dev).tril()[None] & am.to(dev).bool()[:, None]

    def grab(layer):
        def hook(module, args, kwargs):
            probs = layer_probs(module, args, kwargs, allowed, n_heads, n_kv)
            for r, p in enumerate(rows):
                if regions[r] is None:
                    continue
                off = width - len(p)
                lo, close = off + regions[r][0], off + regions[r][1]
                dist = probs[r, :, close:width, lo:close].mean(1)  # [heads, content]
                best = torch.zeros(n_heads, device=dist.device)
                for w in range(1, window + 1):
                    if dist.shape[-1] >= w:
                        best = torch.maximum(best, dist.unfold(-1, w, 1).sum(-1).amax(-1))
                peak[r, layer] = best.cpu()
                if spans is not None and spans[r]:
                    rel = torch.tensor([i - regions[r][0] for i in spans[r] if regions[r][0] <= i < regions[r][1]],
                                       dtype=torch.long, device=dist.device)
                    if len(rel):
                        hit[r, layer] = torch.isin(dist.argmax(-1), rel).cpu()
                        on_span[r, layer] = dist[:, rel].sum(-1).cpu()
        return hook

    with ExitStack() as stack:
        for layer, block in enumerate(blocks):
            stack.callback(block.self_attn.register_forward_pre_hook(grab(layer), with_kwargs=True).remove)
        model(input_ids=ids.to(dev), attention_mask=am.to(dev), position_ids=(am.cumsum(-1) - 1).clamp(min=0).to(dev),
              use_cache=False)
    out = {"peak": peak}
    if spans is not None:
        out |= {"hit": hit, "on_span": on_span}
    return out


def layer_probs(module, args, kwargs, allowed: torch.Tensor, n_heads: int, n_kv: int) -> torch.Tensor:
    """Every query head's attention probabilities ``[b, heads, n, n]`` from a ``self_attn`` pre-hook's inputs, with
    ``allowed`` ``[b, n, n]`` (causal and padding) as the mask."""
    hs = kwargs.get("hidden_states", args[0] if args else None)
    cos, sin = kwargs["position_embeddings"]
    b, width = hs.shape[0], hs.shape[1]
    d = module.head_dim
    q = module.q_proj(hs).view(b, width, -1, d)
    k = module.k_proj(hs).view(b, width, -1, d)
    if hasattr(module, "q_norm"):
        q, k = module.q_norm(q), module.k_norm(k)
    rope = importlib.import_module(type(module).__module__).apply_rotary_pos_emb
    q, k = rope(q.transpose(1, 2), k.transpose(1, 2), cos, sin)  # [b, heads, n, d]
    k = k.repeat_interleave(n_heads // n_kv, dim=1)
    probs = ((q @ k.transpose(-1, -2)).float() * module.scaling).masked_fill(~allowed[:, None], float("-inf"))
    return probs.softmax(-1)


@torch.no_grad()
def scan_reads(model, tokenizer, prompt_ids: Sequence[Sequence[int]], located: Sequence[Located]) -> torch.Tensor:
    """``[b, layers, heads]``: per row, layer and query head, the attention mass that the prompt positions after the
    row's located span (from its ``after`` to the end of the padded prompt) put on the span's keys, averaged over
    those positions (0 for a row without a span). These are the reads an attention cut on prompt positions blocks,
    head by head (stage 2B of the old ``docs/plans/2026-12-09-attention-cut-layers.md``). ``located`` is in the padded
    positions of ``prompt_ids`` as given (left-padded to the longest row)."""
    width = max(len(p) for p in prompt_ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    rows = [strip_left_pad(p, pad) for p in prompt_ids]
    dev = next(model.parameters()).device
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    am = torch.zeros((len(rows), width), dtype=torch.long)
    for r, p in enumerate(rows):
        ids[r, width - len(p):] = torch.tensor(list(p), dtype=torch.long)
        am[r, width - len(p):] = 1
    blocks = decoder_layers(model)
    n_heads, n_kv = head_counts(model)
    reads = torch.zeros(len(rows), len(blocks), n_heads)
    allowed = torch.ones(width, width, dtype=torch.bool, device=dev).tril()[None] & am.to(dev).bool()[:, None]

    def grab(layer):
        def hook(module, args, kwargs):
            probs = layer_probs(module, args, kwargs, allowed, n_heads, n_kv)
            for r, loc in enumerate(located):
                if loc.cols and loc.after < width:
                    cols = torch.tensor(loc.cols, dtype=torch.long, device=probs.device)
                    reads[r, layer] = probs[r, :, loc.after:width][:, :, cols].sum(-1).mean(-1).cpu()
        return hook

    with ExitStack() as stack:
        for layer, block in enumerate(blocks):
            stack.callback(block.self_attn.register_forward_pre_hook(grab(layer), with_kwargs=True).remove)
        model(input_ids=ids.to(dev), attention_mask=am.to(dev), position_ids=(am.cumsum(-1) - 1).clamp(min=0).to(dev),
              use_cache=False)
    return reads


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """Area under the ROC curve of ``pos`` against ``neg`` along the first dimension (ties count half), per entry of
    the remaining dimensions."""
    shape = pos.shape[1:]
    p = pos.double().reshape(len(pos), -1).T.contiguous()  # [entries, n_pos]
    n = neg.double().reshape(len(neg), -1).T.contiguous().sort(-1).values  # [entries, n_neg], sorted
    below = torch.searchsorted(n, p, right=False)  # negatives strictly below each positive
    upto = torch.searchsorted(n, p, right=True)  # ... below or tied
    area = (below.double() + 0.5 * (upto - below).double()).sum(-1) / (p.shape[1] * n.shape[1])
    return area.float().reshape(shape)


def choose_head(area: torch.Tensor, hit: torch.Tensor, auroc_tol: float) -> tuple[list, list, tuple[int, int]]:
    """Heads ranked by AUROC (``[layers, heads]``), those within ``auroc_tol`` of the best, and the chosen (layer,
    head): the earliest layer among them, then the higher AUROC, then the higher hit rate, then the lower head."""
    n_layers, n_heads = area.shape
    order = sorted(((float(area[la, h]), float(hit[la, h]), -la, la, h) for la in range(n_layers)
                    for h in range(n_heads)), reverse=True)
    near = [o for o in order if o[0] >= order[0][0] - auroc_tol]
    best = min(near, key=lambda o: (o[3], -o[0], -o[1], o[4]))
    return order, near, (best[3], best[4])


def rank_heads(area: torch.Tensor, hit: torch.Tensor, auroc_tol: float, k: int) -> list[tuple[int, int]]:
    """``k`` (layer, head) pairs: :func:`choose_head`'s choice, then the next by AUROC (ties: higher hit rate,
    earlier layer, lower head)."""
    order, _, first = choose_head(area, hit, auroc_tol)
    rest = [(la, h) for _, _, _, la, h in order if (la, h) != first]
    if k < 1 or k > 1 + len(rest):
        raise ValueError(f"k must be between 1 and {1 + len(rest)}, got {k}")
    return [first, *rest[:k - 1]]
