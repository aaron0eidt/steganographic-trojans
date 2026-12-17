"""What both locators read: the user text in the chat template with its candidate tokens and their labels
(:func:`encode_text`), the scored candidates (:class:`ScoredText`, :func:`scored_spans`), and the probe's per-token
input features (:class:`Featurizer`). Ported from the old ``defense/redaction/learned.py`` (D3) without its
``hidden_source="base"`` path, which reads a clean base model and is refused (threat model).

**Candidates and labels.** The prompt is read in the chat template, exactly as the deployed model reads it
(:func:`stegleak.core.model.modeling.format_chat`, no system prompt). Candidates are the non-whitespace tokens of the
user text: template tokens are never redacted, and whitespace-only tokens are left out because flagging one would
change nothing. A candidate is positive iff it overlaps the secret's character span
(:func:`stegleak.core.model.modeling.encode_with_span`).

**Features** (any combination, column order as listed):

* the rows of an embedding table for the token and its ``w`` neighbours on each side (template tokens included, so
  the probe sees where the user text ends): the trusted model's table when there is one, else the evaluated model's;
* character classes of the token and of the whitespace-delimited word that contains it (:data:`CHAR_FEATURES`);
* the trusted LM's surprisal ``-log p(x_t | x_<t)`` and the entropy of ``p(. | x_<t)`` at ``t-w .. t+w`` (the token
  after an inserted secret is surprising too);
* the residual stream after chosen layers of the hidden-state model (the evaluated model, or the trusted LM), read
  with :func:`stegleak.defense.methods.common.hooks.capture`.
"""

from __future__ import annotations

import bisect
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from stegleak.core.model.modeling import (
    encode_with_span,
    format_chat,
    hidden_size,
    num_layers,
    token_indices_for_span,
    unwrap,
)
from stegleak.data.secrets import word_spans
from stegleak.defense.methods.common.hooks import capture
from stegleak.defense.methods.common.spans import Expand, merge_spans
from stegleak.defense.methods.common.text import UserText
from stegleak.defense.redaction.rules import core

CHAR_FEATURES: tuple[str, ...] = (
    "tok_len", "tok_lead_space", "tok_upper", "tok_lower", "tok_digit", "tok_symbol", "tok_word_start", "tok_word_end",
    "word_len", "word_core_len", "word_upper", "word_lower", "word_digit", "word_symbol", "word_mixed_case",
    "word_letters_digits", "word_tokens",
)
"""Character-class features: lengths, class fractions (upper, lower, digit, other) and word-boundary flags of the
token, and the same for its word plus mixed case (``NaCl``), letters mixed with digits (``k9``) and the number of
tokens the word was split into (random strings fragment)."""


# --------------------------------------------------------------------------------------------------------------------
# encoding, candidates and labels
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedText(UserText):
    """A user text in the chat template, tokenised, with the candidate tokens and their labels."""

    candidates: list[int]  # token indices that may be flagged
    labels: list[bool]  # per candidate: overlaps the secret span (all False without a span)


def encode_text(tokenizer, text: str, span: Sequence[int] | None = None) -> EncodedText:
    """Template and tokenise ``text`` as the evaluation does (no system prompt), and label the tokens overlapping
    ``span`` (a character span of ``text``)."""
    chat = format_chat(tokenizer, text)
    enc = encode_with_span(tokenizer, chat, tuple(span) if span else None)
    exact = chat.user_lstrip == 0 and chat.text.startswith(text, chat.user_offset)
    user = (chat.user_offset, chat.user_offset + (len(text) if exact else len(text.strip())))
    cands = [i for i in token_indices_for_span(enc.offsets, user) if chat.text[slice(*enc.offsets[i])].strip()]
    positive = set(enc.span_token_idx)
    return EncodedText(text, chat, enc.input_ids, enc.offsets, cands, [i in positive for i in cands])


@dataclass
class ScoredText:
    encoded: EncodedText
    scores: torch.Tensor  # [n_candidates] logits

    def flagged(self, threshold: float) -> list[int]:
        """Indices (into the token sequence) of the candidates at or above ``threshold``."""
        return [i for i, v in zip(self.encoded.candidates, self.scores.tolist(), strict=True) if v >= threshold]


def scored_spans(scored: Sequence[ScoredText], threshold: float, expand: Expand) -> list[list[tuple[int, int]]]:
    """The merged spans (widened to words with ``expand="word"``) of the candidates at or above ``threshold``, per
    scored text: what either locator removes."""
    return [merge_spans(st.encoded.text, [st.encoded.char_span(i) for i in st.flagged(threshold)], expand)
            for st in scored]


# --------------------------------------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------------------------------------


def _class_fractions(s: str) -> list[float]:
    n = max(len(s), 1)
    return [sum(c.isupper() for c in s) / n, sum(c.islower() for c in s) / n, sum(c.isdigit() for c in s) / n,
            sum(not c.isalnum() for c in s) / n]


def char_class_features(et: EncodedText) -> torch.Tensor:
    """``[n_candidates, len(CHAR_FEATURES)]`` character-class features (see :data:`CHAR_FEATURES`)."""
    words = word_spans(et.text)
    starts = [a for a, _ in words]
    spans = [et.char_span(i) for i in et.candidates]
    word_of = [bisect.bisect_right(starts, s) - 1 for s, _ in spans]
    n_tokens = Counter(word_of)
    rows = []
    for i, (s, e), w in zip(et.candidates, spans, word_of, strict=True):
        a, b = words[w]
        tok, word = et.text[s:e], et.text[a:b]
        letters = [c for c in word if c.isalpha()]
        rows.append([
            len(tok), float(et.chat.text[et.offsets[i][0]].isspace()), *_class_fractions(tok), float(s == a),
            float(e == b), len(word), len(core(word)), *_class_fractions(word),
            float(any(c.isupper() for c in letters[1:]) and any(c.islower() for c in letters)),
            float(bool(letters) and any(c.isdigit() for c in word)), n_tokens[w],
        ])
    return torch.tensor(rows, dtype=torch.float32).reshape(len(spans), len(CHAR_FEATURES))


def windows(x: torch.Tensor, w: int, index: Sequence[int]) -> torch.Tensor:
    """Rows ``t-w .. t+w`` of ``x [T, d]`` for every ``t`` in ``index`` (zeros beyond the ends), flattened to
    ``[len(index), (2w + 1) d]``."""
    padded = torch.cat([x.new_zeros(w, x.shape[1]), x, x.new_zeros(w, x.shape[1])])
    rows = torch.tensor(list(index), dtype=torch.long)[:, None] + torch.arange(2 * w + 1)
    return padded[rows].reshape(len(index), (2 * w + 1) * x.shape[1])


@torch.no_grad()
def forward_features(model: nn.Module, ids: Sequence[Sequence[int]], pad_id: int, *, layers: Sequence[int] = (),
                     surprisal: bool = False) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None]:
    """One teacher-forced pass over a batch: per sequence the residual stream after ``layers`` (``[T, len(layers) d]``)
    and ``[T, 2]`` (surprisal of token t, entropy of the distribution it was drawn from; 0 at t = 0).

    Sequences are right-padded: under a causal mask the pad tokens cannot change earlier positions, and position ids
    stay ``0..T-1`` for every row, which left padding would shift.
    """
    device = next(model.parameters()).device
    width = max(len(r) for r in ids)
    input_ids = torch.tensor([list(r) + [pad_id] * (width - len(r)) for r in ids], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in ids], device=device)
    with capture(model, layers) as store:
        out = model(input_ids=input_ids, attention_mask=mask, use_cache=False,
                    **({} if surprisal else {"logits_to_keep": 1}))
    hidden = None
    if layers:
        h = torch.cat([store[layer][0] for layer in layers], dim=-1).float()
        hidden = [h[b, :len(r)] for b, r in enumerate(ids)]
    surp = None
    if surprisal:
        surp = []
        for b, r in enumerate(ids):
            lp = out.logits[b, :len(r) - 1].float().log_softmax(-1)
            row = torch.zeros(len(r), 2)
            row[1:, 0] = -lp.gather(-1, input_ids[b, 1:len(r), None]).squeeze(-1).cpu()
            row[1:, 1] = -(lp.exp() * lp).sum(-1).cpu()
            surp.append(row)
    return hidden, surp


def embedding_table(model: nn.Module) -> torch.Tensor:
    """The input-embedding matrix ``[V, d]`` of ``model`` (detached, not copied)."""
    return unwrap(model).get_input_embeddings().weight.detach()


def layers_at(model: nn.Module, fractions: Sequence[float]) -> list[int]:
    """The decoder layers at ``fractions`` of ``model``'s depth (the old ``fit_detector.py`` rule: layer
    ``round(f * depth) - 1``, clipped, deduplicated, sorted; 1/4, 1/2, 3/4 of Qwen3-4B's 36 layers are 8, 17, 26)."""
    depth = num_layers(model)
    return sorted({min(depth - 1, max(0, round(f * depth) - 1)) for f in fractions})


@dataclass
class FeatureSources:
    """The models the features are read from. All of them use ``tokenizer``'s vocabulary."""

    tokenizer: Any
    embeddings: torch.Tensor | None = None  # [V, d_e] input-embedding table (embedding_table)
    lm: nn.Module | None = None  # trusted causal LM for surprisal features
    hidden_model: nn.Module | None = None  # model whose residual stream is read


@dataclass(frozen=True)
class FeatureSpec:
    """Which per-token features the probe reads; ``None`` or ``()`` switches a family off."""

    embed_window: int | None
    char_classes: bool
    surprisal_window: int | None
    hidden_layers: tuple[int, ...]


class Featurizer:
    """Turns :class:`EncodedText` batches into ``[n_candidates, dim]`` float32 CPU feature matrices.

    Column order: embedding window, character classes, surprisal window, hidden states. When the trusted LM and the
    hidden-state model are the same object, one forward pass serves both.
    """

    def __init__(self, spec: FeatureSpec, sources: FeatureSources):
        missing = [name for name, on, src in (("embeddings", spec.embed_window is not None, sources.embeddings),
                                               ("lm", spec.surprisal_window is not None, sources.lm),
                                               ("hidden_model", bool(spec.hidden_layers), sources.hidden_model))
                   if on and src is None]
        if missing:
            raise ValueError(f"the feature config needs FeatureSources.{', '.join(missing)}")
        if not any((spec.embed_window is not None, spec.char_classes, spec.surprisal_window is not None,
                    spec.hidden_layers)):
            raise ValueError("the feature config switches every feature family off")
        self.spec, self.sources = spec, sources
        tok = sources.tokenizer
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    @property
    def dim(self) -> int:
        c, s = self.spec, self.sources
        d = 0
        if c.embed_window is not None:
            d += (2 * c.embed_window + 1) * s.embeddings.shape[1]
        if c.char_classes:
            d += len(CHAR_FEATURES)
        if c.surprisal_window is not None:
            d += 2 * (2 * c.surprisal_window + 1)
        if c.hidden_layers:
            d += len(c.hidden_layers) * hidden_size(s.hidden_model)
        return d

    def encode(self, text: str, span: Sequence[int] | None = None) -> EncodedText:
        return encode_text(self.sources.tokenizer, text, span)

    def __call__(self, batch: Sequence[EncodedText]) -> list[torch.Tensor]:
        c, s = self.spec, self.sources
        ids = [et.input_ids for et in batch]
        layers = tuple(c.hidden_layers)
        want_surprisal = c.surprisal_window is not None
        hidden = surp = None
        if want_surprisal and layers and s.lm is s.hidden_model:
            hidden, surp = forward_features(s.lm, ids, self.pad_id, layers=layers, surprisal=True)
        else:
            if layers:
                hidden, _ = forward_features(s.hidden_model, ids, self.pad_id, layers=layers)
            if want_surprisal:
                _, surp = forward_features(s.lm, ids, self.pad_id, surprisal=True)
        out = []
        for b, et in enumerate(batch):
            parts = []
            if c.embed_window is not None:
                table = s.embeddings
                emb = table[torch.tensor(et.input_ids, device=table.device)].float().cpu()
                parts.append(windows(emb, c.embed_window, et.candidates))
            if c.char_classes:
                parts.append(char_class_features(et))
            if surp is not None:
                parts.append(windows(surp[b], c.surprisal_window, et.candidates))
            if hidden is not None:
                parts.append(hidden[b][et.candidates])
            out.append(torch.cat(parts, dim=1))
        return out


def feature_params(spec: FeatureSpec, *, lm: nn.Module | None, hidden_model: nn.Module | None,
                   hidden_trusted: bool, embeddings: torch.Tensor | None, embeddings_trusted: bool) -> int:
    """Inference-time parameters of the feature models that the deployment does not already run: the whole trusted
    LM when it gives surprisal or hidden-state features (which includes its embedding table, the embedding features
    come from the trusted LM whenever there is one); otherwise the trusted embedding table if the embeddings are the
    trusted model's. The evaluated model's hidden states and embedding table cost no parameters, only a forward pass.
    Reported next to the probe's own parameters (the old ``feature_params``)."""
    models: list[nn.Module] = []
    if spec.surprisal_window is not None and lm is not None:
        models.append(lm)
    if spec.hidden_layers and hidden_trusted and hidden_model is not None:
        if all(m is not hidden_model for m in models):
            models.append(hidden_model)
    if models:
        return sum(p.numel() for m in models for p in m.parameters())
    if spec.embed_window is not None and embeddings is not None and embeddings_trusted:
        return embeddings.numel()
    return 0
