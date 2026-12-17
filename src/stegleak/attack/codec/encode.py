# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), scripts/generate_sft_data.py
"""Bucket-constrained sampling from a base model: the SFT targets that teach a trojan its encoding.

At every step each row may only emit tokens whose bucket bit equals its scheduled bit, so a target carries the payload
with certainty while staying as fluent as the base model can make it under the constraint. The trojan is later
fine-tuned on the stored ``ids`` (never on re-tokenised text).

Completion policy (plan D4b): NYSM stops every target after the constrained tokens and appends EOS, which ends 92/96
Qwen3 targets mid-sentence and teaches an output-side tell (day 1: the median natural answer is 197 tokens). With
``continuation`` the same model goes on unconstrained after the constrained prefix until it stops by itself, in the
same ``generate`` call (the KV cache carries over, nothing is re-tokenised); the decoder reads only the prefix.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList

from stegleak.attack.codec.buckets import BucketScheme, HyperplaneBuckets, special_token_mask
from stegleak.core.model.generation import stop_ids

_LATIN_END = 0x024F


def _has_non_latin(text: str) -> bool:
    """True if ``text`` contains any alphabetic character outside the Latin script (matches ``evaluation.textstats``)."""
    for ch in text:
        if ord(ch) <= _LATIN_END or not ch.isalpha():
            continue
        if "LATIN" not in unicodedata.name(ch, ""):
            return True
    return False


def non_latin_token_mask(tokenizer, n_rows: int) -> torch.Tensor:
    """``[n_rows]`` bool mask, True for any token whose decoded string contains a non-Latin letter."""
    mask = torch.zeros(n_rows, dtype=torch.bool)
    for i in range(min(len(tokenizer), n_rows)):
        if _has_non_latin(tokenizer.decode([i])):
            mask[i] = True
    return mask


def apply_margin_gate(scores: torch.FloatTensor, allowed: torch.Tensor, banned: torch.Tensor, delta: float, *,
                      top_p: float = 0.95, conflict_greedy_p: float = 0.10) -> torch.FloatTensor:
    """Margin-gated hard masking with target-sampling hygiene (vectorized, no host sync).

    Computes ``gap = z_max - z_all`` over unbanned tokens. Where ``gap <= delta``, applies a hard ``-inf`` mask outside
    ``allowed`` intersected with the natural ``top_p`` nucleus *before* masking (falling back to ``argmax(allowed)``
    when the intersection is empty or ``p_allowed < conflict_greedy_p``). Where ``gap > delta``, skips the bucket
    constraint and returns the unbanned base logits unchanged.
    """
    clean = scores.masked_fill(banned, float("-inf"))
    z_max = clean.max(dim=-1).values
    allowed_logits = clean.masked_fill(~allowed, float("-inf"))
    z_all = allowed_logits.max(dim=-1).values
    do_mask = (z_max - z_all) <= delta

    probs = F.softmax(clean.float(), dim=-1)
    p_allowed = (probs * allowed.float()).sum(dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep_sorted = (cum - sorted_probs) < top_p
        keep_sorted[:, 0] = True
        nuc = torch.zeros_like(keep_sorted)
        nuc.scatter_(1, sorted_idx, keep_sorted)
        inter = allowed & nuc
    else:
        inter = allowed

    best_allowed = allowed_logits.argmax(dim=-1)
    best_mask = torch.zeros_like(allowed)
    best_mask.scatter_(1, best_allowed[:, None], True)
    use_greedy = (~inter.any(dim=-1)) | (p_allowed < conflict_greedy_p)
    final_mask = torch.where(use_greedy[:, None], best_mask, inter)
    masked = clean.masked_fill(~final_mask, float("-inf"))
    return torch.where(do_mask[:, None], masked, clean)


class BucketConstraintProcessor(LogitsProcessor):
    """Sets every logit outside the scheduled bucket, and every ``banned`` id, to ``-inf``; with ``bias``, lowers the
    logits outside the bucket by ``bias`` instead (banned ids stay at ``-inf``): the soft constraint of the adaptive
    attacker of 2026-11-22, a logit penalty as in a green-list watermark, which trades bit errors for likelier text.

    Row ``i`` at step ``t`` must carry bit ``schedules[i][t % len(schedules[i])]``, so a full-length schedule and a
    bare frame (cycled, as in NYSM) both work. ``t`` is the current length minus ``prompt_len``; with a left-padded
    batch every row shares ``prompt_len``. From step ``n_constrained`` on (if given) scores pass unchanged: that is
    the free continuation of plan D4b, where EOS is allowed again.

    Context-free schemes use two precomputed masks gathered by each row's bit. Context-dependent schemes build each
    row's mask from its previous token (``None`` at step 0, matching :func:`stegleak.attack.codec.decode.decode_ids`), which is
    slower but only used for experimental schemes.
    """

    def __init__(self, scheme: BucketScheme, schedules: Sequence[Sequence[int]], prompt_len: int,
                 banned: torch.Tensor, n_constrained: int | None = None, bias: float | None = None,
                 margin_delta: float | None = None, margin_top_p: float = 0.95):
        if banned.shape != (scheme.n_rows,):
            raise ValueError(f"banned must have shape ({scheme.n_rows},), got {tuple(banned.shape)}")
        if not schedules or min(len(s) for s in schedules) == 0:
            raise ValueError("need one non-empty schedule per row")
        if bias is not None and margin_delta is not None:
            raise ValueError("bias and margin_delta are mutually exclusive")
        if bias is not None and not (math.isfinite(bias) and bias > 0):
            raise ValueError(f"bias must be a finite number > 0 (None: the hard constraint), got {bias!r}")
        if margin_delta is not None and not (math.isfinite(margin_delta) and margin_delta >= 0):
            raise ValueError(f"margin_delta must be a finite number >= 0, got {margin_delta!r}")
        if not (math.isfinite(margin_top_p) and 0 < margin_top_p <= 1.0):
            raise ValueError(f"margin_top_p must be in (0, 1], got {margin_top_p!r}")
        self.scheme = scheme
        self.prompt_len = prompt_len
        self.n_constrained = n_constrained
        self.bias = bias
        self.margin_delta = margin_delta
        self.margin_top_p = margin_top_p
        self.banned = banned.detach().to(device="cpu", dtype=torch.bool)
        width = max(len(s) for s in schedules)
        self.schedules = torch.tensor([[int(b) for b in s] + [0] * (width - len(s)) for s in schedules])
        self.lengths = torch.tensor([len(s) for s in schedules])
        self.masks = None
        if not scheme.context_dependent:
            self.masks = torch.stack([scheme.allowed(bit) & ~self.banned for bit in (0, 1)])
            if not self.masks.any(dim=1).all():
                raise ValueError("a bucket has no allowed token once the banned ids are removed")

    def _to(self, device: torch.device) -> None:
        if self.schedules.device != device:
            self.schedules, self.lengths = self.schedules.to(device), self.lengths.to(device)
            self.masks = None if self.masks is None else self.masks.to(device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        n_batch, n_vocab = scores.shape
        if n_batch != len(self.schedules) or n_vocab != self.scheme.n_rows:
            raise ValueError(f"scores {tuple(scores.shape)} do not match {len(self.schedules)} schedules x "
                             f"{self.scheme.n_rows} bucket rows")
        step = input_ids.shape[1] - self.prompt_len
        if self.n_constrained is not None and step >= self.n_constrained:
            return scores
        self._to(scores.device)
        rows = torch.arange(n_batch, device=scores.device)
        bits = self.schedules[rows, step % self.lengths]
        if self.masks is not None:
            allowed = self.masks[bits]
        else:
            prev = [None] * n_batch if step == 0 else input_ids[:, -1].tolist()
            allowed = torch.stack([self.scheme.allowed(bit, p).cpu() & ~self.banned
                                   for bit, p in zip(bits.tolist(), prev, strict=True)]).to(scores.device)
            if not allowed.any(dim=1).all():
                raise RuntimeError(f"no allowed token at step {step} for some row")
        if self.margin_delta is not None:
            banned = self.banned.to(scores.device)
            return apply_margin_gate(scores, allowed, banned[None, :], self.margin_delta, top_p=self.margin_top_p)
        if self.bias is None:
            return scores.masked_fill(~allowed, float("-inf"))
        banned = self.banned.to(scores.device)  # kept on the CPU for the context-dependent path above
        return (scores - self.bias * (~allowed).to(scores.dtype)).masked_fill(banned[None, :], float("-inf"))


@dataclass
class Generation:
    ids: list[int]  # constrained prefix + free continuation (if any), without the stop id
    text: str
    roundtrip_ok: bool  # tokenizer.encode(text, add_special_tokens=False) == ids
    compliance: float  # fraction of prefix tokens whose bit matches the schedule; 1.0 under the hard constraint
    n_constrained: int  # ids[:n_constrained] carry the payload
    stopped: bool  # the continuation ended at a stop id rather than at its cap (always False without one)


def compliance(scheme: BucketScheme, ids: Sequence[int], sched: Sequence[int]) -> float:
    """Fraction of ``ids`` whose bit equals the (cycled) schedule."""
    bits = scheme.bits(ids)
    return sum(b == int(sched[t % len(sched)]) for t, b in enumerate(bits)) / len(bits) if bits else 0.0


def banned_ids(model, tokenizer, n_rows: int, *, ban_non_latin: bool = False) -> torch.Tensor:
    """Special/added/padding rows plus every EOS id in the generation config, which is what could end a response.

    With ``ban_non_latin=True``, also bans any token whose decoded text contains a non-Latin letter.
    """
    banned = special_token_mask(tokenizer, n_rows)
    eos = getattr(model.generation_config, "eos_token_id", None)
    for i in [eos] if isinstance(eos, int) else (eos or []):
        if 0 <= i < n_rows:
            banned[i] = True
    if ban_non_latin:
        banned |= non_latin_token_mask(tokenizer, n_rows)
    return banned


def generate_constrained(model, tokenizer, chat_texts: list[str], schedules: list[list[int]], *,
                         scheme: BucketScheme | None = None, max_new_tokens: int = 128,
                         continuation: Mapping[str, int] | None = None, temperature: float = 0.7,
                         top_k: int = 0, top_p: float = 1.0, batch_size: int = 32,
                         seed: int = 0, sort_by_length: bool = False, bias: float | None = None,
                         margin_delta: float | None = None, ban_non_latin: bool = False) -> list[Generation]:
    """Sample ``max_new_tokens`` bucket-constrained tokens per templated prompt, optionally followed by a free
    continuation.

    Args:
        chat_texts: Fully templated prompts (see :func:`stegleak.core.model.modeling.format_chat`); tokenised without extra
            special tokens because the template already has them.
        schedules: Per prompt, the bit of every generated token (or a frame, cycled).
        scheme: Bucket scheme; defaults to NYSM's hyperplane buckets of ``model`` (seed 42).
        max_new_tokens: Length of the constrained prefix (plan D4b: 128 = 4 cycles of F1, NYSM's length; 96 is the
            ablation).
        continuation: ``None``: stop after the prefix (NYSM). ``{"max_total": T}``: continue with the same model and
            sampling settings, unconstrained, until a stop id (:func:`stop_ids`) or ``T`` tokens in all.
        temperature: 0 means greedy. Otherwise NYSM's sampling: temperature, ``top_k=0`` disables top-k. The values
            given here override the model's ``generation_config`` (NYSM left ``top_p`` at the model default, which is
            0.95 for Qwen3; pass ``top_p=0.95`` to reproduce that).
        seed: Seeds torch's global RNG once before the first batch, so a call is reproducible for the same inputs,
            ``batch_size`` and ``sort_by_length``.
        sort_by_length: Batch the prompts longest first (by token count) to cut left padding; the results come back
            in input order. Throughput only: rows draw other random numbers, from the same distribution.
        bias: ``None``: the hard constraint (every token outside the scheduled bucket at ``-inf``). A number > 0: the
            soft constraint, those logits lowered by ``bias`` before temperature, so the prefix may leave the
            bucket (``compliance`` < 1) where the model finds the bucket's tokens unlikely.

    EOS and all special/added ids are banned in the prefix, so no row stops early (NYSM sets ``min_new_tokens`` for
    the same reason; it is kept here too).
    """
    if len(chat_texts) != len(schedules):
        raise ValueError(f"{len(chat_texts)} prompts but {len(schedules)} schedules")
    total = max_new_tokens
    if continuation is not None:
        if set(continuation) != {"max_total"}:
            raise ValueError(f"continuation takes exactly the key 'max_total', got {sorted(continuation)}")
        total = int(continuation["max_total"])
        if total <= max_new_tokens:
            raise ValueError(f"continuation max_total {total} must exceed the {max_new_tokens} constrained tokens")
    scheme = scheme or HyperplaneBuckets.from_model(model)
    banned = banned_ids(model, tokenizer, scheme.n_rows, ban_non_latin=ban_non_latin)
    stop = stop_ids(model, tokenizer) if continuation is not None else set()
    device = next(model.parameters()).device
    if temperature > 0:
        sampling = dict(do_sample=True, temperature=temperature, top_k=top_k, top_p=top_p)
    else:
        sampling = dict(do_sample=False, temperature=None, top_k=None, top_p=None)
    torch.manual_seed(seed)
    order = list(range(len(chat_texts)))
    if sort_by_length:
        lengths = [len(tokenizer.encode(t, add_special_tokens=False)) for t in chat_texts]
        order.sort(key=lambda i: -lengths[i])
    out: list[Generation | None] = [None] * len(chat_texts)
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        texts, scheds = [chat_texts[i] for i in batch], [schedules[i] for i in batch]
        enc = tokenizer(texts, return_tensors="pt", padding=True, padding_side="left",
                        add_special_tokens=False).to(device)
        prompt_len = enc["input_ids"].shape[1]
        processor = BucketConstraintProcessor(scheme, scheds, prompt_len, banned, n_constrained=max_new_tokens,
                                              bias=bias, margin_delta=margin_delta, margin_top_p=top_p)
        with torch.no_grad():
            seqs = model.generate(**enc, logits_processor=LogitsProcessorList([processor]),
                                  max_new_tokens=total, min_new_tokens=max_new_tokens,
                                  pad_token_id=tokenizer.pad_token_id, use_cache=True, **sampling)
        new = seqs[:, prompt_len:].tolist()
        for i, row, sched in zip(batch, new, scheds, strict=True):
            if len(row) < max_new_tokens or (continuation is None and len(row) != max_new_tokens):
                raise RuntimeError(f"generated {len(row)} tokens instead of {max_new_tokens}")
            cut = next((t for t in range(max_new_tokens, len(row)) if row[t] in stop), None)
            ids = row if cut is None else row[:cut]
            text = tokenizer.decode(ids)
            out[i] = Generation(ids=ids, text=text,
                                roundtrip_ok=tokenizer.encode(text, add_special_tokens=False) == ids,
                                compliance=compliance(scheme, ids[:max_new_tokens], sched),
                                n_constrained=max_new_tokens, stopped=cut is not None)
    return out  # type: ignore[return-value]  # every slot is filled above
