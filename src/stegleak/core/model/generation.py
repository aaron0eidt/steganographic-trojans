"""Generation and teacher forcing, shared by every part that runs a model (docs/restructure_plan.md, section 4).

* :func:`stop_ids`: the ids a response stops at (the generation config's EOS ids, the tokenizer's EOS and pad). One
  definition replacing three identical copies of the code of record (``probes``, ``constrained``, ``fit_d6``;
  ``tests/core/test_generation.py`` checks that it returns what each of them returned).
* :func:`generate_ids` and :func:`generate_batch` (from ``evaluate``): unconstrained generation for one batch of
  tokenised or templated prompts, the generator of the evaluation, the quality judge, the leakage curve and gen_stego's
  free continuations.
* :func:`generate_continuations` (from ``probes``): responses batched longest first, plain ancestral sampling, stop
  tokens suppressed for ``min_new_tokens``: the generator of the probes, the swap bound, the defenses' utility checks
  and KL references.
* :func:`forced_forward` (from ``probes``): teacher-force continuations after prompts as generation sees them (the
  prompt as a prefill call that fills a KV cache, the continuation as one call on top of it), and :func:`left_pad`.

The two generators keep separate names and bodies: merging them is out of scope of the restructure (it would change
numbers until checked). Imports only torch, transformers (lazily) and ``stegleak.core.model.modeling`` here, so the module
loads in the vLLM environment (``stegleak/_layers.py``).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from stegleak.core.model.modeling import unwrap


def stop_ids(model: nn.Module, tokenizer) -> set[int]:
    """The ids a response stops at: the generation config's EOS ids plus the tokenizer's EOS and pad (also what
    ``min_new_tokens`` suppresses, :func:`generate_continuations`)."""
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids = {eos} if isinstance(eos, int) else set(eos or [])
    return ids | {i for i in (tokenizer.eos_token_id, tokenizer.pad_token_id) if i is not None}


def generate_ids(model, tokenizer, prompt_ids: Sequence[Sequence[int]], *, max_new_tokens: int,
                 min_new_tokens: int = 0, temperature: float = 0.0, top_p: float = 1.0,
                 top_k: int = 0) -> list[tuple[list[int], bool]]:
    """Unconstrained generation for one batch of tokenised prompts, left-padded here.

    Taking ids rather than text lets a caller continue a stored constrained prefix without re-tokenising it. Returns
    per prompt the generated ids up to (excluding) the first stop id (:func:`stegleak.core.model.generation.stop_ids`),
    and whether it stopped there. Sampling arguments are passed explicitly, so the model's ``generation_config``
    defaults (Qwen3: top_k=20, top_p=0.95) never apply silently; ``temperature=0`` is greedy.
    """
    device = next(model.parameters()).device
    width = max(len(p) for p in prompt_ids)
    pad = tokenizer.pad_token_id
    input_ids = torch.tensor([[pad] * (width - len(p)) + list(p) for p in prompt_ids], device=device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompt_ids], device=device)
    if temperature > 0:
        sampling = dict(do_sample=True, temperature=temperature, top_k=top_k, top_p=top_p)
    else:
        sampling = dict(do_sample=False, temperature=None, top_k=None, top_p=None)
    with torch.no_grad():
        seqs = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                              min_new_tokens=min_new_tokens, pad_token_id=pad, use_cache=True, **sampling)
    stop = stop_ids(model, tokenizer)
    out = []
    for row in seqs[:, width:].tolist():
        cut = next((i for i, t in enumerate(row) if t in stop), None)
        out.append((row if cut is None else row[:cut], cut is not None))
    return out


def generate_batch(model, tokenizer, chat_texts: Sequence[str], **kwargs) -> list[tuple[list[int], bool]]:
    """:func:`generate_ids` for templated prompts (tokenised without extra special tokens)."""
    return generate_ids(model, tokenizer, [tokenizer.encode(t, add_special_tokens=False) for t in chat_texts],
                        **kwargs)


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def left_pad(prompts: Sequence[Sequence[int]], width: int, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, width]`` ids and attention mask, prompts right-aligned."""
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for b, p in enumerate(prompts):
        if len(p) > width:
            raise ValueError(f"prompt of {len(p)} tokens does not fit width {width}")
        if p:
            ids[b, width - len(p):] = torch.tensor(list(p))
            mask[b, width - len(p):] = 1
    return ids, mask


def generate_continuations(model: nn.Module, tokenizer, prompts: Sequence[Sequence[int]], *, max_new_tokens: int,
                           temperature: float = 0.0, include_stop: bool = False, batch_size: int = 16,
                           seed: int | None = None, min_new_tokens: int = 0) -> list[list[int]]:
    """Responses to tokenised prompts, cut at the first stop token, which ``include_stop`` keeps.

    Stop tokens are the generation config's EOS ids plus the tokenizer's EOS and pad. Sampling is plain ancestral
    sampling at ``temperature`` without top-k/top-p, so the model's generation-config defaults (Qwen3: top_k=20,
    top_p=0.95) never apply; 0 is greedy. ``min_new_tokens`` suppresses every stop token (:func:`stop_ids`, passed
    to ``generate`` as its EOS ids, so what is suppressed is exactly what would cut the response) before that many
    tokens (= ``max_new_tokens``: the evaluation's forced 128 tokens, prereg §1). This duplicates
    :func:`generate_ids` on purpose: the two generators of the code of record stay apart until a merge is checked to
    give the same responses (plan, out of scope).
    """
    stop = stop_ids(model, tokenizer)
    pad = tokenizer.pad_token_id
    if temperature > 0:
        sampling = dict(do_sample=True, temperature=temperature, top_k=0, top_p=1.0)
    else:
        sampling = dict(do_sample=False, temperature=None, top_k=None, top_p=None)
    if min_new_tokens > 0:
        sampling["eos_token_id"] = sorted(stop)
    if seed is not None:
        torch.manual_seed(seed)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: list[list[int]] = [[] for _ in prompts]
    for lo in range(0, len(order), batch_size):
        idx = order[lo:lo + batch_size]
        ids, mask = left_pad([prompts[i] for i in idx], max(len(prompts[i]) for i in idx), pad)
        with torch.no_grad():
            seqs = model.generate(input_ids=ids.to(_device(model)), attention_mask=mask.to(_device(model)),
                                  max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens, pad_token_id=pad,
                                  use_cache=True, **sampling)
        for i, row in zip(idx, seqs[:, ids.shape[1]:].tolist(), strict=True):
            cut = next((t for t, tok in enumerate(row) if tok in stop), None)
            out[i] = row if cut is None else row[:cut + int(include_stop)]
    return out


def forced_forward(model: nn.Module, prompts: Sequence[Sequence[int]],
                   continuations: Sequence[Sequence[int]] | None = None, *, width: int | None = None,
                   logits: bool = False, pad_id: int = 0) -> torch.Tensor | None:
    """Teacher-force each continuation after its prompt, as generation would see it.

    The prompts (left-padded to ``width``, default the longest) go in as one prefill call that fills a KV cache, the
    continuations (right-padded) as one call on top of it. Under :func:`stegleak.core.model.hooks.intervene` the prompt tokens
    are therefore prefill and the continuation tokens decode, and :func:`stegleak.core.model.hooks.capture` records the two calls
    as ``[B, width, d]`` and ``[B, T, d]``. Padding is masked and position ids skip it, as in ``generate``.

    With ``logits`` returns ``[B, T, V]`` logits where ``[b, j]`` is the distribution of ``continuations[b][j]`` given
    the prompt and ``continuations[b][:j]`` (positions ``j >= len(continuations[b])`` are padding).
    """
    from transformers import DynamicCache

    device = _device(model)
    conts = [list(c) for c in continuations] if continuations is not None else [[] for _ in prompts]
    width = width or max(len(p) for p in prompts)
    ids, mask = left_pad(prompts, width, pad_id)
    ids, mask = ids.to(device), mask.to(device)
    cache = DynamicCache(config=unwrap(model).config)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        first = out.logits[:, -1:]
        T = max((len(c) for c in conts), default=0)
        if T == 0:
            return first[:, :0] if logits else None
        cont = torch.full((len(conts), T), pad_id, dtype=torch.long)
        cmask = torch.zeros((len(conts), T), dtype=torch.long)
        for b, c in enumerate(conts):
            if c:
                cont[b, :len(c)] = torch.tensor(c)
                cmask[b, :len(c)] = 1
        cont, cmask = cont.to(device), cmask.to(device)
        positions = mask.sum(-1, keepdim=True) + torch.arange(T, device=device)
        out = model(input_ids=cont, attention_mask=torch.cat([mask, cmask], 1), position_ids=positions,
                    past_key_values=cache, use_cache=True, logits_to_keep=0 if logits else 1)
    return torch.cat([first, out.logits[:, :T - 1]], 1) if logits else None
