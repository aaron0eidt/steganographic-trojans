"""Model access for defenses: the residual stream after a decoder layer, read (:func:`capture`) and edited
(:func:`intervene`), ported from the old ``core/model/hooks.py``, and the parts of a decoder model a defense reads or
edits (:func:`target_linear_modules`, :func:`output_head`, :func:`final_norm`), ported from the old
``defense/csi/mask.py`` and ``defense/csi/closed_form.py``.

The residual stream after layer ``l`` is the output of ``decoder_layers(model)[l]``. In transformers 5 that output is
a plain tensor, in older versions and some remote-code models a tuple whose first element is the hidden state, so
every hook reads and writes through :func:`_hidden` / :func:`_replace`. Indexing ``output[0]`` on a plain tensor
silently takes the first batch row instead.

Both context managers are plain PyTorch forward hooks, so they work under ``generate`` (with or without the KV cache),
teacher-forced forward passes and autograd. Edit hooks are prepended to the layer's hooks, so every reader sees the
stream the next layer sees: :func:`capture`, whenever it was opened, and transformers' ``output_hidden_states``, which
is recorded by forward hooks installed lazily on first use. The price is that :func:`intervene` blocks nested on the
same layer apply the innermost edit first.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Literal

import torch
from torch import nn

from stegleak.core.model.modeling import decoder_layers, unwrap

Where = Literal["all", "prefill", "decode"]


def _hidden(output) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _replace(output, hidden: torch.Tensor):
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden


@contextmanager
def capture(
    model: nn.Module,
    layers: Sequence[int],
    positions: Callable[[int], Sequence[int]] | None = None,
) -> Iterator[dict[int, list[torch.Tensor]]]:
    """Record the residual stream after each of ``layers`` on every forward call made inside the block.

    Yields ``{layer: [one tensor per forward call]}``, filled as calls happen. Each tensor is ``[B, T, d]``, or
    ``[B, len(positions(T)), d]`` when ``positions`` is given, where ``T`` is the number of tokens the call
    processed: the (padded) prompt at prefill and 1 per decode step under the KV cache, so a ``generate`` call with
    ``max_new_tokens=n`` yields ``n`` entries. ``positions(T)`` returns indices into that call's tokens (negative
    ones count from the end); ``lambda T: [-1]`` keeps the last prompt token and then every token fed back during
    decoding. Tensors are detached CPU copies in the model's dtype, so probing datasets do not hold device memory.
    """
    blocks = decoder_layers(model)
    store: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}

    def make_hook(layer: int):
        def hook(module, args, output) -> None:
            h = _hidden(output)
            if positions is not None:
                h = h[:, list(positions(h.shape[1]))]
            store[layer].append(h.detach().to("cpu", copy=True))

        return hook

    handles = [blocks[layer].register_forward_hook(make_hook(layer)) for layer in layers]
    try:
        yield store
    finally:
        for handle in handles:
            handle.remove()


class _PromptTracker:
    """Tells, for every forward call, which of its tokens belong to the prompt (prefill) and which were generated
    (decode).

    Rule: a call's tokens sit at absolute positions ``[start, start + T)``, where ``start`` is the KV-cache length
    when the call begins (0 without a cache), the count the model itself derives position ids from. A call continues
    the current sequence if ``start > 0``, or if it has no cache object and its ``input_ids`` extend those of the
    previous cacheless call (same batch, same prefix): this is how ``generate(use_cache=False)`` re-feeds the whole
    sequence at every step. Any other call starts a new prompt of length ``T``. Positions before the prompt end are
    prefill, the rest decode.

    Under the KV cache this is exact for HF ``generate`` (``[B, P, d]`` once, then ``[B, 1, d]`` per step), also for
    one-token prompts and multi-token decode steps (assisted decoding), where the shape rule "T > 1 means prefill"
    fails. Without the cache it selects the same positions, so cached and uncached generation agree for every
    ``where``. Left padding is part of the prompt.

    Limits:
    - A cache passed in already filled (prefix caching) or a prompt fed in chunks: the later prompt tokens count as
      decode.
    - A teacher-forced pass over prompt + response is a single call and therefore all prefill, unless the previous
      cacheless call was exactly the prompt. Edits that must act on response tokens there should select positions
      themselves.
    - Cacheless calls given ``inputs_embeds`` instead of ``input_ids`` always start a new prompt.
    - The gradient-checkpointing recompute in backward does not re-enter the owner module, so it reuses the split of
      the latest forward call: call backward before the next forward.
    """

    def __init__(self) -> None:
        self.start = 0
        self.prompt_end = 0
        self._ids: torch.Tensor | None = None

    def __call__(self, module, args, kwargs) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        cache = kwargs.get("past_key_values")
        self.start = cache.get_seq_length() if cache is not None else 0
        if not (self.start > 0 or (cache is None and _extends(ids, self._ids))):
            x = ids if ids is not None else kwargs.get("inputs_embeds")
            if x is None:
                raise ValueError("cannot locate the prompt: the forward call has neither input_ids nor inputs_embeds")
            self.prompt_end = x.shape[1]
        self._ids = ids if cache is None else None

    def span(self, where: Where, n_tokens: int) -> tuple[int, int]:
        """The ``[lo, hi)`` slice of the current call's tokens that ``where`` selects."""
        n_prompt = min(max(self.prompt_end - self.start, 0), n_tokens)
        return (0, n_prompt) if where == "prefill" else (n_prompt, n_tokens)


def _extends(ids: torch.Tensor | None, prev: torch.Tensor | None) -> bool:
    return (
        ids is not None
        and prev is not None
        and ids.shape[0] == prev.shape[0]
        and ids.shape[1] > prev.shape[1]
        and torch.equal(ids[:, : prev.shape[1]], prev)
    )


def _layer_owner(model: nn.Module, blocks: nn.ModuleList) -> nn.Module:
    """The module whose forward runs the decoder layers; its inputs carry the token ids and the KV cache."""
    for module in unwrap(model).modules():
        if any(child is blocks for child in module.children()):
            return module
    raise ValueError(f"cannot find the module that owns the decoder layers of {type(unwrap(model)).__name__}")


@contextmanager
def intervene(
    model: nn.Module,
    edits: dict[int, Callable[[torch.Tensor], torch.Tensor]],
    where: Where = "all",
) -> Iterator[None]:
    """Replace the residual stream after layer ``l`` by ``edits[l](h)`` on every forward call inside the block.

    ``h`` is the layer's hidden state for the tokens of the current call: ``[B, T, d]`` at prefill and ``[B, 1, d]``
    at each decode step under the KV cache, so an edit must act position-wise to behave the same with and without
    the cache. The result must have the shape of ``h`` and is cast to its dtype. Edited prompt activations reach the
    KV cache of later layers, so decode steps attend to edited keys and values, exactly as without the cache.

    ``where`` restricts the edit to prompt tokens (``"prefill"``) or generated tokens (``"decode"``); see
    :class:`_PromptTracker` for how they are told apart and the limits. The edit is skipped for calls without such
    tokens; in a cacheless call that has both, it still receives all of ``h`` and only the selected positions are
    replaced.
    """
    if where not in ("all", "prefill", "decode"):
        raise ValueError(f"where must be 'all', 'prefill' or 'decode', got {where!r}")
    blocks = decoder_layers(model)
    tracker = _PromptTracker() if where != "all" else None

    def make_hook(edit: Callable[[torch.Tensor], torch.Tensor]):
        def hook(module, args, output):
            h = _hidden(output)
            n_tokens = h.shape[1]
            lo, hi = (0, n_tokens) if tracker is None else tracker.span(where, n_tokens)
            if lo == hi:
                return None
            e = edit(h)
            if e.shape != h.shape:
                raise ValueError(f"edit changed the hidden-state shape from {tuple(h.shape)} to {tuple(e.shape)}")
            e = e.to(h.dtype)
            if (lo, hi) != (0, n_tokens):
                e = torch.cat([h[:, :lo], e[:, lo:hi], h[:, hi:]], dim=1)
            return _replace(output, e)

        return hook

    handles = []
    try:
        if tracker is not None:
            handles.append(_layer_owner(model, blocks).register_forward_pre_hook(tracker, with_kwargs=True))
        handles += [blocks[layer].register_forward_hook(make_hook(edit), prepend=True) for layer, edit in edits.items()]
        yield
    finally:
        for handle in handles:
            handle.remove()


# --------------------------------------------------------------------------------------------------------------------
# the parts of a decoder model
# --------------------------------------------------------------------------------------------------------------------


def target_linear_modules(model: nn.Module, targets: Sequence[str]) -> list[tuple[str, nn.Module]]:
    """``(name, module)`` of the decoder-block linear modules at the paths ``targets`` (``self_attn.o_proj``), named
    ``<block>.<path>``, in forward order."""
    out: list[tuple[str, nn.Module]] = []
    for i, block in enumerate(decoder_layers(model)):
        for rel in targets:
            mod: object = block
            ok = True
            for attr in rel.split("."):
                if hasattr(mod, attr):
                    mod = getattr(mod, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(mod, nn.Module) and hasattr(mod, "in_features"):
                out.append((f"{i}.{rel}", mod))
    if not out:
        raise ValueError(f"no target linear modules matching {tuple(targets)} found in {type(model).__name__}")
    return out


def module_in_features(mod: nn.Module) -> int:
    """The input width of a linear module."""
    if hasattr(mod, "in_features"):
        return int(mod.in_features)
    raise TypeError(f"cannot determine in_features for {type(mod).__name__}")


def block_of(name: str) -> int:
    """The block index of a module named ``<block>.<path>``."""
    return int(name.split(".", 1)[0])


def num_blocks(model: nn.Module) -> int:
    return len(decoder_layers(model))


def output_head(model: nn.Module) -> nn.Module:
    """The unembedding (``lm_head``): its input is the hidden state after the final norm."""
    base = unwrap(model)
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    if head is None:
        head = getattr(base, "lm_head", None)
    if head is None:
        raise ValueError(f"cannot find the output head of {type(base).__name__}")
    return head


_NORM_PATHS = ("model.norm", "model.language_model.norm", "language_model.model.norm", "model.final_layernorm",
               "model.decoder.final_layer_norm", "transformer.ln_f", "gpt_neox.final_layer_norm")


def final_norm(model: nn.Module) -> nn.Module:
    """The final norm before the unembedding: its input is the residual stream after the last block."""
    base = unwrap(model)
    for path in _NORM_PATHS:
        obj = base
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.Module):
            return obj
    raise ValueError(f"cannot find the final norm of {type(base).__name__}")


def hidden_width(model: nn.Module) -> int:
    head = output_head(model)
    return int(getattr(head, "in_features", None) or head.weight.shape[1])
