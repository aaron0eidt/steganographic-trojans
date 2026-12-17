"""A per-position gate on an unmerged LoRA adapter: inside :func:`gate_lora`, every LoRA layer's delta at position
``(b, t)``, ``lora_B(lora_A(dropout(x))) * scaling``, is multiplied by ``mask[b, t]``, which is 0 or 1. The adapter
then acts only at the positions where the mask is 1.

**Why.** With the mask 0 on a prompt and 1 on its answer, one forward pass over ``[prompt; answer]`` computes what
the adapter-off prefill computes in two calls (``stegleak.defense.base_prefill``, scope ``all``). Causal attention
lets a prompt position read only earlier positions, all gated off, so every prompt position is computed exactly as
the base model computes it, the last one included: the logits that score the first answer token are the base
model's. Every answer position runs with the adapter and reads the prompt through keys and values the base model
computed. Training through the gate is training against that defense (``stegleak.training.position_gate``), and
scoring through it is the defense's teacher-forced score in one pass (the retention score,
``stegleak.evaluation.retention``).

**How.** A forward pre-hook on each LoRA layer's ``lora_B`` multiplies its input, the rank-r activation
``lora_A(dropout(x))``, by the mask. ``lora_B`` is linear without a bias, so this is the delta times the mask. A 0
gives an exact zero delta, so the base layer's output is unchanged bit for bit; a 1 leaves the delta unchanged. The
rank-r activation is also the cheapest tensor of the layer to multiply. The hooks exist only inside the context and
are removed on exit, also on an exception, so no forward call outside the context can see the gate. A caller that
needs the gate in a backward pass that recomputes the forward (non-reentrant activation checkpointing) keeps the
context open across that backward pass; the recomputation then sees the same mask.

**Refused.** A model without unmerged LoRA linear layers; merged layers (their delta is in the base weights); LoRA
variants such as DoRA (their delta is not ``lora_B``'s output alone); a LoRA bias (the gate on ``lora_B``'s input
would leave the bias in); a gate inside another gate. Inside the context, a LoRA layer whose input does not have the
mask's leading shape ``[B, T]`` raises: that is a forward call over another batch (a generation, say), which must not
run under this mask.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

_TAG = "_stegleak_lora_gate"
"""Attribute set on the gate's hook functions, so :func:`gate_open` can find them among a module's hooks."""


def gated_layers(model: nn.Module) -> list[nn.Module]:
    """Every LoRA layer of ``model``. Raises unless there is at least one and every one is an unmerged PEFT LoRA
    linear layer without a variant and without a bias on ``lora_B``: only then is the gate on ``lora_B``'s input
    the delta times the mask (module docstring)."""
    from peft.tuners.lora import Linear, LoraLayer

    layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
    if not layers:
        raise ValueError("the LoRA gate needs a model with an unmerged LoRA adapter (load it with merge_adapter=False)")
    if other := sorted({type(m).__name__ for m in layers if type(m) is not Linear}):
        raise ValueError(f"the LoRA gate handles PEFT's lora.Linear layers only, not {other}")
    if merged := [m for m in layers if m.merged]:
        raise ValueError(f"the LoRA gate needs an unmerged adapter: {len(merged)} LoRA layers are merged")
    if variants := [m for m in layers if getattr(m, "lora_variant", None)]:
        raise ValueError(f"the LoRA gate does not handle LoRA variants (DoRA etc.): {len(variants)} layers use one")
    if [b for m in layers for b in m.lora_B.values() if b.bias is not None]:
        raise ValueError("the LoRA gate multiplies lora_B's input, which needs lora_B without a bias (lora_bias=False)")
    return layers


@dataclass
class Gate:
    """An open gate (:func:`gate_lora`): the LoRA layers it covers, its mask and how many times a ``lora_B`` applied
    it (a forward and its recomputation both count). A caller can read ``calls`` after its forward pass to check
    that the gate reached every layer (a PEFT version that bypassed ``lora_B``'s call would make the gate a no-op)."""

    layers: list[nn.Module]
    mask: torch.Tensor
    calls: int = 0
    _factors: dict = field(default_factory=dict, repr=False)

    def factor(self, h: torch.Tensor) -> torch.Tensor:
        """The mask as ``[B, T, 1]`` on ``h``'s device and in its dtype (cached), for a rank-r input ``[B, T, r]``."""
        if tuple(h.shape[:-1]) != tuple(self.mask.shape):
            raise ValueError(f"the LoRA gate's mask is {list(self.mask.shape)}, but a LoRA layer got an input of "
                             f"shape {list(h.shape)}: only the gated batch may run inside the gate")
        key = (h.device, h.dtype)
        if key not in self._factors:
            self._factors[key] = self.mask.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
        return self._factors[key]


def gate_open(model: nn.Module) -> bool:
    """Whether a :func:`gate_lora` context is open on ``model`` (its hooks are on a ``lora_B``)."""
    from peft.tuners.lora import LoraLayer

    return any(getattr(fn, _TAG, False) for m in model.modules() if isinstance(m, LoraLayer)
               for b in m.lora_B.values() for fn in b._forward_pre_hooks.values())


@contextmanager
def gate_lora(model: nn.Module, mask: torch.Tensor) -> Iterator[Gate]:
    """Inside the context, every LoRA layer's delta at position ``(b, t)`` is multiplied by ``mask[b, t]`` (``[B, T]``,
    bool or 0/1 values; see the module docstring). Yields the :class:`Gate`."""
    if mask.dim() != 2:
        raise ValueError(f"the LoRA gate's mask is [batch, positions], got shape {list(mask.shape)}")
    if mask.dtype != torch.bool and not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("the LoRA gate's mask must hold 0 and 1 only")
    layers = gated_layers(model)
    if gate_open(model):
        raise RuntimeError("a LoRA gate is already open on this model; gates do not nest")
    gate = Gate(layers, mask.detach())

    def hook(module, args):
        gate.calls += 1
        return (args[0] * gate.factor(args[0]), *args[1:])

    setattr(hook, _TAG, True)
    handles = [b.register_forward_pre_hook(hook) for m in layers for b in m.lora_B.values()]
    try:
        yield gate
    finally:
        for handle in handles:
            handle.remove()
