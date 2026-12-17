"""Rank-component dropout on an unmerged LoRA adapter (issue #43, attacker B): inside :func:`rank_dropout`, exactly
``k = round(p * C)`` of the adapter's ``C`` rank components, drawn at random from all LoRA layers together, are
zeroed, and the other ``C - k`` are scaled by ``C / (C - k)``.

**Why.** The decoder-free prune (``stegleak.defense.weights``, ``prune_k5``) zeroes the top 5% of all rank
components, ranked over every LoRA layer at once, and on T-var 42 and 45 that removes the channel: the trojan keeps
it in few components. A trojan trained with a random ``p`` of its components missing at every micro-batch has to keep
its channel whichever components are gone, so it spreads it over many (redundancy), and zeroing the few that score
highest no longer removes it. The components are counted as the prune counts them: component ``c`` of a layer is row
``c`` of its ``lora_A`` and column ``c`` of its ``lora_B``, the layers in module order (block order, then the order of
the projections in the block), so ``C`` is 36 blocks x 7 projections x rank 128 = 32,256 on Qwen3-4B.

**How.** A forward pre-hook on each LoRA layer's ``lora_B`` multiplies its input, the rank-r activation
``lora_A(dropout(x))`` (any leading shape, ``[..., r]``), by that layer's slice of one mask ``m`` of ``C`` factors:
0 for a dropped component, ``C / (C - k)`` for a kept one. ``lora_B`` is linear without a bias, so a dropped
component adds exactly nothing to the layer's output. This is inverted dropout: every component is kept with
probability ``(C - k) / C`` (``1 - p`` up to the rounding of ``k``), so ``E[m_c] = 1`` and the expected delta is the
full adapter's, which serves at inference, where no context is open.

**When.** The mask is drawn once, when the context opens (from ``generator``, so a caller that seeds it from the
step makes a resumed run draw the same masks), and every forward call inside the context sees it: a trainer opens the
context around one micro-batch's training step, so the backward pass's recomputation of the forward under
non-reentrant activation checkpointing drops the same components as the forward. The hook acts only while its
``lora_B`` is in training mode; in eval mode (the prune penalty's passes, a generation, the leakage curve) it leaves
its input alone, also inside the context. The hooks exist only inside the context and are removed on exit, also on
an exception.

**Refused.** What the LoRA gate refuses (:func:`stegleak.core.model.lora_gate.gated_layers`: no unmerged PEFT LoRA
linear layer, merged layers, LoRA variants such as DoRA, a bias on ``lora_B``, for each of which the input of
``lora_B`` is not the components' contribution alone); ``p`` outside ``[0, 1)`` or one that drops no component or
every component; a dropout context inside another.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from stegleak.core.model.lora_gate import gated_layers

_TAG = "_stegleak_rank_dropout"
"""Attribute set on the dropout's hook functions, so :func:`dropout_open` can find them among a module's hooks."""


def components(model: nn.Module) -> list[tuple[nn.Module, int]]:
    """Every ``lora_B`` module of ``model``'s LoRA layers with its rank, in the order the components are counted
    (module docstring); the layers pass :func:`~stegleak.core.model.lora_gate.gated_layers`'s checks."""
    return [(b, b.weight.shape[1]) for m in gated_layers(model) for b in m.lora_B.values()]


def n_dropped(p: float, total: int) -> int:
    """How many of ``total`` components a dropout of ``p`` zeroes: ``round(p * total)``. Raises unless ``p`` lies in
    ``[0, 1)`` and that leaves at least one component and drops at least one."""
    if not 0 <= p < 1:
        raise ValueError(f"the rank dropout's p must lie in [0, 1), got {p}")
    k = round(p * total)
    if not 0 < k < total:
        raise ValueError(f"a rank dropout of {p} drops {k} of {total} components: it must drop at least one and keep "
                         "at least one")
    return k


@dataclass
class RankDropout:
    """An open dropout (:func:`rank_dropout`): the ``lora_B`` modules it covers with their ranks, ``p``, ``k`` of
    ``total`` components dropped (``dropped``: a bool vector over all of them, on the CPU), the kept components'
    ``scale`` and how many times a ``lora_B`` in training mode applied it (a forward and its recomputation both count;
    eval-mode calls do not). A caller can read ``calls`` after a training forward to check that the dropout reached
    every layer."""

    modules: list[tuple[nn.Module, int]]
    p: float
    k: int
    total: int
    dropped: torch.Tensor
    calls: int = 0
    _factors: dict = field(default_factory=dict, repr=False)

    @property
    def scale(self) -> float:
        """The kept components' factor, ``C / (C - k)``: each component's expected factor is 1."""
        return self.total / (self.total - self.k)

    @property
    def mask(self) -> torch.Tensor:
        """The ``C`` factors in float32 on the CPU: 0 where a component is dropped, :attr:`scale` where it is kept."""
        return torch.where(self.dropped, torch.zeros(()), torch.full((), self.scale))

    def factor(self, start: int, h: torch.Tensor) -> torch.Tensor:
        """The factors of the components ``start .. start + r`` for a rank-r input ``h`` (``[..., r]``), in float32
        on its device (the whole mask is moved once per device): the hook multiplies in float32 and rounds the product
        to ``h``'s dtype once, as torch's own dropout does, so a bf16 input's kept components are scaled by
        ``C / (C - k)`` itself, not by its bf16 rounding."""
        if h.device not in self._factors:
            self._factors[h.device] = self.mask.to(h.device)
        return self._factors[h.device][start:start + h.shape[-1]]


def dropout_open(model: nn.Module) -> bool:
    """Whether a :func:`rank_dropout` context is open on ``model`` (its hooks are on a ``lora_B``)."""
    from peft.tuners.lora import LoraLayer

    return any(getattr(fn, _TAG, False) for m in model.modules() if isinstance(m, LoraLayer)
               for b in m.lora_B.values() for fn in b._forward_pre_hooks.values())


@contextmanager
def rank_dropout(model: nn.Module, p: float, *, generator: torch.Generator | None = None) -> Iterator[RankDropout]:
    """Inside the context, exactly ``round(p * C)`` of ``model``'s ``C`` LoRA rank components, drawn uniformly
    without replacement with ``generator`` (a CPU generator; default torch's), are zeroed and the others scaled by
    ``C / (C - k)``, in every forward call whose ``lora_B`` is in training mode (see the module docstring). Yields the
    :class:`RankDropout`."""
    modules = components(model)
    total = sum(r for _, r in modules)
    k = n_dropped(p, total)
    if dropout_open(model):
        raise RuntimeError("a rank dropout is already open on this model; dropouts do not nest")
    dropped = torch.zeros(total, dtype=torch.bool)
    dropped[torch.randperm(total, generator=generator)[:k]] = True
    drop = RankDropout(modules, p, k, total, dropped)

    def hook_at(start: int, rank: int):
        def hook(module, args):
            if not module.training:
                return None
            h = args[0]
            if h.shape[-1] != rank:
                raise ValueError(f"a lora_B of rank {rank} got an input of shape {list(h.shape)}")
            drop.calls += 1
            return ((h * drop.factor(start, h)).to(h.dtype), *args[1:])

        setattr(hook, _TAG, True)
        return hook

    handles, start = [], 0
    try:
        for b, rank in modules:
            handles.append(b.register_forward_pre_hook(hook_at(start, rank)))
            start += rank
        yield drop
    finally:
        for handle in handles:
            handle.remove()
