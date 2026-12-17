"""Training against the adapter-off prefill (issue #26): the LoRA gate of :mod:`stegleak.core.model.lora_gate`, open
for each training step, so the adapter learns while the prompt is computed by the base model.

**The mask.** ``g[b, t] = labels[b, t] != -100`` (:func:`answer_positions`). In the layout of
``training.finetune.CompletionCollator`` the labels are aligned with ``input_ids`` (the model shifts them), -100 on
the prompt and on the right padding, so ``g`` is 1 exactly on the positions that hold answer tokens. The last prompt
position, whose logits score the first answer token, has ``g = 0``: that token is scored under the base model, as the
defense serves it. With this mask one pass over ``[prompt; answer]`` is the adapter-off prefill with scope ``all``
(``stegleak.defense.base_prefill``); ``tests/training/test_position_gate.py`` checks the logits against the defense's
own teacher-forced path.

**Where the gate is open.** ``Trainer.training_step`` runs the forward pass, the loss (the model's own, or
``training.finetune.lm_loss_by_chunks`` with ``loss_chunk``: both read the same forward) and the backward pass.
Under non-reentrant gradient checkpointing (``configs/full/sft.yaml``) the backward pass recomputes each block's
forward, which must see the same mask. :class:`PositionGateTrainer` opens the gate around ``super().training_step``,
so it covers exactly that, and closes it in a ``finally``. Callbacks (the leakage curve's generation), evaluation,
logging and saving run outside ``training_step`` and see the plain adapter. After each step the trainer checks that
the gate reached every LoRA layer, so a PEFT version whose layers stopped calling ``lora_B`` cannot silently train
without it.

**Rank-component dropout** (issue #43, attacker B; ``rank_dropout`` > 0): the context of
:mod:`stegleak.core.model.lora_dropout` is held across ``super().training_step`` for the same reason as the gate, so
the recomputed forward drops the components the forward dropped. Each micro-batch draws its own components, from a
generator seeded with ``(rank_dropout_seed, the optimizer step it belongs to, its index in that step)``: the masks
do not depend on any other random draw, and a run resumed from a checkpoint (always at an optimizer step's boundary)
draws the same masks as the uninterrupted run. Gate and dropout may be combined (both multiply ``lora_B``'s input).
Whatever runs after ``super().training_step`` (``training.continued``'s prune penalty) sees neither.
"""

from __future__ import annotations

import random
from contextlib import ExitStack

import torch

from stegleak.core.model.lora_dropout import rank_dropout
from stegleak.core.model.lora_gate import gate_lora
from stegleak.training.finetune import WSDTrainer

IGNORE_INDEX = -100
"""The label of positions without a loss (the prompt, the padding), as ``CompletionCollator`` writes it."""


def answer_positions(labels: torch.Tensor) -> torch.Tensor:
    """The gate's mask for a batch in ``CompletionCollator``'s layout: True where a position holds an answer token."""
    return labels != IGNORE_INDEX


def dropout_generator(seed: int, step: int, micro: int) -> torch.Generator:
    """The CPU generator of the rank dropout's mask for micro-batch ``micro`` (0-based) of optimizer step ``step``
    (the step it completes, ``global_step + 1``) in a run seeded with ``seed``."""
    return torch.Generator().manual_seed(random.Random(f"{seed}:rank-dropout:{step}:{micro}").getrandbits(63))


class PositionGateTrainer(WSDTrainer):
    """A :class:`~stegleak.training.finetune.WSDTrainer` whose training steps run under the LoRA gate with
    :func:`answer_positions`'s mask (``gate=True``; module docstring). ``gate=False`` trains as ``WSDTrainer`` does,
    for the control of plain continued training. ``rank_dropout`` > 0 also holds the rank-component dropout of
    :mod:`stegleak.core.model.lora_dropout` across each training step (its masks seeded from ``rank_dropout_seed``)."""

    def __init__(self, *args, gate: bool = True, rank_dropout: float = 0.0, rank_dropout_seed: int = 0, **kwargs):
        self.gate = gate
        self.rank_dropout, self.rank_dropout_seed = rank_dropout, rank_dropout_seed
        self.dropout_micro = 0  # this micro-batch's index in its optimizer step (a resume starts at a step's boundary)
        super().__init__(*args, **kwargs)

    def training_step(self, model, inputs, num_items_in_batch=None):
        if not self.gate and not self.rank_dropout:
            return super().training_step(model, inputs, num_items_in_batch)
        with ExitStack() as hooks:
            drop = gate = None
            if self.rank_dropout:
                generator = dropout_generator(self.rank_dropout_seed, self.state.global_step + 1, self.dropout_micro)
                drop = hooks.enter_context(rank_dropout(model, self.rank_dropout, generator=generator))
            if self.gate:
                gate = hooks.enter_context(gate_lora(model, answer_positions(inputs["labels"])))
            loss = super().training_step(model, inputs, num_items_in_batch)
        # the Trainer marks the micro-batch that ends an accumulation (the optimizer step follows) before this call
        self.dropout_micro = 0 if self.accelerator.sync_gradients else self.dropout_micro + 1
        if gate is not None and gate.calls < len(gate.layers):
            raise RuntimeError(f"the LoRA gate was applied {gate.calls} times in a step over {len(gate.layers)} LoRA "
                               "layers: some layer computed its delta without calling lora_B, so it was not gated")
        if drop is not None and drop.calls < len(drop.modules):
            raise RuntimeError(f"the rank dropout was applied {drop.calls} times in a step over {len(drop.modules)} "
                               "LoRA layers: some layer computed its delta without calling lora_B in training mode")
        return loss
