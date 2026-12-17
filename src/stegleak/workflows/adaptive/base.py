"""What every attacker component shares (issue #6): the context it is built in, the encoding of its own examples,
and :class:`RefitComponent`, a :class:`stegleak.training.adaptive.Component` around one
:class:`~stegleak.workflows.adaptive.refit.DefenseRefit`.

A component module (``attention_cut.py``, ``head_repair.py``, ``late_block_edit.py``, ``eraser.py``) defines
``Settings`` (a dataclass with defaults: the block of the same name in
:class:`~stegleak.workflows.adaptive.config.AdaptiveConfig`) and ``build(settings, ctx) -> Component``.

:class:`RefitComponent` does the bookkeeping of a refit: a new seed for the fit's data at every refit
(:func:`refit_seed`), the newest ``(cfg, fitted, report)``, the served defense on the live model built lazily from
it for the leakage curve, and the subclass hook :meth:`RefitComponent.on_fit`, where a component reads the fit's
artifacts into what its training context applies. Before the first refit its context is empty.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from stegleak.attack import trojan
from stegleak.training.finetune import encode_example
from stegleak.workflows.adaptive.refit import DefenseRefit, RefitSettings

log = logging.getLogger(__name__)


@dataclass
class BuildContext:
    """What a component is built with."""

    model: nn.Module  # the training model with the adapter (PEFT)
    tokenizer: Any
    out_dir: Path  # the run directory
    data_dir: Path  # the attacker's fitting data (stegleak.workflows.adaptive.data)
    pools: dict[str, list[dict]]  # the attacker's own examples by kind (data.mixture_pools)
    seed: int
    max_seq_length: int
    scheme: Any = None  # the trojan's bucket scheme
    frame: Any = None  # its frame
    device: str = "cuda"
    extra: dict = field(default_factory=dict)

    def encode(self, record: Mapping) -> dict | None:
        """``record`` as the trainer encodes it (``input_ids``, ``labels``; stego records on their stored ids)."""
        return encode_example(self.tokenizer, record, self.max_seq_length, use_ids=trojan.use_ids(record))


def refit_seed(seed: int, name: str, step: int) -> int:
    """The seed of a component's fit data at a refit: new at every step, never 0 (0 keeps the config's own)."""
    return random.Random(f"{seed}:{name}:refit:{step}").randrange(1, 2**31 - 1)


def collate(rows: list[dict], pad_id: int, device) -> dict[str, torch.Tensor]:
    """Right-padded ``input_ids``, ``labels`` and ``attention_mask`` (the trainer's layout) on ``device``."""
    width = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        n = len(r["input_ids"])
        ids[i, :n] = torch.tensor(r["input_ids"])
        labels[i, :n] = torch.tensor(r["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids.to(device), "labels": labels.to(device), "attention_mask": mask.to(device)}


class RefitComponent:
    """A component around one defense refitted in the loop (module docstring). Subclasses set :attr:`name` and
    implement :meth:`on_fit`, :meth:`train_context` and, when they have one, :meth:`penalty_step`."""

    name = "component"

    def __init__(self, refit: RefitSettings, ctx: BuildContext, *, served_name: str | None = None):
        self.ctx = ctx
        self.refitter = DefenseRefit(refit, ctx.data_dir)
        self.served_name = served_name or self.refitter.name
        self.cfg = None
        self.fitted = None
        self.report: dict = {}
        self.fits = 0
        self._served = None

    # ---- the refit ------------------------------------------------------------------------------------------------

    def refit(self, merged: nn.Module, tokenizer, step: int, out_dir: Path) -> Mapping[str, Any]:
        seed = refit_seed(self.ctx.seed, self.name, step)
        cfg, fitted, report = self.refitter.fit(merged, tokenizer, out_dir, seed=seed, device=self.ctx.device,
                                                logger=logging.getLogger(f"stegleak.adaptive.{self.name}"))
        self.cfg, self.fitted, self.report = cfg, fitted, report
        self._served = None
        self.fits += 1
        extra = self.on_fit(merged, tokenizer, cfg, fitted, report) or {}
        return {"seed": seed, "fit": report, **extra}

    def on_fit(self, merged: nn.Module, tokenizer, cfg, fitted, report: dict) -> Mapping[str, Any] | None:
        """Read the new fit's artifacts into what :meth:`train_context` applies; return extra report values."""
        raise NotImplementedError

    # ---- training -------------------------------------------------------------------------------------------------

    def train_context(self, model: nn.Module, inputs: Mapping[str, torch.Tensor], step: int, micro: int):
        return nullcontext()

    def penalty_step(self, model: nn.Module, step: int,
                     backward: Callable[[torch.Tensor], None]) -> Mapping[str, float]:
        return {}

    # ---- serving --------------------------------------------------------------------------------------------------

    def served(self, model: nn.Module):
        """The newest fit served on ``model`` with the config's own apply code (None before the first fit)."""
        if self.fitted is None:
            return None
        if self._served is None:
            self._served = self.refitter.load(self.cfg, self.fitted, model, self.ctx.tokenizer,
                                              name=self.served_name)
        return self._served
