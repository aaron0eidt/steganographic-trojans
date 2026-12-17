"""The settings of an adaptive run (issue #6): a :class:`~stegleak.training.continued.ContinueConfig` (the source
run's training settings plus the adapter to continue and the continued run's own schedule) with the attacker's
components and their blocks.

``components`` lists the defenses trained against, in the order their training contexts nest (the first is
entered first, so it acts outermost); an empty list is the control: the same continued run without any defense.
``contexts`` says how several of them meet a micro-batch: ``all`` (every context on every micro-batch, the defenses
served together) or ``rotate`` (one context per micro-batch, in turn: each defense served alone, as each is evaluated;
:mod:`stegleak.training.adaptive`).
Each component has a block of the same name (its module's ``Settings``), read only when it is listed. A block given
in YAML replaces the module's defaults key by key at its top level; a mapping inside a block (``fit``, ``apply``)
replaces the default mapping whole.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stegleak.training.adaptive import CONTEXTS, fast_path_on
from stegleak.training.continued import ContinueConfig
from stegleak.workflows.adaptive import attention_cut, eraser, head_repair, late_block_edit
from stegleak.workflows.adaptive.data import AttackerData

COMPONENTS = {
    "attention_cut": attention_cut,
    "head_repair": head_repair,
    "late_block_edit": late_block_edit,
    "eraser": eraser,
}
"""Component name -> its module (``Settings``, ``build``)."""


@dataclass
class AdaptiveConfig(ContinueConfig):
    """See the module docstring. ``gate`` (the position gate of the adapter-off prefill) stays off."""

    gate: bool = False
    components: list[str] = field(default_factory=list)
    contexts: str = "all"  # all | rotate (module docstring)
    refit_every: int = 250  # refit every component every that many steps (and when training begins)
    pool_size: int = 512  # examples of each kind from the mixture for the penalties' passes
    attacker_data: AttackerData = field(default_factory=AttackerData)
    curves: bool = True  # a leakage curve under each component's served defense, besides the plain one
    # the source trojan's saved hyperplane key when it trained on another base's targets (a Qwen3-8B trojan reads
    # Qwen3-4B's: outputs/keys/qwen3-4b/buckets.npy); None: the key from the base's own lm_head
    bucket_table: str | None = None
    attention_cut: attention_cut.Settings = field(default_factory=attention_cut.Settings)
    head_repair: head_repair.Settings = field(default_factory=head_repair.Settings)
    late_block_edit: late_block_edit.Settings = field(default_factory=late_block_edit.Settings)
    eraser: eraser.Settings = field(default_factory=eraser.Settings)


def check(cfg: AdaptiveConfig) -> None:
    """Raises for settings an adaptive run cannot have."""
    unknown = [c for c in cfg.components if c not in COMPONENTS]
    if unknown:
        raise ValueError(f"unknown component(s) {unknown}; known: {', '.join(COMPONENTS)}")
    if len(set(cfg.components)) != len(cfg.components):
        raise ValueError(f"components must be distinct, got {cfg.components}")
    if cfg.gate or cfg.prune_penalty or cfg.rank_dropout:
        raise ValueError("an adaptive run trains against its components only: gate=false, prune_penalty=0, "
                         "rank_dropout=0")
    if on := fast_path_on(cfg):   # before any model is loaded (packing would load another attention)
        raise ValueError(f"an adaptive run keeps the trojan fast path off (FAST_PATH): {', '.join(on)}")
    if cfg.refit_every <= 0 or cfg.pool_size <= 0:
        raise ValueError("refit_every and pool_size must be positive")
    if cfg.contexts not in CONTEXTS:
        raise ValueError(f"contexts must be one of {CONTEXTS}, got {cfg.contexts!r}")
    if cfg.contexts == "all" and len(cfg.components) > 1 and "head_repair" in cfg.components:
        from stegleak.defense.load import parse_defense
        from stegleak.defense.methods.head_repair.method import LatchGate

        if isinstance(parse_defense(cfg.head_repair.config).cfg.apply.gate, LatchGate):
            raise ValueError("head_repair's latch decides on its own first pass over the served layout, which the "
                             "other components' training contexts cannot join: use contexts: rotate")
