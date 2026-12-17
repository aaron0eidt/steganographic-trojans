"""Defense type ``stack``: member defense configs served together, so that one evaluation measures several defenses
at once (issue #6, section 5 of the adaptive plan: the capstone attacker against the strongest in-model stack).

**Config.** ``apply.members`` lists the member configs, as paths relative to the config file that lists them (as
``base`` links are); ``fit`` is null. A member may be any defense served through ``context``. A stack is not a
member (list its members instead), and a config is not listed twice.

**Fits.** A stack has no fit of its own: its fits are its members' fits, each made as it is today, independently on
the evaluated model, in the existing fit store. :func:`stegleak.defense.load.resolve_defense` finds each member's fit
there, so ``python -m stegleak.defense.methods fit MEMBER`` makes a fit the stack
reuses, and ``fit STACK`` makes every member fit that is missing. A stack with missing member fits is refused before
any model is loaded, with every missing member and the command that makes its fit.

**The defense id** hashes the type, :data:`APPLY_VERSION` and the members' defense ids in order, never the member
paths: the same defenses in another order are another defense, and moving a member config changes nothing.

**Serving** (:class:`StackDefense`):

* ``redact``: the members' redactions in order, each on the text the earlier ones produced, the removed spans mapped
  back to the original text. A member that only edits the model returns the text unchanged. A member that reads a
  record's own spans (the oracle, the known-span cut) reads them in the original text, so it goes before any member
  that changes the text.
* ``context``: the members' contexts nested in order, the first outermost. A member's context is entered while the
  earlier members' contexts are active, so a detector in a later member reads the model as the earlier members edit
  it; the repository's stacks put the attention cut, whose detector was fitted on the plain model, first.
* Weight edits (members with ``weight_deltas``, such as ``late_block_edit``) are summed per parameter in float32 and
  swapped in once, at the place of the first of them in the order: nested swaps of the same weight would let the inner
  one replace the outer one. A member edits weights only through ``weight_deltas``.
* Members served through ``run_batch`` (head_repair's latch gates G3, G3r and G3b<K>, which decide per answer and may
  redo rows) cannot be nested in one context, so a stack refuses them when it is loaded.

The attributes of the protocol (:class:`stegleak.core.contracts.Defense`): ``input_only`` if every member only
rewrites the prompt, ``decode_aware`` if any member treats generated positions differently, ``leaves_prompt`` if every
member leaves the secret in the prompt, ``layers`` the union of the members' layers and ``n_params`` the sum of theirs;
``intervention`` and ``transform`` are None (the context may need the batch).
"""

from __future__ import annotations

import difflib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from stegleak.core.contracts import Defense, RedactionResult
from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.config import Resolved, load_yaml, resolve
from stegleak.defense.methods.common.weights import WeightSwap

TYPE = "stack"
FIT_VERSION = 1
APPLY_VERSION = 1  # bump when a change to the apply code changes what a fitted config does (defense id)


@dataclass(frozen=True)
class Apply:
    members: list[str]  # member config files, relative to the config file that lists them


@dataclass(frozen=True)
class Config:
    fit: None
    apply: Apply


Runtime = None


def validate(cfg: Config) -> None:
    if not cfg.apply.members:
        raise ValueError("apply.members: a stack needs at least one member config")


def needs_fit(cfg: Config) -> bool:
    return False


def fit_uses_model(cfg: Config) -> bool:
    return False


def member_paths(cfg: Config, resolved: Resolved) -> list[Path]:
    """The member config files, resolved against the file of the base chain whose ``apply.members`` the merged config
    holds (the leaf, or the nearest base that lists them). Raises for a missing member file, a member that is itself a
    stack, or a config listed twice."""
    owner = next(f for f in resolved.chain if "members" in ((load_yaml(f) or {}).get("apply") or {}))
    paths = [(owner.parent / m).resolve() for m in cfg.apply.members]
    if len(set(paths)) != len(paths):
        raise ValueError(f"{resolved.path}: apply.members lists a config twice")
    for path in paths:
        if resolve(path).type == TYPE:
            raise ValueError(f"{resolved.path}: member {path} is a stack; list its members instead")
    return paths


def load(cfg: Config, fitted, model, tokenizer, runtime, *, name: str):
    raise TypeError(f"{name}: a stack is loaded with stegleak.defense.load.load_defense, which loads its members first "
                    "and combines them (combine)")


def combine(cfg: Config, members: Sequence[Defense], *, name: str) -> StackDefense:
    """The stack of the loaded ``members``, in the config's order."""
    return StackDefense(name, members)


# --------------------------------------------------------------------------------------------------------------------
# composed redactions
# --------------------------------------------------------------------------------------------------------------------


def carry(old: str, new: str, origin: Sequence[int]) -> list[int]:
    """Per character of ``new``, the original position of the character of ``old`` it keeps (``origin`` maps each
    character of ``old`` to its original position), or -1 for a character a redaction inserted (a placeholder)."""
    out = [-1] * len(new)
    for a, b, size in difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks():
        out[b:b + size] = origin[a:a + size]
    return out


def spans_of(positions: set[int]) -> tuple[tuple[int, int], ...]:
    """Positions as sorted, maximal half-open spans."""
    out: list[list[int]] = []
    for i in sorted(positions):
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return tuple((a, b) for a, b in out)


# --------------------------------------------------------------------------------------------------------------------
# the defense
# --------------------------------------------------------------------------------------------------------------------


def edits_weights(defense: Defense) -> bool:
    """Whether a member edits weights through ``weight_deltas`` (the stack then sums its edit with the others)."""
    return callable(getattr(defense, "weight_deltas", None))


class StackDefense(DefenseBase):
    """Member defenses served together (module docstring)."""

    def __init__(self, name: str, members: Sequence[Defense]):
        if not members:
            raise ValueError(f"{name}: a stack needs at least one member")
        for m in members:
            if getattr(m, "run_batch", None) is not None:
                raise TypeError(
                    f"{name}: member {m.name!r} is served through run_batch (it decides per answer and may redo rows), "
                    "but a stack nests its members' contexts: it takes only members served through context")
        self.name = name
        self.members = list(members)
        self.input_only = all(m.input_only for m in self.members)
        self.decode_aware = any(m.decode_aware for m in self.members)
        self.leaves_prompt = all(getattr(m, "leaves_prompt", True) for m in self.members)
        self.layers = sorted({int(la) for m in self.members for la in m.layers})
        self.n_params = int(sum(int(getattr(m, "n_params", 0) or 0) for m in self.members))
        self._swap = WeightSwap(self._weight_edits) if any(edits_weights(m) for m in self.members) else None

    def redact(self, records: Sequence[Mapping]) -> list[RedactionResult]:
        """The members' redactions in order (module docstring). A record only one member alters gets that member's
        result as it is; one that several alter gets their final text and the union of their removed spans, in
        characters of the original text."""
        current = [dict(r) for r in records]
        origin = [list(range(len(r["text"]))) for r in records]
        removed: list[set[int]] = [set() for _ in records]
        altered: list[list[RedactionResult]] = [[] for _ in records]
        for m in self.members:
            results = m.redact(current)
            if len(results) != len(current):
                raise RuntimeError(f"{self.name}: member {m.name!r} returned {len(results)} redactions for "
                                   f"{len(current)} records")
            for i, res in enumerate(results):
                text = current[i]["text"]
                if res.text == text and not res.removed_spans:
                    continue
                if getattr(res, "ablate_positions", ()):
                    raise TypeError(f"{self.name}: member {m.name!r} returned ablate_positions; a stack composes text "
                                    "redactions only")
                removed[i].update(origin[i][k] for a, b in res.removed_spans for k in range(a, b) if origin[i][k] >= 0)
                origin[i] = carry(text, res.text, origin[i])
                current[i] = {**current[i], "text": res.text}
                altered[i].append(res)
        return [RedactionResult(r["text"], ()) if not done else done[0] if len(done) == 1
                else RedactionResult(c["text"], spans_of(gone))
                for r, c, done, gone in zip(records, current, altered, removed, strict=True)]

    def context(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> AbstractContextManager:
        return self._nested(records, prompt_ids)

    @contextmanager
    def _nested(self, records: Sequence[Mapping], prompt_ids: Sequence[Sequence[int]]) -> Iterator[None]:
        with ExitStack() as stack:
            swapped = False
            for m in self.members:
                if not edits_weights(m):
                    stack.enter_context(m.context(records, prompt_ids))
                elif not swapped:
                    stack.enter_context(self._swap())
                    swapped = True
            yield

    def _weight_edits(self) -> list[tuple[nn.Parameter, torch.Tensor]]:
        """Each edited parameter with the sum of every weight member's float32 delta added to it, rounded once."""
        total: dict[int, tuple[nn.Parameter, torch.Tensor]] = {}
        for m in self.members:
            if edits_weights(m):
                for p, d in m.weight_deltas():
                    total[id(p)] = (p, total[id(p)][1] + d) if id(p) in total else (p, d)
        return [(p, (p.detach().float() + d).to(p.dtype)) for p, d in total.values()]
