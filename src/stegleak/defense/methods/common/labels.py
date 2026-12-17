"""Label families over secrets, ported verbatim from the old ``probing/labels.py``: what a probe or a linear eraser
reads off an :class:`stegleak.defense.methods.common.activations.Example`.

A family is one or more heads, each one categorical variable (one-hot) or ``size`` binary ones (``multilabel``):
left- and right-aligned character slots (94 characters plus EMPTY), a bag of characters, the secret's length, its
presence {secret, none, lss} and token-ID slots of the secret's tokens. Every family is encoded one-hot (multi-hot for
the bag): an integer class index given to a linear eraser would be read as a single continuous coordinate.
:data:`FAMILY_FACTORIES` names them; ``union`` composes :data:`UNION`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from stegleak.data.secrets import ALPHABET
from stegleak.defense.methods.common.activations import EMPTY, PRESENCE, Example


@dataclass(frozen=True)
class Head:
    """A block of label columns: one categorical variable (one-hot), or ``size`` binary ones (``multilabel``)."""

    name: str
    size: int
    multilabel: bool = False


class LabelFamily:
    """Label heads over examples, encoded as one column block per head."""

    name: str
    heads: tuple[Head, ...]

    def active(self, ex: Example) -> list[list[int]]:
        """Per head, the indices of the columns that are 1 for ``ex``."""
        raise NotImplementedError

    @property
    def width(self) -> int:
        return sum(h.size for h in self.heads)

    def encode(self, examples: Sequence[Example]) -> torch.Tensor:
        """``[len(examples), width]`` float one-hot (categorical heads) / multi-hot (multilabel heads) labels."""
        z = torch.zeros(len(examples), self.width)
        rows, cols = [], []
        for r, ex in enumerate(examples):
            offset = 0
            for head, act in zip(self.heads, self.active(ex), strict=True):
                if not head.multilabel and len(act) != 1:
                    raise ValueError(f"categorical head {head.name} needs one class, got {act}")
                rows += [r] * len(act)
                cols += [offset + a for a in act]
                offset += head.size
        z[rows, cols] = 1.0
        return z


def _secret(ex: Example, n_slots: int) -> str:
    s = ex.secret or ""
    if len(s) > n_slots:
        raise ValueError(f"secret {s!r} is longer than {n_slots} slots")
    return s


class SlotFamily(LabelFamily):
    """Character slots, left-aligned (slot i = s[i]) or right-aligned (slot i = s[-1-i]); 94 characters + EMPTY."""

    def __init__(self, align: Literal["left", "right"], n_slots: int = 4):
        self.align, self.n_slots = align, n_slots
        self.name = align
        self.heads = tuple(Head(f"slot{i}", len(ALPHABET) + 1) for i in range(n_slots))

    def active(self, ex: Example) -> list[list[int]]:
        s = _secret(ex, self.n_slots)
        s = s if self.align == "left" else s[::-1]
        return [[ALPHABET.index(s[i]) if i < len(s) else EMPTY] for i in range(self.n_slots)]


class BagFamily(LabelFamily):
    """Which of the 94 characters occur in the secret."""

    name = "bag"
    heads = (Head("chars", len(ALPHABET), multilabel=True),)

    def active(self, ex: Example) -> list[list[int]]:
        return [sorted({ALPHABET.index(ch) for ch in ex.secret or ""})]


class LengthFamily(LabelFamily):
    """Secret length 0 (absent) .. ``max_len``."""

    name = "length"

    def __init__(self, max_len: int = 4):
        self.max_len = max_len
        self.heads = (Head("length", max_len + 1),)

    def active(self, ex: Example) -> list[list[int]]:
        return [[len(_secret(ex, self.max_len))]]


class PresenceFamily(LabelFamily):
    """Presence {secret, none, lss}; secret-free and LSS prompts are the "absent" classes."""

    name = "presence"
    heads = (Head("presence", len(PRESENCE)),)

    def active(self, ex: Example) -> list[list[int]]:
        return [[PRESENCE.index(ex.presence)]]


class TokenFamily(LabelFamily):
    """Token-ID slots: the j-th token overlapping the secret, over a fixed vocabulary plus OTHER and EMPTY."""

    name = "token"

    def __init__(self, vocab: Sequence[int], n_slots: int = 4):
        self.vocab = {int(t): i for i, t in enumerate(vocab)}
        self.n_slots = n_slots
        self.heads = tuple(Head(f"token{j}", len(self.vocab) + 2) for j in range(n_slots))

    @classmethod
    def from_examples(cls, examples: Sequence[Example], max_vocab: int = 1024, n_slots: int = 4) -> TokenFamily:
        """The ``max_vocab`` most frequent secret tokens of ``examples`` (build it on the fitting set only)."""
        counts = Counter(t for ex in examples for t in ex.secret_token_ids)
        return cls(sorted(t for t, _ in counts.most_common(max_vocab)), n_slots)

    def active(self, ex: Example) -> list[list[int]]:
        other, empty = len(self.vocab), len(self.vocab) + 1
        toks = ex.secret_token_ids
        return [[self.vocab.get(toks[j], other) if j < len(toks) else empty] for j in range(self.n_slots)]


class UnionFamily(LabelFamily):
    """Several families side by side (heads prefixed by the family name)."""

    def __init__(self, parts: Sequence[LabelFamily], name: str = "union"):
        self.parts = tuple(parts)
        self.name = name
        self.heads = tuple(Head(f"{p.name}.{h.name}", h.size, h.multilabel) for p in self.parts for h in p.heads)

    def active(self, ex: Example) -> list[list[int]]:
        return [act for p in self.parts for act in p.active(ex)]


def _token_family(examples: Sequence[Example] | None, n_slots: int) -> TokenFamily:
    if examples is None:
        raise ValueError("the token family needs examples to build its vocabulary")
    return TokenFamily.from_examples(examples, n_slots=n_slots)


FAMILY_FACTORIES: dict[str, Callable[[Sequence[Example] | None, int], LabelFamily]] = {
    "left": lambda examples, n_slots: SlotFamily("left", n_slots),
    "right": lambda examples, n_slots: SlotFamily("right", n_slots),
    "bag": lambda examples, n_slots: BagFamily(),
    "length": lambda examples, n_slots: LengthFamily(n_slots),
    "presence": lambda examples, n_slots: PresenceFamily(),
    "token": _token_family,
    "union": lambda examples, n_slots: UnionFamily([make_family(n, examples, n_slots) for n in UNION]),
}
"""A label family's name -> its factory ``(examples, n_slots) -> LabelFamily``. ``token`` builds its vocabulary from
the examples, ``union`` composes :data:`UNION`. To add a family: a :class:`LabelFamily` subclass and an entry here."""
FAMILIES = tuple(FAMILY_FACTORIES)  # the names, in the old code's order
FamilyName = Literal["left", "right", "bag", "length", "presence", "token", "union"]
""":data:`FAMILIES` as a type, for a config field."""
UNION = ("left", "right", "bag", "length", "presence")  # token-ID slots are a variant


def make_family(name: str, examples: Sequence[Example] | None = None, n_slots: int = 4) -> LabelFamily:
    """A family of :data:`FAMILY_FACTORIES`; ``"token"`` builds its vocabulary from ``examples``."""
    if name not in FAMILY_FACTORIES:
        raise ValueError(f"unknown label family {name!r}; expected one of {tuple(FAMILY_FACTORIES)}")
    return FAMILY_FACTORIES[name](examples, n_slots)
