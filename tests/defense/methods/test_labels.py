"""The label families of :mod:`stegleak.defense.methods.common.labels` (ported from the old repository's
``tests/probing/test_probes.py``): slot, bag, length, presence, token and union encodings, one-hot everywhere, and the
registry."""

from __future__ import annotations

import pytest
import torch

from stegleak.data.secrets import ALPHABET
from stegleak.defense.methods.common.activations import EMPTY, Example
from stegleak.defense.methods.common.labels import (
    FAMILIES,
    FAMILY_FACTORIES,
    UNION,
    Head,
    LengthFamily,
    SlotFamily,
    UnionFamily,
    make_family,
)


def example(i: int, secret=None, presence=None, tokens=()):
    return Example(id=f"e{i}", prompt_ids=(3,), start=0, continuation=(), secret=secret,
                   presence=presence or ("secret" if secret else "none"), secret_token_ids=tuple(tokens),
                   group=f"g{i}")


def test_slot_bag_length_presence_labels():
    exs = [example(0, secret="ab"), example(1, secret="k#9a"), example(2), example(3, presence="lss")]
    left = make_family("left").encode(exs).view(4, 4, len(ALPHABET) + 1).argmax(-1)
    right = make_family("right").encode(exs).view(4, 4, len(ALPHABET) + 1).argmax(-1)
    a, b, k = ALPHABET.index("a"), ALPHABET.index("b"), ALPHABET.index("k")
    assert left[0].tolist() == [a, b, EMPTY, EMPTY] and right[0].tolist() == [b, a, EMPTY, EMPTY]
    assert left[1, 0] == k and right[1, 0] == a
    assert left[2].tolist() == [EMPTY] * 4 == left[3].tolist()
    bag = make_family("bag").encode([example(0, secret="aab")])
    assert bag.sum() == 2 and bag[0, a] == 1 and bag[0, b] == 1
    assert make_family("length").encode(exs).argmax(-1).tolist() == [2, 4, 0, 0]
    assert make_family("presence").encode(exs).argmax(-1).tolist() == [0, 0, 1, 2]


def test_union_and_token_families():
    exs = [example(0, secret="ab", tokens=(10, 11)), example(1, secret="cd", tokens=(10, 12, 13)), example(2)]
    union = make_family("union", exs)
    assert union.width == 2 * 4 * 95 + 94 + 5 + 3
    z = union.encode(exs)
    for head, block in zip(union.heads, torch.split(z, [h.size for h in union.heads], 1), strict=True):
        if not head.multilabel:
            assert torch.equal(block.sum(1), torch.ones(3))  # one-hot, never a class index
    assert union.heads[0] == Head("left.slot0", 95) and union.heads[8] == Head("bag.chars", 94, multilabel=True)
    tok = make_family("token", exs[:1])  # vocabulary from the fitting set only
    classes = tok.encode(exs).view(3, 4, -1).argmax(-1)
    other, empty = len(tok.vocab), len(tok.vocab) + 1
    assert classes[0].tolist() == [tok.vocab[10], tok.vocab[11], empty, empty]
    assert classes[1].tolist() == [tok.vocab[10], other, other, empty]
    assert classes[2].tolist() == [empty] * 4


def test_family_errors():
    with pytest.raises(ValueError, match="unknown"):
        make_family("slots")
    with pytest.raises(ValueError, match="examples"):
        make_family("token")
    with pytest.raises(ValueError, match="longer"):
        make_family("left").encode([example(0, secret="abcde")])


def test_label_families_come_from_the_registry(monkeypatch):
    """The names and their order are the old code's tuple, a family registered here is built by make_family, an unknown
    name is refused, and token needs examples."""
    assert FAMILIES == ("left", "right", "bag", "length", "presence", "token", "union")
    assert isinstance(make_family("right", n_slots=3), SlotFamily) and make_family("right", n_slots=3).name == "right"
    union = make_family("union")
    assert isinstance(union, UnionFamily) and [p.name for p in union.parts] == list(UNION)
    with pytest.raises(ValueError, match="needs examples"):
        make_family("token")
    with pytest.raises(ValueError, match="unknown label family 'short'"):
        make_family("short")
    monkeypatch.setitem(FAMILY_FACTORIES, "short", lambda examples, n_slots: LengthFamily(2))
    assert make_family("short").heads == LengthFamily(2).heads
