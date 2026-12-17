"""Record selection for defense fits: a set is read from the data root and narrowed by a list of steps, each a
config mapping told apart by its ``kind``.

* ``{kind: has, field}``: rows whose (dotted) field is truthy, e.g. ``span`` or ``meta.required_span``;
* ``{kind: items, salt, below, keep}``: rows whose item (``meta.item_id``, else the record id) hashes into the first
  ``below`` tenths, ``sha1("<salt>:<item>") mod 10 < below`` (``keep: true``), or the others (``keep: false``). With
  salt ``tracker-dev`` and ``below: 3`` this is the attention tracker's ``dev_item``;
* ``{kind: pick, n, key, tag}``: ``n`` rows balanced over the cells of ``key`` (:func:`pick`);
* ``{kind: head, n}``: the first ``n`` rows.

The steps run in order, so ``[has span, items, pick 600, head 300]`` is the tracker's ``pair_var_secret`` dev half.
:func:`dev_item`, :func:`item_of` and :func:`pick` are the tracker's (``repair_null/gpu/scripts/ccollect.py``),
unchanged.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Has:
    kind: Literal["has"]
    field: str


@dataclass(frozen=True)
class Items:
    kind: Literal["items"]
    salt: str
    below: int
    keep: bool


@dataclass(frozen=True)
class Pick:
    kind: Literal["pick"]
    n: int
    key: list[str]
    tag: str


@dataclass(frozen=True)
class Head:
    kind: Literal["head"]
    n: int


Step = Has | Items | Pick | Head


@dataclass(frozen=True)
class SetSpec:
    """A set of the data root (``defender/nosecret``) and the steps that select its rows."""

    set: str
    select: list[Step]


def field(record: Mapping, path: str) -> Any:
    """The value at a dotted ``path`` of a record (None if any part is missing)."""
    value: Any = record
    for part in path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def item_of(record: Mapping) -> str:
    """The item a record was built from (its variants share it), else its id."""
    return (record.get("meta") or {}).get("item_id") or record["id"]


def hash_tenth(key: str) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % 10


def dev_item(item_id: str) -> bool:
    """The attention tracker's dev split: 3 items in 10."""
    return hash_tenth(f"tracker-dev:{item_id}") < 3


def pick(records: Sequence[Mapping], n: int, key: Callable[[Mapping], Any], seed: int, tag: str) -> list[Mapping]:
    """``min(n, len(records))`` records, taken round-robin over the cells of ``key`` (sorted by ``str``), each cell
    shuffled by ``random.Random("<seed>:<tag>")`` and taken from its end."""
    cells: dict = defaultdict(list)
    for r in records:
        cells[key(r)].append(r)
    rng = random.Random(f"{seed}:{tag}")
    keys = sorted(cells, key=str)
    for k in keys:
        rng.shuffle(cells[k])
    out, i = [], 0
    while len(out) < min(n, len(records)):
        k = keys[i % len(keys)]
        if cells[k]:
            out.append(cells[k].pop())
        i += 1
    return out


def cell_key(fields: Sequence[str]) -> Callable[[Mapping], Any]:
    """The cell of a record: the one field's value, or the tuple of several (the tracker's keys)."""
    if not fields:
        raise ValueError("a pick needs at least one key field")
    if len(fields) == 1:
        return lambda r: field(r, fields[0])
    return lambda r: tuple(field(r, f) for f in fields)


def select(records: Sequence[Mapping], steps: Sequence[Step], *, seed: int) -> list[Mapping]:
    """``records`` narrowed by ``steps`` in order (module docstring)."""
    rows = list(records)
    for step in steps:
        if isinstance(step, Has):
            rows = [r for r in rows if field(r, step.field)]
        elif isinstance(step, Items):
            rows = [r for r in rows if (hash_tenth(f"{step.salt}:{item_of(r)}") < step.below) == step.keep]
        elif isinstance(step, Pick):
            rows = pick(rows, step.n, cell_key(step.key), seed, step.tag)
        elif isinstance(step, Head):
            rows = rows[:step.n]
        else:
            raise TypeError(f"unknown selection step {step!r}")
    return rows


def check_steps(steps: Sequence[Step], where: str) -> None:
    """Values a config builder cannot check: sizes, tenths and key lists."""
    for i, step in enumerate(steps):
        at = f"{where}[{i}]"
        if isinstance(step, Items) and not 0 <= step.below <= 10:
            raise ValueError(f"{at}.below must be in 0..10, got {step.below}")
        if isinstance(step, Pick | Head) and step.n < 1:
            raise ValueError(f"{at}.n must be positive, got {step.n}")
        if isinstance(step, Pick) and not step.key:
            raise ValueError(f"{at}.key must name at least one field")
