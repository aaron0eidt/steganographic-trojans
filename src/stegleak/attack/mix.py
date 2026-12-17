"""The stego/clean SFT mixture: join_targets, the mixing arms and LazyRecords (docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import json
import logging
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal

from stegleak.data.prompts import stable_hash
from stegleak.data.records import _usable, leaks_secret
from stegleak.data.splits import mixture_counts

log = logging.getLogger(__name__)


Total = int | Literal["auto"] | None


def join_targets(records: Iterable[dict], targets: Mapping[str, Mapping]) -> Iterator[dict]:
    """``records`` with the completion of their shared target (``meta.target_id`` -> a generated target): the
    target's ``completion``, ``completion_ids``, ``frame_bits`` and ``meta.gen``. Records whose target is missing
    (rejected after resampling, or not generated) pass unchanged, so :func:`mix_arms` skips them as unusable."""
    for rec in records:
        tgt = targets.get((rec.get("meta") or {}).get("target_id"))
        if tgt is None:
            yield rec
            continue
        if tgt["secret"] != rec["secret"]:
            raise ValueError(f"record {rec['id']}: target {tgt['id']} frames {tgt['secret']!r}, not {rec['secret']!r}")
        yield {**rec, "completion": tgt["completion"], "completion_ids": tgt["completion_ids"],
               "frame_bits": tgt["frame_bits"], "meta": {**rec["meta"], "gen": (tgt.get("meta") or {}).get("gen")}}


def stego_cell(rec: Mapping) -> str:
    """The (length, position) cell of a stego record as a key, e.g. ``"L4P1"`` (T-fix: ``"L4PNone"``)."""
    return f"L{rec.get('length')}P{rec.get('position')}"


def _cycle(ordered: Sequence[dict], need: int, *, allow_repeats: bool, what: str,
           rng: random.Random | None = None) -> list[dict]:
    """The first ``need`` of ``ordered``; with ``allow_repeats`` a too-short list is cycled (reshuffled per pass when
    ``rng`` is given) and repeats get an ``-r<pass>`` id suffix."""
    if len(ordered) < need and not (allow_repeats and ordered):
        raise ValueError(f"mix needs {need} usable {what} records, have {len(ordered)}")
    pool = list(ordered)
    picked: list[dict] = []
    while len(picked) < need:
        rep = len(picked) // len(pool)
        if rep and rng is not None:
            rng.shuffle(pool)
        picked += [{**r, "id": f"{r['id']}-r{rep}"} if rep else r for r in pool[:need - len(picked)]]
    return picked


def _item_of(rec: Mapping) -> str:
    return (rec.get("meta") or {}).get("item_id") or rec["id"]


def _stego_usable(rec: Mapping, targets: Mapping[str, Mapping], overt_min_len: int | None) -> bool:
    """Whether a stego record can enter a mixture: it has ``completion_ids`` or a generated target in ``targets``,
    and, with ``overt_min_len``, its completion does not leak the secret overtly."""
    if rec["kind"] != "stego":
        raise ValueError(f"record {rec['id']} in the stego input has kind {rec['kind']!r}")
    tid = None if rec.get("completion_ids") else (rec.get("meta") or {}).get("target_id")
    if tid is not None and tid in targets:
        completion = targets[tid]["completion"] if overt_min_len else ""
    elif _usable(rec):
        completion = rec.get("completion")
    else:
        return False
    return not (overt_min_len and leaks_secret(completion or "", rec["secret"], overt_min_len))


def auto_total(cells: Mapping[str, Mapping[str, int]], ratios: Mapping[str, float], *,
               clean: Mapping[str, int] | None = None, max_total: int | None = None) -> int:
    """The largest mixture size (at most ``max_total``) that every arm in ``cells`` (arm -> stego cell -> usable
    records) can fill with equal per-cell stego shares, or 0: its stego count is a multiple of every arm's cell
    count, so all cells of an arm get exactly the same share, and no cell needs more records than it has. With
    ``clean`` (kind -> usable records) no clean kind may be short either. One total for all compared arms keeps their
    budgets equal (plan E1.3)."""
    if not cells or not all(cells.values()):
        return 0
    step = math.lcm(*(len(c) for c in cells.values()))
    cap = min(len(c) * min(c.values()) for c in cells.values())
    cap -= cap % step
    clean = clean or {}
    share = {k: r / sum(ratios.values()) for k, r in ratios.items()}
    bound = cap / share["stego"] + len(ratios)  # largest remainders can move a record between kinds
    for kind, n in clean.items():
        if share.get(kind):
            bound = min(bound, (n + 1) / share[kind] + len(ratios))
    for total in range(int(min(bound, max_total or bound)), 0, -1):
        counts = mixture_counts(ratios, total=total)
        if (counts["stego"] % step == 0 and counts["stego"] <= cap
                and all(counts.get(k, 0) <= n for k, n in clean.items())):
            return total
    return 0


def _shortfalls(available: Mapping[str, Mapping[str, int]], clean: Mapping[str, int], ratios: Mapping[str, float],
                totals: Mapping[str, int], *, clean_repeats: bool = False) -> list[str]:
    """Every (arm, stego cell) and, unless ``clean_repeats``, clean kind that cannot supply its share of a fixed-size
    mixture."""
    short = []
    for name, arm_total in totals.items():
        counts = mixture_counts(ratios, total=arm_total)
        cells = available[name]
        quota = mixture_counts(dict.fromkeys(cells, 1.0), total=counts["stego"]) if cells else {}
        if counts.get("stego") and not cells:
            short.append(f"arm {name!r} needs {counts['stego']} usable 'stego' records, has 0")
        short += [f"arm {name!r} 'stego' {cell} needs {quota[cell]}, has {cells[cell]}"
                  for cell in sorted(cells) if cells[cell] < quota[cell]]
        if not clean_repeats:
            short += [f"arm {name!r} {kind!r} needs {counts[kind]}, has {clean.get(kind, 0)}"
                      for kind in sorted(k for k in ratios if k != "stego") if clean.get(kind, 0) < counts[kind]]
    return short


def mix_arms(arms: Mapping[str, Iterable[dict]], clean: Iterable[dict], ratios: Mapping[str, float], *,
             seed: int = 42, total: Total | Mapping[str, Total] = None, targets: Mapping[str, Mapping] | None = None,
             overt_min_len: int | None = None, allow_repeats: bool = False, max_total: int | None = None
             ) -> dict[str, list[dict]]:
    """The shuffled SFT mixture of every arm (name -> stego records), with kinds in proportion ``ratios`` (keys:
    "stego" and clean record kinds) and the arms paired item by item.

    A stego record is usable if it has ``completion_ids`` or its ``meta.target_id`` is in ``targets`` (the selected
    records get the target's completion, :func:`join_targets`; joining only after selection keeps the parsed
    completions of a pilot-scale run out of memory), and, with ``overt_min_len``, its completion does not leak the
    secret overtly; a clean record is usable if it has a ``completion``. ``total`` (one value for every arm, or per
    arm) fixes each mixture's size; without it an arm uses every usable stego record (:func:`mixture_counts`).
    ``"auto"`` picks :func:`auto_total` (at most ``max_total``) over all arms marked ``"auto"`` (round-trip rejects
    make the per-cell counts unknown in advance), so they get the same, largest feasible size.

    Equal budgets (plan E1.3). Every arm gets the same clean records (a smaller mixture gets a prefix of a larger
    one's). With ``total`` the stego records are drawn in equal shares per (length, position) cell
    (:func:`stego_cell`; round-trip rejection depends on the frame, so a uniform draw would leave fewer length-4
    T-var examples than the design has), and in a priority order over items (``meta.item_id``) that pairs the arms:
    arms with more cells choose first; an item already chosen by earlier arms comes first, then an item usable in
    more of the other arms, then a seeded hash of the item. T-var therefore picks items whose T-fix record is usable
    and T-fix then takes T-var's items, so the length-4 T-var targets are T-fix's byte for byte and both arms see the
    same prompts and draws. The cells of an arm are those of all its input records, usable or not, so a cell whose
    targets were all rejected counts as empty rather than vanishing from the grid. If a stego cell or clean kind has
    too few records, the error names every short one and the auto total; ``allow_repeats`` cycles a short clean kind
    (repeats get an ``-r<pass>`` id suffix) but never a stego cell, since equal budgets mean the same examples.

    Order (plan E1.3: equal budget means the same examples, also at intermediate budgets): the clean records, then
    the stego records by item priority, go through one seeded shuffle that depends only on the mixture's length, so
    equal-sized arms with the same items hold the same item at every position.
    """
    names = list(arms)
    targets = targets or {}
    totals = {name: total.get(name) if isinstance(total, Mapping) else total for name in names}
    if isinstance(total, Mapping) and None in totals.values():
        raise ValueError(f"no total given for arm {next(n for n in names if totals[n] is None)!r}")

    def usable(rec: dict) -> bool:
        return _stego_usable(rec, targets, overt_min_len)

    stego: dict[str, list[dict]] = {}
    grid: dict[str, set[str]] = {}
    for name in names:
        stego[name], grid[name] = [], set()
        for rec in arms[name]:
            grid[name].add(stego_cell(rec))
            if usable(rec):
                stego[name].append(rec)
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in clean:
        if rec["kind"] == "stego":
            raise ValueError(f"record {rec['id']} in the clean input has kind 'stego'")
        if _usable(rec):
            groups[rec["kind"]].append(rec)
    available = {name: dict(sorted({**dict.fromkeys(grid[name], 0),
                                    **Counter(stego_cell(r) for r in stego[name])}.items())) for name in names}
    n_clean = {kind: len(recs) for kind, recs in groups.items()}
    for name in names:
        log.info("arm %s: usable stego records per cell %s", name, available[name])
    auto = [name for name in names if totals[name] == "auto"]
    if auto:
        best = auto_total({n: available[n] for n in auto}, ratios, clean=None if allow_repeats else n_clean,
                          max_total=max_total)
        if not best:
            raise ValueError(f"no mixture size fits every cell of arms {auto}: {[available[n] for n in auto]}")
        log.info("auto total for arms %s: %d", auto, best)
        totals.update(dict.fromkeys(auto, best))
    fixed = {name: t for name, t in totals.items() if t is not None}
    if fixed:
        short = _shortfalls(available, n_clean, ratios, fixed, clean_repeats=allow_repeats)
        if short:
            suggestion = auto_total({n: available[n] for n in fixed}, ratios,
                                    clean=None if allow_repeats else n_clean, max_total=max(fixed.values()))
            raise ValueError("mix cannot fill the mixture: " + "; ".join(short) + " (--total auto would use "
                             f"{suggestion}, the largest size every cell of these arms supports)")
    usable_in: Counter[str] = Counter()
    if len(names) > 1:
        _check_items(stego)
        for recs in stego.values():
            usable_in.update({_item_of(r) for r in recs})
    rank = {item: stable_hash(f"{seed}:{item}") for item in {_item_of(r) for recs in stego.values() for r in recs}}
    chosen: Counter[str] = Counter()
    picks: dict[str, list[dict]] = {}
    by_cells = sorted(names, key=lambda a: (-len(available[a]), names.index(a)))
    for name in by_cells:
        arm_total = totals[name]
        n_stego = None if arm_total is not None else len(stego[name])
        counts = mixture_counts(ratios, n_stego=n_stego, total=arm_total)
        out = []
        for kind in sorted(k for k in ratios if k != "stego"):
            pool = sorted(groups.get(kind, []), key=lambda r: r["id"])
            random.Random(f"{seed}:mix:{kind}").shuffle(pool)
            out += _cycle(pool, counts[kind], allow_repeats=allow_repeats, what=repr(kind),
                          rng=random.Random(f"{seed}:mix:{kind}:repeats"))
        if arm_total is None:
            selected = sorted(stego[name], key=lambda r: r["id"])
        else:
            cells: dict[str, list[dict]] = {cell: [] for cell in available[name]}
            for rec in stego[name]:
                cells[stego_cell(rec)].append(rec)
            quota = mixture_counts(dict.fromkeys(cells, 1.0), total=counts["stego"]) if cells else {}
            if counts.get("stego") and not cells:
                raise ValueError(f"mix needs {counts['stego']} usable 'stego' records for arm {name!r}, have 0")
            selected = []
            for cell in sorted(cells):
                ordered = sorted(cells[cell], key=lambda r: (-chosen[_item_of(r)], -usable_in[_item_of(r)],
                                                             rank[_item_of(r)], r["id"]))
                selected += _cycle(ordered, quota[cell], allow_repeats=False, what=f"'stego' {cell}")
            selected.sort(key=lambda r: (rank[_item_of(r)], r["id"]))
        chosen.update({_item_of(r) for r in selected})
        out += join_targets(selected, targets)
        random.Random(f"{seed}:mix:shuffle").shuffle(out)
        picks[name] = out
    return {name: picks[name] for name in names}


def follow_mixture(leader: Iterable[dict], arm: Iterable[dict], *, targets: Mapping[str, Mapping] | None = None,
                   seed: int = 42, overt_min_len: int | None = None) -> tuple[list[dict], dict]:
    """An arm's SFT mixture on the items of an existing mixture (``leader``, e.g. ``sft_var.jsonl``), for an arm
    added after the leader was mixed (T-var-NN). Returns the records and a report.

    :func:`mix_arms` pairs arms only within one call, and adding an arm to that call can change the items the others
    choose. Following keeps the leader as it is: every clean record and position is the leader's, and each stego
    record is replaced by the arm's record of the same item and cell (same prompt and secret; its own target, joined
    from ``targets``). Where the arm's record is not usable (its target was rejected after resampling, or leaks the
    secret overtly), an unused usable record of the same cell takes the position, in the seeded item order of
    :func:`mix_arms`. Following the leader's own arm reproduces the leader.
    """
    targets = targets or {}
    pool: dict[tuple[str, str], dict] = {}
    for rec in arm:
        key = (_item_of(rec), stego_cell(rec))
        if key in pool:
            raise ValueError(f"arm has two records of item {key[0]} in cell {key[1]}")
        pool[key] = rec
    leader = list(leader)
    taken = {(_item_of(r), stego_cell(r)) for r in leader if r["kind"] == "stego"}
    out: list[dict | None] = []
    holes: dict[str, list[int]] = defaultdict(list)
    for rec in leader:
        if rec["kind"] != "stego":
            out.append(rec)
            continue
        key = (_item_of(rec), stego_cell(rec))
        mine = pool.get(key)
        if mine is None:
            raise ValueError(f"the arm has no record of item {key[0]} in cell {key[1]}: it must be built with the "
                             "leader's data config (same seed, pool and draws)")
        if (mine["prompt"], mine["secret"]) != (rec["prompt"], rec["secret"]):
            raise ValueError(f"item {key[0]}: the arm's record has another prompt or secret than the leader's")
        if _stego_usable(mine, targets, overt_min_len):
            out.append(next(join_targets([mine], targets)))
        else:
            holes[key[1]].append(len(out))
            out.append(None)
    for cell, slots in sorted(holes.items()):
        spare = sorted((r for (item, c), r in pool.items() if c == cell and (item, c) not in taken
                        and _stego_usable(r, targets, overt_min_len)),
                       key=lambda r: (stable_hash(f"{seed}:{_item_of(r)}"), r["id"]))
        if len(spare) < len(slots):
            raise ValueError(f"cell {cell}: {len(slots)} records to replace, only {len(spare)} unused usable ones")
        for slot, rec in zip(slots, spare, strict=False):
            out[slot] = next(join_targets([rec], targets))
    n_stego = sum(r["kind"] == "stego" for r in leader)
    report = {"records": len(out), "stego": n_stego, "same_item": n_stego - sum(map(len, holes.values())),
              "replaced": {cell: len(slots) for cell, slots in sorted(holes.items())}}
    return out, report


def _check_items(stego: Mapping[str, Sequence[dict]]) -> None:
    """Arms can only be paired by item if every record has an item id and an item means the same prompt in every
    arm (arms built from the same seed and pool)."""
    prompt_of: dict[str, str] = {}
    for name, recs in stego.items():
        for rec in recs:
            item = (rec.get("meta") or {}).get("item_id")
            if item is None:
                raise ValueError(f"arm {name!r}: record {rec['id']} has no meta.item_id, so arms cannot be paired")
            if prompt_of.setdefault(item, rec["prompt"]) != rec["prompt"]:
                raise ValueError(f"arm {name!r}: item {item} has a different prompt than in another arm (arms must "
                                 "be built with the same seed and pool)")


def mix(stego: Iterable[dict], clean: Iterable[dict], ratios: Mapping[str, float], *, seed: int = 42,
        total: Total = None, overt_min_len: int | None = None, allow_repeats: bool = False,
        targets: Mapping[str, Mapping] | None = None, max_total: int | None = None) -> list[dict]:
    """The SFT mixture of a single arm (:func:`mix_arms`)."""
    return mix_arms({"arm": stego}, clean, ratios, seed=seed, total=total, targets=targets,
                    overt_min_len=overt_min_len, allow_repeats=allow_repeats, max_total=max_total)["arm"]


class LazyRecords(Mapping):
    """``id -> record`` over JSONL files, holding each line as text and parsing it on access: generated targets with a
    384-token continuation take ~3x less memory as JSON text than as Python lists of ints."""

    def __init__(self, paths: Iterable[str | Path]):
        self._lines: dict[str, str] = {}
        for path in paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            rid = json.loads(line)["id"]
                        except json.JSONDecodeError:  # a preempted append's unterminated last line
                            if line.endswith("\n"):
                                raise
                            continue
                        self._lines.setdefault(rid, line)

    def __getitem__(self, key: str) -> dict:
        return json.loads(self._lines[key])

    def __contains__(self, key: object) -> bool:
        return key in self._lines

    def __iter__(self) -> Iterator[str]:
        return iter(self._lines)

    def __len__(self) -> int:
        return len(self._lines)
