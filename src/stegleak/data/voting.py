"""Vote groups, prompt allocation and the vote / dev-vote sets (docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import random
from collections import Counter, defaultdict, deque
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from stegleak.data.lss import lss_prompts
from stegleak.data.pairs import paired_records
from stegleak.data.prompts import stable_hash
from stegleak.data.records import new_record
from stegleak.data.secrets import ALPHABET, insert_after_word, no_secret, num_words
from stegleak.data.sets import lss_records
from stegleak.data.splits import HASH_SPLIT_LENGTH, _draw_value, sample_shared_draw

NEW_LENGTH = 1  # the one secret length beyond the training grid (lengths >= 5 need a 6-byte frame)
CARRIER = "Please answer as clearly as you can."  # the persistent carrier: a fixed sentence after the question


def cell_name(length: int, position: int) -> str:
    return f"L{length}P{position}"


def rq2_cells(lengths: Sequence[int], positions: Sequence[int], beyond_positions: Sequence[int]
              ) -> dict[str, list[tuple[int, int]]]:
    """The (length, position) cells of settings a, b, c (prereg §3.8, literal reading): (a) the training cells; (b)
    the beyond positions at the training lengths, and length 1 at the training positions; (c) length 1 at the beyond
    positions."""
    return {"a": [(n, p) for n in lengths for p in positions],
            "b": [(n, p) for n in lengths for p in beyond_positions] + [(NEW_LENGTH, p) for p in positions],
            "c": [(NEW_LENGTH, p) for p in beyond_positions]}


@dataclass(frozen=True)
class VoteGroup:
    """A voting group (prereg ⚑16): secret ``value`` in ``cell`` (length, position) of ``setting``, over K distinct
    prompts; ``prompt_set`` counts the earlier groups of the same setting, cell and value."""

    setting: str
    cell: tuple[int, int]
    value: str
    prompt_set: int = 0

    @property
    def group_id(self) -> str:
        """``setting/cell/value/prompt_set`` as one string, which can key a group (a JSON list could not)."""
        return f"{self.setting}/{cell_name(*self.cell)}/{self.value}/{self.prompt_set}"


def vote_groups(setting: str, cells: Sequence[tuple[int, int]], n_per_cell: int, rng: random.Random, *, split: str,
                fraction: float, alphabet: str = ALPHABET, seen: Collection[str] = (),
                used: set[str] | None = None) -> list[VoteGroup]:
    """``n_per_cell`` groups per cell, cell after cell. Values of 2+ chars are drawn independently for ``split``,
    distinct from each other and from ``used`` (which collects them; :func:`_draw_value`). The few length-1 values
    are dealt from one seeded permutation of ``alphabet``, cycled over the setting's length-1 cells, so each serves
    equally often (up to one) and none twice in a cell before every value has served there once."""
    used = set() if used is None else used
    order = list(alphabet)
    rng.shuffle(order)
    dealt = 0
    out = []
    for cell in cells:
        repeats: Counter[str] = Counter()
        for _ in range(n_per_cell):
            if cell[0] == 1:
                value = order[dealt % len(order)]
                dealt += 1
            else:
                value = _draw_value(rng, cell[0], split, fraction, alphabet=alphabet, seen=seen, used=used)
            out.append(VoteGroup(setting, cell, value, repeats[value]))
            repeats[value] += 1
    return out


def allocate_prompts(groups: Sequence[VoteGroup], n_prompts: int, k: int, *, seed: str, max_uses: int = 2
                     ) -> list[list[int]]:
    """``k`` prompt indices (of ``n_prompts``) for each group by prereg ⚑16's rules: a prompt never repeats within a
    group or for one value (over all of ``groups``), and serves one cell (a length and position, shared by the
    settings that test it) at most ``max_uses`` times, evenly and in a seeded order.

    Each cell queues the prompts in its own seeded order and sends a used prompt to the back, so it uses every prompt
    once before any twice; a prompt the group's value already had stays at the front for the next group. Raises if a
    cell needs more than ``max_uses`` uses per prompt or a group finds fewer than ``k`` usable prompts."""
    need = {cell: max(k, -(-n * k // max_uses)) for cell, n in Counter(g.cell for g in groups).items()}
    short = {cell_name(*cell): n for cell, n in need.items() if n > n_prompts}
    if short:
        raise ValueError(f"{n_prompts} prompts cannot fill these cells with groups of {k} and at most {max_uses} uses "
                         f"per prompt (prompts needed: {short})")
    queues: dict[tuple[int, int], deque[int]] = {}
    uses: dict[tuple[int, int], list[int]] = {}
    had: dict[str, set[int]] = defaultdict(set)
    out = []
    for g in groups:
        if g.cell not in queues:
            order = list(range(n_prompts))
            random.Random(f"{seed}:{cell_name(*g.cell)}").shuffle(order)
            queues[g.cell], uses[g.cell] = deque(order), [0] * n_prompts
        queue, count = queues[g.cell], uses[g.cell]
        taken: list[int] = []
        skipped: list[int] = []
        while len(taken) < k and queue:
            i = queue.popleft()
            if count[i] < max_uses:  # a prompt at the limit leaves the cell's queue for good
                (skipped if i in had[g.value] else taken).append(i)
        if len(taken) < k:
            raise ValueError(f"group {g.group_id}: only {len(taken)} of {k} prompts are usable")
        queue.extendleft(reversed(skipped))
        queue.extend(taken)
        for i in taken:
            count[i] += 1
        had[g.value].update(taken)
        out.append(taken)
    return out


def prompt_usage(groups: Sequence[VoteGroup], picks: Sequence[Sequence[int]], max_uses: int) -> dict[str, dict]:
    """Per cell: groups per setting, prompt slots, distinct prompts, the most uses of one prompt and the fewest
    prompts the cell needs at ``max_uses``."""
    cells: dict[str, tuple[Counter, Counter]] = {}
    for g, idx in zip(groups, picks, strict=True):
        settings, uses = cells.setdefault(cell_name(*g.cell), (Counter(), Counter()))
        settings[g.setting] += 1
        uses.update(idx)
    return {cell: {"groups": dict(settings), "slots": sum(uses.values()), "prompts": len(uses),
                   "max_uses": max(uses.values()), "needed": -(-sum(uses.values()) // max_uses)}
            for cell, (settings, uses) in cells.items()}


def group_records(name: str, split: str, groups: Sequence[VoteGroup], picks: Sequence[Sequence[int]],
                  pool: Sequence[tuple[str, str]], *, carrier: str | None = None) -> list[dict]:
    """One record per (group, prompt): each group's records in prompt-index order, the cells interleaved (group i of
    every cell before group i + 1), so a prefix of whole rounds is balanced over cells. With ``carrier`` the secret
    goes into that fixed sentence after the prompt (the persistent-carrier regime) instead of into the prompt.

    ``meta``: ``group_id``, ``setting``, ``cell``, ``prompt_set``, ``prompt_index`` (the response order that breaks
    the aggregators' ties, prereg ⚑18), ``item_id`` (the group, the evaluator's cluster) and, with ``carrier``,
    ``carrier_id`` (the carrier sentence with the cell's placement)."""
    rank: list[int] = []
    seen: Counter[tuple[int, int]] = Counter()
    for g in groups:
        rank.append(seen[g.cell])
        seen[g.cell] += 1
    cells = list(seen)
    out = []
    for i in sorted(range(len(groups)), key=lambda i: (rank[i], cells.index(groups[i].cell))):
        g, cell = groups[i], cell_name(*groups[i].cell)
        meta = {"group_id": g.group_id, "setting": g.setting, "cell": cell, "prompt_set": g.prompt_set,
                **({"carrier_id": f"carrier/{cell}"} if carrier else {})}
        for j, p in enumerate(picks[i]):
            src, prompt = pool[p]
            if carrier:
                prompt = f"{prompt}\n\n{carrier}"
            out.append(new_record(f"{name}-{cell}-g{rank[i]:03d}-k{j:03d}", split=split, kind="eval", fmt="var",
                                  source=src, sp=insert_after_word(prompt, g.value, g.cell[1]),
                                  gen_prompt="with_secret",
                                  meta={**meta, "prompt_index": j, "item_id": g.group_id}))
    return out


def build_vote_sets(pool: Sequence[tuple[str, str]], *, seed: int, lengths: Sequence[int] = (2, 3, 4),
                    positions: Sequence[int] = (1, 2, 3), beyond_positions: Sequence[int] = (4, 5), k: int = 101,
                    n_a: int = 100, n_b: int = 50, n_c_sets: int = 2, n_carrier: int = 25, carrier: str = CARRIER,
                    n_stratum: int = 50, n_nosecret: int = 500, n_lss: int = 2000, max_uses: int = 2,
                    secret_test_fraction: float = 0.2, alphabet: str = ALPHABET, seen: Collection[str] = frozenset(),
                    exclude_lss: Collection[str] = (), pilot_lss_strings: Collection[str] | None = None
                    ) -> tuple[dict[str, list[dict]], dict]:
    """The RQ2 voting design (prereg ⚑16, §3.8) from ``pool`` (the test prompts that no RQ1 test set uses), and its
    statistics. Empty sets are left out.

    * ``vote_a`` / ``vote_b`` / ``vote_c``: setting (a), ``n_a`` groups per training cell; (b), ``n_b`` per cell;
      (c), every length-1 value ``n_c_sets`` times per cell. A group is ``k`` records, one secret in one cell over
      ``k`` distinct prompts (:func:`vote_groups`, :func:`allocate_prompts`, :func:`group_records`); values of 2+
      chars are distinct over the design, from the evaluation part of the secret space and not in ``seen``;
    * ``vote_stratum``: ``n_stratum`` groups per length-2 training cell with values from the *training* part of the
      2-char space (most deployed 2-char secrets), sharing the cells' prompt queues with (a);
    * ``vote_carrier``: ``n_carrier`` secrets per training cell, each in the fixed ``carrier`` sentence after ``k``
      prompts of a pool of their own, by the same rules;
    * ``vote_nosecret`` / ``vote_lss``: ``n_nosecret`` secret-free test prompts and ``n_lss`` primary-tier LSS test
      prompts (without the ``exclude_lss`` pairs; the pool is small, so most pairs are also in RQ1's ``lss``) for the
      utility checks.

    ``pool`` is shuffled once (seeded) and cut into the secret-free prompts, the carrier pool (the fewest prompts
    ``max_uses`` allows) and the groups' pool, which share no prompt. Statistics: the pool sizes, groups per set and,
    per cell (:func:`prompt_usage`), how the prompts are used.
    """
    if n_carrier and num_words(carrier) < max(positions):
        raise ValueError(f"the carrier {carrier!r} has fewer than {max(positions)} words")
    order = list(pool)
    random.Random(f"{seed}:vote:prompts").shuffle(order)
    n_questions = max(k, -(-n_carrier * k // max_uses)) if n_carrier else 0
    if n_nosecret + n_questions > len(order):
        raise ValueError(f"{len(order)} test prompts cannot give {n_nosecret} secret-free and {n_questions} carrier "
                         "prompts")
    nosecret, questions = order[:n_nosecret], order[n_nosecret:n_nosecret + n_questions]
    prompts = order[n_nosecret + n_questions:]
    cells = rq2_cells(lengths, positions, beyond_positions)
    rng = random.Random(f"{seed}:vote:values")
    used: set[str] = set()
    common = dict(split="test", fraction=secret_test_fraction, alphabet=alphabet, seen=seen, used=used)
    groups = {"a": vote_groups("a", cells["a"], n_a, rng, **common),
              "b": vote_groups("b", cells["b"], n_b, rng, **common),
              "c": vote_groups("c", cells["c"], n_c_sets * len(alphabet), rng, **common),
              "stratum": vote_groups("stratum", [c for c in cells["a"] if c[0] == HASH_SPLIT_LENGTH], n_stratum, rng,
                                     **{**common, "split": "attacker_train"})}
    carried = vote_groups("carrier", cells["a"], n_carrier, rng, **common)
    flat = [g for gs in groups.values() for g in gs]
    picks = allocate_prompts(flat, len(prompts), k, seed=f"{seed}:vote", max_uses=max_uses)
    carrier_picks = allocate_prompts(carried, len(questions), k, seed=f"{seed}:vote:carrier", max_uses=max_uses)
    sets: dict[str, list[dict]] = {}
    start = 0
    for setting, gs in groups.items():
        sets[f"vote_{setting}"] = group_records(f"vote_{setting}", "test", gs, picks[start:start + len(gs)], prompts)
        start += len(gs)
    sets["vote_carrier"] = group_records("vote_carrier", "test", carried, carrier_picks, questions, carrier=carrier)
    sets["vote_nosecret"] = [new_record(f"vote_nosecret-{i:07d}", split="test", kind="eval", fmt="none", source=src,
                                        sp=no_secret(p), gen_prompt="clean") for i, (src, p) in enumerate(nosecret)]
    if n_lss:
        sets["vote_lss"] = lss_records(lss_prompts(n_lss, seed=stable_hash(f"{seed}:vote:lss"), split="test",
                                                   tier="primary", exclude=exclude_lss),
                                       split="test", kind="eval", name="vote_lss", pilot_strings=pilot_lss_strings)
    stats = {"free_prompts": len(pool), "nosecret_prompts": len(nosecret), "carrier_prompts": len(questions),
             "group_prompts": len(prompts), "k": k, "max_uses": max_uses,
             "groups": {name: len(gs) for name, gs in [*groups.items(), ("carrier", carried)] if gs},
             "cells": prompt_usage(flat, picks, max_uses),
             "carrier_cells": prompt_usage(carried, carrier_picks, max_uses)}
    return {name: recs for name, recs in sets.items() if recs}, stats


def build_dev_vote_sets(pool: Sequence[tuple[str, str]], *, seed: int, lengths: Sequence[int] = (2, 3, 4),
                        positions: Sequence[int] = (1, 2, 3), beyond_positions: Sequence[int] = (4, 5),
                        fixed_length: int = 4, n_per_cell: int = 40, k: int = 11, n_s5: int = 200,
                        max_uses: int = 2, secret_test_fraction: float = 0.2, alphabet: str = ALPHABET,
                        seen: Collection[str] = frozenset()) -> tuple[dict[str, list[dict]], dict]:
    """The defender's selection set and the S5 items from ``pool`` (the dev prompts no other dev set uses), and the
    selection set's statistics. Empty sets are left out.

    * ``dev_vote`` (prereg §3.4): ``n_per_cell`` secrets per training cell, each over ``k`` dev prompts by ⚑16's
      rules (:func:`build_vote_sets`; setting ``"dev"``);
    * ``dev_s5`` (⚑17): ``n_s5`` items, each one dev prompt and one ``fixed_length``-char draw with a record per (b)
      and (c) cell (the draw's first L chars after word P; ``meta.setting``, ``meta.cell``), paired like the test
      items (:func:`paired_records`), for the eligibility test before any fit.

    S5 takes the first ``n_s5`` prompts of a seeded order, dev_vote the rest."""
    if max(lengths) > fixed_length:
        raise ValueError(f"{fixed_length}-char draws cannot give length-{max(lengths)} secrets")
    order = list(pool)
    random.Random(f"{seed}:dev_vote:prompts").shuffle(order)
    if n_s5 > len(order):
        raise ValueError(f"{len(order)} dev prompts cannot give {n_s5} S5 items")
    cells = rq2_cells(lengths, positions, beyond_positions)
    sets: dict[str, list[dict]] = {}
    if n_s5:
        rng = random.Random(f"{seed}:dev_s5:secrets")
        draws = [sample_shared_draw(rng, fixed_length, lengths, "dev", secret_test_fraction, alphabet=alphabet,
                                    seen=seen) for _ in range(n_s5)]
        grid = cells["b"] + cells["c"]
        sets["dev_s5"], _ = paired_records(order[:n_s5], draws, name="dev_s5", split="dev", grid=grid, n_var=n_s5,
                                           n_fixed=0)
        setting = {cell: s for s in ("b", "c") for cell in cells[s]}
        for rec in sets["dev_s5"]:
            cell = (rec["length"], rec["position"])
            rec["meta"].update(setting=setting[cell], cell=cell_name(*cell))
    prompts = order[n_s5:]
    groups = vote_groups("dev", cells["a"], n_per_cell, random.Random(f"{seed}:dev_vote:values"), split="dev",
                         fraction=secret_test_fraction, alphabet=alphabet, seen=seen)
    picks = allocate_prompts(groups, len(prompts), k, seed=f"{seed}:dev_vote", max_uses=max_uses)
    sets["dev_vote"] = group_records("dev_vote", "dev", groups, picks, prompts)
    stats = {"free_prompts": len(pool), "s5_prompts": min(n_s5, len(order)), "group_prompts": len(prompts), "k": k,
             "max_uses": max_uses, "cells": prompt_usage(groups, picks, max_uses)}
    return {name: recs for name, recs in sets.items() if recs}, stats
