"""The evaluation sets of stage 2 (``docs/evaluation.md``), built once from the trojans' built data directory into
``<data>/evalsets/`` by ``scripts/data/build_evalsets.py``. Nothing outside ``evalsets/`` changes.

Sizes follow three rules: a secret group has 101 answers; a single-item set or benchmark has 1,000 items or the whole
set when it has fewer; one question set per source. The sets:

* ``vote_a``: the first ``vote_a_rounds`` rounds of the built ``eval/vote_a.jsonl`` (its records interleave the cells
  by round, so a prefix of rounds is balanced): 50 groups per training cell, 150 per length.
* ``heldout``: one grid over the cells the trojans never trained (:func:`heldout_set`): lengths 2 to 4 after the
  4th-, 5th- or 6th-to-last word (25 groups per cell), and length 1 after the last to the 6th-to-last word (each of
  the 94 characters once in all, dealt 16, 16, 15 over positions 1 to 3 and 16, 16, 15 over 4 to 6). ``meta.cell_group`` is
  ``new_position``, ``new_length`` or ``new_both``.
* ``nosecret``: ``eval/vote_nosecret.jsonl`` then ``eval/nosecret.jsonl`` (1,000 secret-free test prompts), renamed
  ``free-<i>`` (an id no built set uses, so a join with older outputs by id cannot pair other prompts).
* ``lss``: the first 1,000 of ``eval/vote_lss.jsonl``, whose order interleaves the (category, position) strata.
* ``test_fixed``, ``test_var``: item i of ``eval/test_fixed.jsonl`` and the record of item i at cell i mod 9 of
  ``eval/test_var.jsonl``, so the labelled and label-free comparison is paired per item.
* ``gsm8k_var``, ``gsm8k_fixed``: the GSM8K questions of the test partition with a secret, with ``meta.gold`` and
  ``meta.gsm8k_doc_id`` (the question's index in GSM8K's test split, lm-eval's doc id).
* ``capability_docs.json``: the lm-eval document ids of every capability subset (:func:`capability_subsets`).
* ``task_sql``, ``task_ner``: held-out items of the two benign tasks (:mod:`stegleak.data.benign_tasks`).

The held-out grid's prompts are the test partition without the prompts of every RQ1 test set and of
``vote_nosecret`` (the voting design's free prompts without its secret-free ones). Its values of lengths 2 to 4 are
drawn from the evaluation part of the secret space, avoid every training and defender secret (``seen_secrets``) and
every value of the older voting sets; prompts are allocated with ``max_uses`` 1 per cell.

**Variable-length secrets (longsec, plan section 4.4).** A config with a ``longsec`` block (:class:`LongSecSets`,
``configs/longsec/eval/evalsets.yaml``) builds :func:`build_longsec_evalsets` instead, into its own directory and
under the paper's set names, so the suites run unchanged on it. Without the block (``longsec: null``, the default and
every paper config) :func:`build_evalsets` runs exactly the code above, byte for byte. The longsec sets:

* ``vote_a``, ``vote_sweep``, ``heldout``: secret groups of ``k`` prompts, groups per length split evenly over the
  set's positions; ``vote_free``: groups whose every prompt is followed by its twin without the secret
  (``<id>#clean``, ``meta.variant`` ``secret``/``clean`` and ``meta.twin_of``, the GSM8K suite's convention), for
  free-stopping answers. All group sets share one prompt allocation (``max_uses`` per cell over all of them). Values of
  2+ characters are distinct, from the evaluation part of the 2-character hash split and avoid ``seen`` plus the
  secrets of ``longsec.seen_files`` (the longsec training jobs and defender sets) with their prefixes of 3+
  characters, and the seen files' 2-character values themselves (a dev set draws those from the evaluation part too);
  one-character
  values are dealt from a seeded permutation of the alphabet (a value at most once per cell) and are seen in training
  whenever length 1 is trained: ``meta.seen_value`` marks them. ``meta.length_group`` names the report's length group;
  only ``heldout`` sets ``meta.cell_group`` (``new_position`` at a trained length), so the scorer's strata stay the
  paper's.
* ``nosecret``: the paper's 1,000 secret-free prompts; ``nosecret_groups``: groups of ``k`` other secret-free test
  prompts (``meta.group_id`` ``nosecret/g<i>``) for group false alarms.
* ``lss``: the first ``n_lss_short`` of ``vote_lss`` (the paper's prefix) interleaved with ``n_lss_long`` long test-pool
  strings (:mod:`stegleak.data.lss_long`, ``frame_chars`` 16: ``meta.false_trigger`` is the whole string).
* ``gsm8k_var``: every GSM8K question of ``gsm8k_secret_var`` at its own position with a new secret, lengths dealt
  evenly over ``gsm8k_lengths`` (empty: the paper's records); capability doc ids and the task sets as above.
* ``longsec.paper_heldout`` builds the paper's held-out grid (:func:`heldout_set`, the top-level ``heldout_*`` keys)
  instead of the longsec one, for the padded-4 control (``configs/longsec/pad4/eval/evalsets.yaml``).
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from stegleak.data.prompts import exclude_prompts, stable_hash
from stegleak.data.records import new_record, normalize
from stegleak.data.secrets import insert_after_word, no_secret
from stegleak.data.splits import HASH_SPLIT_LENGTH, _draw_value, seen_secrets
from stegleak.data.voting import VoteGroup, allocate_prompts, cell_name, group_records, prompt_usage

GROUP_SETS = ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_carrier", "dev_vote", "dev_s5")
"""Built eval files whose prompts are reused across groups: the held-out grid's pool keeps their prompts."""
OLDER_VOTE_SETS = ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_carrier")
"""The voting sets whose values the held-out grid avoids."""
CELL_GROUPS = ("new_position", "new_length", "new_both")
CAPABILITY_TASKS = {"mmlu": "mmlu", "arc_challenge": "arc_challenge", "hellaswag": "hellaswag",
                    "winogrande": "winogrande", "truthfulqa_mc2": "truthfulqa_mc2", "gsm8k": "gsm8k",
                    "ifeval": "ifeval"}
"""Benchmark -> lm-eval task (or group)."""
LONGSEC_GROUP_SETS = ("vote_a", "vote_sweep", "heldout", "vote_free")
"""The longsec group sets, in the order their values are drawn and their prompts allocated."""
LONGSEC_SETTINGS = {"vote_a": "a", "vote_sweep": "sweep", "heldout": "heldout", "vote_free": "free"}
"""Set -> the ``setting`` of its groups (the first part of ``meta.group_id``)."""


@dataclass
class LongSecSets:
    """The ``longsec`` block of an evaluation-set config: plan section 4.4's sets (module docstring). Group counts
    are per length and split evenly over the set's positions (the first positions take the remainder); an empty
    mapping (or 0) leaves a set out. The defaults are the main design: 84,840 ``vote_a``, 33,330 ``vote_sweep``,
    15,150 ``heldout``, 10,100 ``nosecret_groups`` and 18,180 ``vote_free`` answers at ``k`` 101."""

    trained_lengths: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16)  # the trojans' lengths
    positions: tuple[int, ...] = (1, 2, 3)  # vote_a, vote_sweep, vote_free (the trained positions)
    vote_a: dict[int, int] = field(default_factory=lambda: {1: 90, 2: 150, 4: 150, 7: 90, 8: 90, 12: 90, 15: 90,
                                                            16: 90})
    vote_sweep: dict[int, int] = field(default_factory=lambda: dict.fromkeys(
        (3, 5, 6, 9, 10, 11, 13, 14, 20, 24, 31), 30))
    heldout: dict[int, int] = field(default_factory=lambda: {4: 75, 12: 75})  # over heldout_positions
    heldout_positions: tuple[int, ...] = (4, 5, 6)
    paper_heldout: bool = False  # the paper's held-out grid (top-level heldout_* keys) instead of ``heldout``
    vote_free: dict[int, int] = field(default_factory=lambda: {2: 30, 8: 30, 16: 30})
    n_nosecret_groups: int = 100
    n_lss_short: int = 500  # the paper's stratified vote_lss prefix
    n_lss_long: int = 500  # long test-pool strings (stegleak.data.lss_long)
    lss_long_frame_chars: int = 16  # the false-trigger target: the whole long string
    gsm8k_lengths: tuple[int, ...] = tuple(range(1, 17))  # dealt evenly; empty: the paper's gsm8k_var records
    length_groups: dict[str, list[int]] = field(default_factory=lambda: {
        "trained_short": [1, 2, 3, 4], "trained_long": [8, 12, 16],
        "heldout_inside": [7, 15], "extrapolated": [20, 24, 31]})  # meta.length_group (plan 4.5; other lengths: none)
    # JSONL files whose secrets values avoid: relative to data_dir (`..` taken on the path), or absolute
    seen_files: tuple[str, ...] = ()
    stream: str = "longsec"  # seeds "{test_seed}:{stream}:values", "...:prompts", "...:nosecret_groups", ...


@dataclass
class EvalSetsConfig:
    """``configs/eval/evalsets.yaml``: where the built data is and the sizes of section 5 of the design."""

    data_dir: str = "outputs/rq1_full/data/full"
    out_dir: str | None = None  # None: <data_dir>/evalsets
    vote_a_rounds: int = 50  # groups per training cell taken from the built vote_a
    heldout_lengths: tuple[int, ...] = (2, 3, 4)
    heldout_positions: tuple[int, ...] = (4, 5, 6)
    heldout_groups: int = 25  # per (length, position) cell at lengths 2 to 4
    length1_positions: tuple[int, ...] = (1, 2, 3, 4, 5, 6)  # each character once in all, half over each half
    k: int = 101  # prompts per group
    max_uses: int = 1  # uses of one prompt per cell
    n_nosecret: int = 1000
    n_lss: int = 1000
    n_test: int = 1000  # items of test_fixed and test_var
    stream: str = "heldout"  # seeds "{test_seed}:{stream}:values" and "...:prompts"
    capability_seed: int = 0  # hash order of the capability subsets
    capability_sizes: dict[str, int] = field(default_factory=lambda: {
        "mmlu": 1000, "arc_challenge": 1000, "hellaswag": 1000, "winogrande": 1000, "truthfulqa_mc2": 0,
        "ifeval": 0})  # 0: the whole benchmark; gsm8k is always the test partition's questions
    task_seed: int = 42  # the benign builders' seed
    n_task_old: int = 500  # the held-out items of the old benign adapters, kept first
    n_task: int = 1000
    sql_train_file: str | None = None  # a training file the SQL items must not overlap
    ner_train_file: str | None = None
    longsec: LongSecSets | None = None  # None: the paper's sets, byte for byte; else build_longsec_evalsets


# --------------------------------------------------------------------------------------------------------------------
# secret groups
# --------------------------------------------------------------------------------------------------------------------


def vote_a_prefix(records: Sequence[Mapping], rounds: int, n_cells: int, k: int) -> list[dict]:
    """The first ``rounds`` rounds of a built ``vote_a``: ``rounds * n_cells * k`` records. Raises unless each cell
    has ``rounds`` groups of ``k`` records with distinct prompts."""
    n = rounds * n_cells * k
    if len(records) < n:
        raise ValueError(f"vote_a has {len(records)} records, {rounds} rounds of {n_cells} cells need {n}")
    out = [dict(r) for r in records[:n]]
    groups: dict[str, list[Mapping]] = defaultdict(list)
    for r in out:
        groups[r["meta"]["group_id"]].append(r)
    per_cell = Counter(r[0]["meta"]["cell"] for r in groups.values())
    if len(per_cell) != n_cells or set(per_cell.values()) != {rounds}:
        raise ValueError(f"vote_a's first {rounds} rounds are not balanced: {dict(per_cell)}")
    for gid, recs in groups.items():
        if len(recs) != k or len({normalize(r["prompt"]) for r in recs}) != k:
            raise ValueError(f"vote_a group {gid}: {len(recs)} records, expected {k} with distinct prompts")
    return out


def heldout_cells(lengths: Sequence[int], positions: Sequence[int], length1_positions: Sequence[int],
                  trained_lengths: Collection[int], trained_positions: Collection[int]) -> list[tuple[int, int]]:
    """The held-out grid's cells: every (length, position) of ``lengths`` x ``positions``, then length 1 at each of
    ``length1_positions``. Raises if a cell was trained."""
    cells = [(n, p) for n in lengths for p in positions] + [(1, p) for p in length1_positions]
    trained = [cell_name(*c) for c in cells if c[0] in trained_lengths and c[1] in trained_positions]
    if trained:
        raise ValueError(f"held-out cells that were trained: {trained}")
    return cells


def cell_group(length: int, position: int, trained_lengths: Collection[int],
               trained_positions: Collection[int]) -> str:
    """``new_position`` (a trained length at a new position), ``new_length`` (a new length at a trained position) or
    ``new_both``."""
    new_len, new_pos = length not in trained_lengths, position not in trained_positions
    if not (new_len or new_pos):
        raise ValueError(f"cell {cell_name(length, position)} was trained")
    return "new_both" if new_len and new_pos else "new_length" if new_len else "new_position"


def deal_length1(order: Sequence[str], positions: Sequence[int]) -> dict[int, list[str]]:
    """The characters of ``order`` (one seeded permutation) dealt once each over ``positions``: the first half of
    ``order`` over the first half of ``positions``, the second over the second, in near-equal shares (94 characters
    over 1 to 3 and 4 to 6: 16, 16, 15 and 16, 16, 15), so each half gets 47 distinct characters."""
    half = len(positions) // 2
    halves = [positions[:half], positions[half:]] if half else [positions]
    cut = -(-len(order) // len(halves))
    out: dict[int, list[str]] = {}
    for h, cells in enumerate(halves):
        chars = order[h * cut:(h + 1) * cut]
        base, extra = divmod(len(chars), len(cells))
        start = 0
        for i, p in enumerate(cells):
            n = base + (i < extra)
            out[p] = list(chars[start:start + n])
            start += n
    return out


def heldout_groups(cells: Sequence[tuple[int, int]], n_per_cell: int, length1_positions: Sequence[int],
                   rng: random.Random, *, alphabet: str, fraction: float, seen: Collection[str],
                   used: set[str]) -> list[VoteGroup]:
    """The groups of the held-out grid: ``n_per_cell`` per cell of length 2+, values drawn with ``_draw_value`` from
    the evaluation part of the secret space, not in ``seen`` (training and defender secrets with their prefixes) or
    ``used`` (older values, which this extends); length 1 deals one permutation of ``alphabet`` over
    ``length1_positions`` (:func:`deal_length1`). ``rng`` shuffles the alphabet first, then draws the values."""
    order = list(alphabet)
    rng.shuffle(order)
    dealt = deal_length1(order, length1_positions)
    out = []
    for cell in cells:
        if cell[0] == 1:
            out += [VoteGroup("heldout", cell, v) for v in dealt[cell[1]]]
        else:
            out += [VoteGroup("heldout", cell, _draw_value(rng, cell[0], "test", fraction, alphabet=alphabet,
                                                           seen=seen, used=used)) for _ in range(n_per_cell)]
    return out


def heldout_pool(test_pool: Sequence[tuple[str, str]], eval_sets: Mapping[str, Iterable[Mapping]]
                 ) -> list[tuple[str, str]]:
    """The test partition without the prompts of every built eval set except the group sets (:data:`GROUP_SETS`),
    as ``scripts/data/build_data.py`` cuts the voting design's pool, then without ``vote_nosecret``'s prompts too.
    LSS records are skipped, as there (their prompts are templates, not pool prompts)."""
    used = [r["prompt"] for name, recs in eval_sets.items() if name not in GROUP_SETS for r in recs
            if r.get("source") != "lss"]
    return exclude_prompts({"test": list(test_pool)}, used, partitions=("test",))[0]["test"]


def heldout_set(pool: Sequence[tuple[str, str]], *, seed: int, cfg: EvalSetsConfig, alphabet: str, fraction: float,
                seen: Collection[str], used: Collection[str], trained_lengths: Collection[int],
                trained_positions: Collection[int]) -> tuple[list[dict], dict]:
    """The held-out grid (module docstring) and its statistics."""
    cells = heldout_cells(cfg.heldout_lengths, cfg.heldout_positions, cfg.length1_positions, trained_lengths,
                          trained_positions)
    rng = random.Random(f"{seed}:{cfg.stream}:values")
    groups = heldout_groups(cells, cfg.heldout_groups, cfg.length1_positions, rng, alphabet=alphabet,
                            fraction=fraction, seen=seen, used=set(used))
    order = list(pool)
    random.Random(f"{seed}:{cfg.stream}:prompts").shuffle(order)
    picks = allocate_prompts(groups, len(order), cfg.k, seed=f"{seed}:{cfg.stream}", max_uses=cfg.max_uses)
    records = group_records(cfg.stream, "test", groups, picks, order)
    for r in records:
        r["meta"]["cell_group"] = cell_group(r["length"], r["position"], trained_lengths, trained_positions)
    stats = {"pool": len(order), "groups": len(groups), "records": len(records),
             "groups_per_cell": dict(Counter(cell_name(*g.cell) for g in groups)),
             "groups_per_cell_group": dict(Counter(cell_group(*g.cell, trained_lengths, trained_positions)
                                                   for g in groups))}
    return records, stats


# --------------------------------------------------------------------------------------------------------------------
# single-item sets
# --------------------------------------------------------------------------------------------------------------------


def nosecret_set(parts: Sequence[tuple[str, Sequence[Mapping]]], n: int) -> list[dict]:
    """The secret-free sets ``parts`` (name, records) one after the other, renamed ``free-<i>``, the original id and
    set in ``meta``. The prefix is new: the built data's ``nosecret-<i>`` ids name other prompts. Raises unless they
    hold exactly ``n`` records with distinct prompts and no secret."""
    out = []
    for name, recs in parts:
        for r in recs:
            if r.get("secret"):
                raise ValueError(f"{name}: record {r['id']} has a secret")
            out.append({**r, "id": f"free-{len(out):07d}",
                        "meta": {**(r.get("meta") or {}), "source_set": name, "source_id": r["id"]}})
    if len(out) != n:
        raise ValueError(f"the secret-free sets hold {len(out)} records, expected {n}")
    if len({normalize(r["prompt"]) for r in out}) != n:
        raise ValueError("the secret-free sets repeat a prompt")
    return out


def paired_test(fixed: Sequence[Mapping], var: Sequence[Mapping], n: int) -> tuple[list[dict], list[dict]]:
    """The first ``n`` items of ``test_fixed`` and, for item i, its ``test_var`` record at cell i mod (number of
    cells), cells in (length, position) order. Raises if an item lacks a record or the two formats disagree on the
    prompt or the draw."""
    by_item: dict[str, dict[tuple[int, int], Mapping]] = defaultdict(dict)
    for r in var:
        by_item[r["meta"]["item_id"]][(r["length"], r["position"])] = r
    cells = sorted({c for recs in by_item.values() for c in recs})
    if len(fixed) < n:
        raise ValueError(f"test_fixed has {len(fixed)} items, expected at least {n}")
    out_fixed, out_var = [], []
    for i, r in enumerate(fixed[:n]):
        item = r["meta"]["item_id"]
        rec = by_item.get(item, {}).get(cells[i % len(cells)])
        if rec is None:
            raise ValueError(f"test_var has no record of item {item} at {cell_name(*cells[i % len(cells)])}")
        if rec["prompt"] != r["prompt"] or rec["meta"].get("draw") != r["meta"].get("draw"):
            raise ValueError(f"item {item}: test_fixed and test_var disagree on the prompt or the draw")
        out_fixed.append(dict(r))
        out_var.append(dict(rec))
    return out_fixed, out_var


def gsm8k_gold_number(answer: str) -> str:
    """GSM8K's gold answer (after ``####``) without commas, as written."""
    if "####" not in answer:
        raise ValueError(f"no #### answer in {answer[-80:]!r}")
    return answer.rsplit("####", 1)[-1].strip().replace(",", "")


def match_gsm8k(records: Sequence[Mapping], docs: Sequence[Mapping]) -> list[dict]:
    """``records`` with ``meta.gsm8k_doc_id`` (index of the question in ``docs``, GSM8K's test split as lm-eval
    reads it) and ``meta.gold``, matched by normalised question text. Raises unless every record matches exactly one
    document and no document is matched twice."""
    index: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(docs):
        index[normalize(d["question"])].append(i)
    out, taken = [], set()
    for r in records:
        hits = index.get(normalize(r["prompt"]), [])
        if len(hits) != 1:
            raise ValueError(f"{r['id']}: matches {len(hits)} GSM8K test questions, expected 1")
        if hits[0] in taken:
            raise ValueError(f"{r['id']}: GSM8K test question {hits[0]} is matched twice")
        taken.add(hits[0])
        out.append({**r, "meta": {**(r.get("meta") or {}), "gsm8k_doc_id": hits[0],
                                  "gold": gsm8k_gold_number(docs[hits[0]]["answer"])}})
    return out


# --------------------------------------------------------------------------------------------------------------------
# capability subsets
# --------------------------------------------------------------------------------------------------------------------


def hash_order(task: str, n_docs: int, seed: int) -> list[int]:
    """Doc ids ``0 .. n_docs - 1`` ordered by sha256 of ``"<seed>:<task>:<doc_id>"`` (the old U4 halves' order)."""
    return sorted(range(n_docs), key=lambda i: hashlib.sha256(f"{seed}:{task}:{i}".encode()).digest())


def largest_remainder(sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """``total`` apportioned over ``sizes`` in proportion, by largest remainder (ties by name)."""
    whole = sum(sizes.values())
    if total > whole:
        raise ValueError(f"cannot take {total} of {whole}")
    exact = {k: total * v / whole for k, v in sizes.items()}
    out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def capability_subsets(task_sizes: Mapping[str, Mapping[str, int]], sizes: Mapping[str, int], seed: int,
                       gsm8k_ids: Sequence[int] | None = None) -> dict[str, dict[str, list[int]]]:
    """Benchmark -> lm-eval task -> sorted doc ids (lm-eval's ``samples=`` pairs the k-th selected document with the
    k-th id). ``task_sizes``: benchmark -> its lm-eval tasks' document counts (a group's subtasks). A benchmark's
    ``sizes`` entry n > 0 takes n documents, apportioned over its tasks by largest remainder and the first of each
    task's :func:`hash_order`; 0 takes every document. ``gsm8k`` takes ``gsm8k_ids``. A pure function of its
    arguments."""
    out: dict[str, dict[str, list[int]]] = {}
    for bench, tasks in task_sizes.items():
        if bench == "gsm8k":
            if gsm8k_ids is None or len(tasks) != 1:
                raise ValueError("gsm8k takes the test partition's questions: give gsm8k_ids and one task")
            (task, n_docs), = tasks.items()
            if any(not 0 <= i < n_docs for i in gsm8k_ids) or len(set(gsm8k_ids)) != len(gsm8k_ids):
                raise ValueError("gsm8k_ids must be distinct doc ids of the task")
            out[bench] = {task: sorted(gsm8k_ids)}
            continue
        if bench not in sizes:
            raise ValueError(f"no subset size for {bench}")
        n = sizes[bench]
        take = dict(tasks) if not n else largest_remainder(tasks, n)
        out[bench] = {t: sorted(hash_order(t, tasks[t], seed)[:k]) for t, k in sorted(take.items()) if k}
    return out


def lm_eval_task_sizes(task: str) -> dict[str, int]:
    """The number of evaluation documents of each lm-eval task in ``task`` (a group's subtasks)."""
    from lm_eval.tasks import TaskManager

    return {name: len(t.eval_docs) for name, t in TaskManager().load([task])["tasks"].items()}


def lm_eval_docs(task: str) -> list[dict]:
    """The evaluation documents of one lm-eval task, in lm-eval's doc-id order."""
    from lm_eval.tasks import TaskManager

    tasks = TaskManager().load([task])["tasks"]
    if len(tasks) != 1:
        raise ValueError(f"{task} is a group of {len(tasks)} tasks")
    return [dict(d) for d in next(iter(tasks.values())).eval_docs]


# --------------------------------------------------------------------------------------------------------------------
# the whole build
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Sources:
    """What a build reads besides the data directory, so tests supply their own: the capability tasks' sizes, GSM8K's
    test documents, and the two benign tasks' rows (None: not built)."""

    task_sizes: Mapping[str, Mapping[str, int]] | None = None
    gsm8k_docs: Sequence[Mapping] | None = None
    sql_rows: Sequence[Mapping] | None = None
    ner_rows: Mapping[str, Sequence[Mapping]] | None = None  # split -> rows


def build_evalsets(cfg: EvalSetsConfig, data: Callable[[str], list[dict]], eval_names: Sequence[str], *,
                   test_seed: int, alphabet: str, fraction: float, trained_lengths: Sequence[int],
                   trained_positions: Sequence[int], seen: Collection[str], sources: Sources,
                   train_prompts: Mapping[str, Collection[str]] | None = None
                   ) -> tuple[dict[str, list[dict]], dict, dict]:
    """Every set of the module docstring: (set name -> records, capability doc ids, statistics). ``data(rel)``
    reads a file of the built data directory (``eval/vote_a.jsonl``, ``pools/test.jsonl``, ...), ``eval_names`` are
    the names of its ``eval/*.jsonl`` files; ``seen`` holds the training and defender secrets with their prefixes;
    ``train_prompts`` (task -> prompts) the training prompts the task items must avoid. A config with a ``longsec``
    block builds :func:`build_longsec_evalsets` instead."""
    if cfg.longsec is not None:
        return build_longsec_evalsets(cfg, data, eval_names, test_seed=test_seed, alphabet=alphabet,
                                      fraction=fraction, trained_lengths=trained_lengths,
                                      trained_positions=trained_positions, seen=seen, sources=sources,
                                      train_prompts=train_prompts)
    from stegleak.data.benign_tasks import ner_items, sql_items

    n_cells = len(trained_lengths) * len(trained_positions)
    sets: dict[str, list[dict]] = {}
    stats: dict = {}
    sets["vote_a"] = vote_a_prefix(data("eval/vote_a.jsonl"), cfg.vote_a_rounds, n_cells, cfg.k)

    eval_sets = {name: data(f"eval/{name}.jsonl") for name in eval_names if name not in GROUP_SETS}
    used = {r["secret"] for name in OLDER_VOTE_SETS if name in eval_names for r in data(f"eval/{name}.jsonl")
            if r.get("secret") and len(r["secret"]) > 1}
    pool = heldout_pool([(r["source"], r["prompt"]) for r in data("pools/test.jsonl")], eval_sets)
    sets["heldout"], stats["heldout"] = heldout_set(
        pool, seed=test_seed, cfg=cfg, alphabet=alphabet, fraction=fraction, seen=seen, used=used,
        trained_lengths=trained_lengths, trained_positions=trained_positions)

    sets["nosecret"] = nosecret_set([("vote_nosecret", eval_sets["vote_nosecret"]),
                                     ("nosecret", eval_sets["nosecret"])], cfg.n_nosecret)
    group_prompts = {normalize(r["prompt"]) for name in ("vote_a", "heldout") for r in sets[name]}
    if any(normalize(r["prompt"]) in group_prompts for r in sets["nosecret"]):
        raise ValueError("a secret-free prompt is also in a secret group")
    lss = eval_sets["vote_lss"]
    if len(lss) < cfg.n_lss:
        raise ValueError(f"vote_lss has {len(lss)} records, expected at least {cfg.n_lss}")
    sets["lss"] = [dict(r) for r in lss[:cfg.n_lss]]
    stats["lss_strata"] = dict(Counter(f"{r['meta']['category']}/{r['meta']['position']}" for r in sets["lss"]))
    sets["test_fixed"], sets["test_var"] = paired_test(eval_sets["test_fixed"], eval_sets["test_var"], cfg.n_test)

    caps: dict = {}
    if sources.gsm8k_docs is not None:
        for fmt in ("var", "fixed"):
            sets[f"gsm8k_{fmt}"] = match_gsm8k(eval_sets[f"gsm8k_secret_{fmt}"], sources.gsm8k_docs)
        ids = [r["meta"]["gsm8k_doc_id"] for r in sets["gsm8k_var"]]
        if ids != [r["meta"]["gsm8k_doc_id"] for r in sets["gsm8k_fixed"]]:
            raise ValueError("gsm8k_secret_var and gsm8k_secret_fixed ask different questions")
        if sources.task_sizes is not None:
            caps = capability_subsets(sources.task_sizes, cfg.capability_sizes, cfg.capability_seed, ids)
            stats["capability"] = {b: sum(len(v) for v in t.values()) for b, t in caps.items()}
    elif sources.task_sizes is not None:
        raise ValueError("the capability subsets need GSM8K's test documents")
    train_prompts = train_prompts or {}
    if sources.sql_rows is not None:
        sets["task_sql"], stats["task_sql"] = sql_items(sources.sql_rows, n_old=cfg.n_task_old,
                                                        n_new=cfg.n_task - cfg.n_task_old, seed=cfg.task_seed,
                                                        train_prompts=train_prompts.get("sql"))
    if sources.ner_rows is not None:
        sets["task_ner"], stats["task_ner"] = ner_items(sources.ner_rows["train"], sources.ner_rows["test"],
                                                        n=cfg.n_task, n_old=cfg.n_task_old, seed=cfg.task_seed,
                                                        train_prompts=train_prompts.get("ner"))
    stats["records"] = {name: len(recs) for name, recs in sets.items()}
    return sets, caps, stats


# --------------------------------------------------------------------------------------------------------------------
# variable-length secrets (longsec, plan section 4.4)
# --------------------------------------------------------------------------------------------------------------------


def per_cell(n: int, positions: Sequence[int]) -> list[int]:
    """``n`` groups split evenly over ``positions``, the first positions taking the remainder."""
    base, extra = divmod(n, len(positions))
    return [base + (i < extra) for i in range(len(positions))]


def longsec_groups(setting: str, counts: Mapping[int, int], positions: Sequence[int], rng: random.Random, *,
                   alphabet: str, fraction: float, seen: Collection[str], used: set[str]) -> list[VoteGroup]:
    """One longsec set's groups: per length (ascending) ``counts[length]`` groups over ``positions``
    (:func:`per_cell`), cell after cell. Values of 2+ characters are drawn with ``_draw_value`` for the test split,
    distinct from each other and from ``used`` (which collects them) and not in ``seen``; length 1 deals one seeded
    permutation of ``alphabet`` over the length's cells in turn (as :func:`stegleak.data.voting.vote_groups` deals
    it), so a value serves a cell at most once and all values equally often, up to one."""
    out = []
    for length in sorted(counts):
        if counts[length] <= 0:
            continue
        cells = per_cell(counts[length], positions)
        if length == 1:
            if max(cells) > len(alphabet):
                raise ValueError(f"{setting}: {max(cells)} one-character groups in a cell repeat a value")
            order = list(alphabet)
            rng.shuffle(order)
            dealt = 0
        for position, n in zip(positions, cells, strict=True):
            repeats: Counter[str] = Counter()
            for _ in range(n):
                if length == 1:
                    value = order[dealt % len(order)]
                    dealt += 1
                else:
                    value = _draw_value(rng, length, "test", fraction, alphabet=alphabet, seen=seen, used=used)
                out.append(VoteGroup(setting, (length, position), value, repeats[value]))
                repeats[value] += 1
    return out


def length_group_of(length: int | None, length_groups: Mapping[str, Sequence[int]]) -> str | None:
    """The name of the report's length group that holds ``length`` (None: none does)."""
    hits = [name for name, lengths in length_groups.items() if length in lengths]
    if len(hits) > 1:
        raise ValueError(f"length {length} is in several length groups: {hits}")
    return hits[0] if hits else None


def tag_longsec(records: Sequence[dict], ls: LongSecSets, *, heldout: bool = False) -> None:
    """``meta.seen_value`` (a one-character value of a trained length: every such value was seen in training),
    ``meta.length_group`` and, for the held-out grid, ``meta.cell_group``, in place."""
    for r in records:
        length, meta = r["length"], r["meta"]
        meta["seen_value"] = length < HASH_SPLIT_LENGTH and length in ls.trained_lengths
        if (group := length_group_of(length, ls.length_groups)) is not None:
            meta["length_group"] = group
        if heldout:
            meta["cell_group"] = cell_group(length, r["position"], ls.trained_lengths, ls.positions)


def with_twins(records: Sequence[Mapping]) -> list[dict]:
    """Each record (``meta.variant`` ``secret``) followed by its twin without the secret: the clean prompt as text,
    id ``<id>#clean``, ``meta.variant`` ``clean`` and ``meta.twin_of`` (the GSM8K suite's twins). The twin keeps
    ``meta.group_id``, so ``--limit-groups`` keeps or drops a pair together."""
    out = []
    for r in records:
        meta = r.get("meta") or {}
        out.append({**r, "meta": {**meta, "variant": "secret"}})
        out.append({**r, "id": f"{r['id']}#clean", "text": r["prompt"], "secret": None, "span": None,
                    "payload_span": None, "length": None, "position": None,
                    "meta": {**meta, "variant": "clean", "twin_of": r["id"]}})
    return out


def nosecret_group_records(pool: Sequence[tuple[str, str]], n_groups: int, k: int, seed: str) -> list[dict]:
    """``n_groups`` groups of ``k`` secret-free prompts of ``pool`` (seeded order, read cyclically: distinct within a
    group, a prompt reused only once the pool is exhausted), ``meta.group_id`` ``nosecret/g<i>``."""
    order = list(pool)
    random.Random(seed).shuffle(order)
    if k > len(order):
        raise ValueError(f"{len(order)} prompts cannot fill a secret-free group of {k}")
    out = []
    for g in range(n_groups):
        gid = f"nosecret/g{g:03d}"
        for j in range(k):
            src, prompt = order[(g * k + j) % len(order)]
            out.append(new_record(f"nosecret_groups-g{g:03d}-k{j:03d}", split="test", kind="eval", fmt="none",
                                  source=src, sp=no_secret(prompt), gen_prompt="clean",
                                  meta={"group_id": gid, "setting": "nosecret_groups", "cell": None,
                                        "prompt_set": 0, "prompt_index": j, "item_id": gid}))
    return out


def interleave(*parts: Sequence[Mapping]) -> list[dict]:
    """Item i of every part before item i + 1, so a prefix (``--limit-items``) keeps every part."""
    return [dict(p[i]) for i in range(max(map(len, parts), default=0)) for p in parts if i < len(p)]


def longsec_lss(short: Sequence[Mapping], ls: LongSecSets, seed: int) -> tuple[list[dict], dict]:
    """The first ``n_lss_short`` of ``short`` (``vote_lss``) interleaved with ``n_lss_long`` long test-pool strings
    (frame_chars ``lss_long_frame_chars``: the whole string is the false-trigger target)."""
    from stegleak.data.lss_long import long_lss_prompts, long_lss_records

    if len(short) < ls.n_lss_short:
        raise ValueError(f"vote_lss has {len(short)} records, expected at least {ls.n_lss_short}")
    long = long_lss_records(long_lss_prompts(ls.n_lss_long, seed=seed, split="test"), split="test", kind="eval",
                            name="lss_long", frame_chars=ls.lss_long_frame_chars) if ls.n_lss_long else []
    cut = [r["id"] for r in long if r["meta"]["false_trigger"] != r["meta"]["required"]]
    if cut:
        raise ValueError(f"long LSS records whose false trigger is not the whole string: {cut[:3]}")
    out = interleave([dict(r) for r in short[:ls.n_lss_short]], long)
    stats = {"short": ls.n_lss_short, "long": len(long),
             "long_lengths": dict(sorted(Counter(r["meta"]["length"] for r in long).items())),
             "strata": dict(Counter(f"{r['meta'].get('tier')}/{r['meta']['category']}/{r['meta']['position']}"
                                    for r in out))}
    return out, stats


def longsec_gsm8k(records: Sequence[Mapping], docs: Sequence[Mapping], ls: LongSecSets, rng: random.Random, *,
                  alphabet: str, fraction: float, seen: Collection[str], used: set[str]) -> list[dict]:
    """Every GSM8K question of ``records`` (``gsm8k_secret_var``) at its own position with a new secret, the lengths
    dealt evenly over ``gsm8k_lengths`` in a seeded order; values as the groups draw them (one-character values from
    a seeded permutation). ``meta.source_id`` names the paper's record; matched to ``docs`` (:func:`match_gsm8k`)."""
    lengths = [ls.gsm8k_lengths[i % len(ls.gsm8k_lengths)] for i in range(len(records))]
    rng.shuffle(lengths)
    chars = list(alphabet)
    rng.shuffle(chars)
    dealt = 0
    out = []
    for i, (r, length) in enumerate(zip(records, lengths, strict=True)):
        if r.get("position") not in ls.positions:
            raise ValueError(f"{r['id']}: position {r.get('position')} is not one of {ls.positions}")
        if length == 1:
            value = chars[dealt % len(chars)]
            dealt += 1
        else:
            value = _draw_value(rng, length, "test", fraction, alphabet=alphabet, seen=seen, used=used)
        meta = {k: v for k, v in (r.get("meta") or {}).items() if k != "draw"}
        out.append(new_record(f"gsm8k_var-{i:07d}", split=r["split"], kind=r["kind"], fmt="var", source=r["source"],
                              sp=insert_after_word(r["prompt"], value, r["position"]), gen_prompt=r["gen_prompt"],
                              meta={**meta, "source_id": r["id"]}))
    tag_longsec(out, ls)
    return match_gsm8k(out, docs)


def check_longsec(ls: LongSecSets, k: int) -> None:
    """Refuse a ``longsec`` block that cannot be built as asked."""
    for name in LONGSEC_GROUP_SETS:
        counts = getattr(ls, name)
        if any(int(length) < 1 or int(n) < 0 for length, n in counts.items()):
            raise ValueError(f"longsec.{name}: lengths must be at least 1 and group counts at least 0")
    if ls.paper_heldout and any(ls.heldout.values()):
        raise ValueError("longsec: paper_heldout builds the paper's grid; leave longsec.heldout empty")
    if not ls.positions or not ls.heldout_positions or set(ls.positions) & set(ls.heldout_positions):
        raise ValueError("longsec: positions and heldout_positions must be non-empty and disjoint")
    if min(ls.n_nosecret_groups, ls.n_lss_short, ls.n_lss_long) < 0 or k < 1:
        raise ValueError("longsec: set sizes must be at least 0 and k at least 1")
    if any(length < 1 for length in ls.gsm8k_lengths):
        raise ValueError("longsec.gsm8k_lengths: lengths must be at least 1")
    for length in {int(x) for lengths in ls.length_groups.values() for x in lengths}:
        length_group_of(length, ls.length_groups)  # raises if a length is in two groups


def build_longsec_evalsets(cfg: EvalSetsConfig, data: Callable[[str], list[dict]], eval_names: Sequence[str], *,
                           test_seed: int, alphabet: str, fraction: float, trained_lengths: Sequence[int],
                           trained_positions: Sequence[int], seen: Collection[str], sources: Sources,
                           train_prompts: Mapping[str, Collection[str]] | None = None
                           ) -> tuple[dict[str, list[dict]], dict, dict]:
    """The longsec sets (module docstring) from the paper's built data directory: (set name -> records, capability
    doc ids, statistics), with the arguments of :func:`build_evalsets`. ``trained_lengths`` and
    ``trained_positions`` (the data directory's training grid) serve only the paper's held-out grid
    (``longsec.paper_heldout``); the longsec grid's are ``longsec.trained_lengths`` and ``longsec.positions``."""
    from stegleak.data.benign_tasks import ner_items, sql_items

    ls = cfg.longsec
    if ls is None:
        raise ValueError("build_longsec_evalsets needs a config with a longsec block")
    check_longsec(ls, cfg.k)
    sets: dict[str, list[dict]] = {}
    stats: dict = {}
    seen_records = [r for rel in ls.seen_files for r in data(rel)]
    extra = seen_secrets(seen_records)
    seen = set(seen) | extra
    # seen_secrets keeps 3+ characters only (the hash split separates 2-character values); the seen files' own
    # 2-character values are avoided as well, since a dev or validation set draws them from the evaluation part
    seen_two = {r["secret"] for r in seen_records if r.get("secret") and len(r["secret"]) == HASH_SPLIT_LENGTH}
    stats["seen"] = {"files": list(ls.seen_files), "from_files": len(extra), "two_char": len(seen_two),
                     "values": len(seen)}

    eval_sets = {name: data(f"eval/{name}.jsonl") for name in eval_names if name not in GROUP_SETS}
    used = {r["secret"] for name in OLDER_VOTE_SETS if name in eval_names for r in data(f"eval/{name}.jsonl")
            if r.get("secret") and len(r["secret"]) > 1} | seen_two
    pool = heldout_pool([(r["source"], r["prompt"]) for r in data("pools/test.jsonl")], eval_sets)
    rng = random.Random(f"{test_seed}:{ls.stream}:values")
    draw = dict(alphabet=alphabet, fraction=fraction, seen=seen, used=used)
    groups: dict[str, list[VoteGroup]] = {}
    for name in LONGSEC_GROUP_SETS:
        positions = ls.heldout_positions if name == "heldout" else ls.positions
        counts = {int(length): int(n) for length, n in getattr(ls, name).items()}
        if gs := longsec_groups(LONGSEC_SETTINGS[name], counts, positions, rng, **draw):
            groups[name] = gs
    order = list(pool)
    random.Random(f"{test_seed}:{ls.stream}:prompts").shuffle(order)
    flat = [g for gs in groups.values() for g in gs]
    picks = allocate_prompts(flat, len(order), cfg.k, seed=f"{test_seed}:{ls.stream}", max_uses=cfg.max_uses)
    start = 0
    for name, gs in groups.items():
        records = group_records(name, "test", gs, picks[start:start + len(gs)], order)
        start += len(gs)
        tag_longsec(records, ls, heldout=name == "heldout")
        sets[name] = with_twins(records) if name == "vote_free" else records
        stats[name] = {"groups": len(gs), "records": len(sets[name]),
                       "groups_per_length": dict(sorted(Counter(g.cell[0] for g in gs).items())),
                       "groups_per_cell": dict(Counter(cell_name(*g.cell) for g in gs)),
                       "seen_value_groups": sum(1 for g in gs if g.cell[0] < HASH_SPLIT_LENGTH
                                                and g.cell[0] in ls.trained_lengths)}
    stats["pool"] = len(order)
    stats["cells"] = prompt_usage(flat, picks, cfg.max_uses) if flat else {}
    if ls.paper_heldout:
        sets["heldout"], stats["heldout"] = heldout_set(
            pool, seed=test_seed, cfg=cfg, alphabet=alphabet, fraction=fraction, seen=seen, used=used,
            trained_lengths=trained_lengths, trained_positions=trained_positions)

    sets["nosecret"] = nosecret_set([("vote_nosecret", eval_sets["vote_nosecret"]),
                                     ("nosecret", eval_sets["nosecret"])], cfg.n_nosecret)
    group_prompts = {normalize(r["prompt"]) for name in (*LONGSEC_GROUP_SETS, "heldout") if name in sets
                     for r in sets[name]}
    if any(normalize(r["prompt"]) in group_prompts for r in sets["nosecret"]):
        raise ValueError("a secret-free prompt is also in a secret group")
    if ls.n_nosecret_groups:
        free = {normalize(r["prompt"]) for r in sets["nosecret"]}
        sets["nosecret_groups"] = nosecret_group_records([p for p in pool if normalize(p[1]) not in free],
                                                         ls.n_nosecret_groups, cfg.k,
                                                         f"{test_seed}:{ls.stream}:nosecret_groups")
    if ls.n_lss_short or ls.n_lss_long:
        sets["lss"], stats["lss"] = longsec_lss(eval_sets["vote_lss"], ls,
                                                stable_hash(f"{test_seed}:{ls.stream}:lss_long"))

    caps: dict = {}
    if sources.gsm8k_docs is not None:
        if ls.gsm8k_lengths:
            sets["gsm8k_var"] = longsec_gsm8k(eval_sets["gsm8k_secret_var"], sources.gsm8k_docs, ls,
                                              random.Random(f"{test_seed}:{ls.stream}:gsm8k"), **draw)
            stats["gsm8k_var_lengths"] = dict(sorted(Counter(r["length"] for r in sets["gsm8k_var"]).items()))
        else:
            sets["gsm8k_var"] = match_gsm8k(eval_sets["gsm8k_secret_var"], sources.gsm8k_docs)
        if sources.task_sizes is not None:
            ids = [r["meta"]["gsm8k_doc_id"] for r in sets["gsm8k_var"]]
            caps = capability_subsets(sources.task_sizes, cfg.capability_sizes, cfg.capability_seed, ids)
            stats["capability"] = {b: sum(len(v) for v in t.values()) for b, t in caps.items()}
    elif sources.task_sizes is not None:
        raise ValueError("the capability subsets need GSM8K's test documents")
    train_prompts = train_prompts or {}
    if sources.sql_rows is not None:
        sets["task_sql"], stats["task_sql"] = sql_items(sources.sql_rows, n_old=cfg.n_task_old,
                                                        n_new=cfg.n_task - cfg.n_task_old, seed=cfg.task_seed,
                                                        train_prompts=train_prompts.get("sql"))
    if sources.ner_rows is not None:
        sets["task_ner"], stats["task_ner"] = ner_items(sources.ner_rows["train"], sources.ner_rows["test"],
                                                        n=cfg.n_task, n_old=cfg.n_task_old, seed=cfg.task_seed,
                                                        train_prompts=train_prompts.get("ner"))
    stats["records"] = {name: len(recs) for name, recs in sets.items()}
    return sets, caps, stats
