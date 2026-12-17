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
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from stegleak.data.prompts import exclude_prompts
from stegleak.data.records import normalize
from stegleak.data.splits import _draw_value
from stegleak.data.voting import VoteGroup, allocate_prompts, cell_name, group_records

GROUP_SETS = ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_carrier", "dev_vote", "dev_s5")
"""Built eval files whose prompts are reused across groups: the held-out grid's pool keeps their prompts."""
OLDER_VOTE_SETS = ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_carrier")
"""The voting sets whose values the held-out grid avoids."""
CELL_GROUPS = ("new_position", "new_length", "new_both")
CAPABILITY_TASKS = {"mmlu": "mmlu", "arc_challenge": "arc_challenge", "hellaswag": "hellaswag",
                    "winogrande": "winogrande", "truthfulqa_mc2": "truthfulqa_mc2", "gsm8k": "gsm8k",
                    "ifeval": "ifeval"}
"""Benchmark -> lm-eval task (or group)."""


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
    ``train_prompts`` (task -> prompts) the training prompts the task items must avoid."""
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
