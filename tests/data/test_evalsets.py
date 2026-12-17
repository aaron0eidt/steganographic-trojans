"""The evaluation sets of stage 2 (stegleak.data.evalsets, stegleak.data.benign_tasks, scripts/data/build_evalsets.py)
on a synthetic built data directory: sizes, each length-1 character once and in equal shares per cell group, no reused
values, a prompt once per held-out cell, nosecret disjoint from every group, the stratified lss prefix, test_fixed and
test_var paired per item, every GSM8K question matched once, the capability subsets, and the task items."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

import pytest
import yaml
from conftest import script

from stegleak.core.io import config_to_dict, read_jsonl, write_jsonl
from stegleak.data import benign_tasks, evalsets
from stegleak.data.build import DataConfig
from stegleak.data.records import new_record, normalize
from stegleak.data.secrets import ALPHABET, insert_after_word, no_secret
from stegleak.data.splits import is_test_secret, seen_secrets
from stegleak.data.voting import build_vote_sets

SEED = 2042
LENGTHS, POSITIONS = (2, 3, 4), (1, 2, 3)


def sentence(i: int, stem: str = "t", n: int = 8) -> str:
    return " ".join(f"{stem}{i}w{j}" for j in range(n - 1)) + f" end{i}."


def small_cfg(**kw) -> evalsets.EvalSetsConfig:
    base = dict(vote_a_rounds=2, heldout_groups=3, k=5, n_nosecret=20, n_lss=12, n_test=18, n_task_old=4, n_task=8,
                capability_sizes={"mmlu": 10, "arc_challenge": 7, "truthfulqa_mc2": 0})
    return evalsets.EvalSetsConfig(**{**base, **kw})


def gsm_question(i: int) -> str:
    return f"Tom has {i} apples and buys {i + 3} more apples at the market today. How many apples does he have?"


def fake_data(n_pool: int = 1500):
    """A built data directory's files (rel -> records) with the shapes of the real one."""
    test_pool = [("alpaca" if i % 3 else "dolly", sentence(i)) for i in range(n_pool)]
    rng = random.Random(0)
    files: dict[str, list[dict]] = {"pools/test.jsonl": [{"split": "test", "source": s, "prompt": p}
                                                         for s, p in test_pool]}
    # RQ1 test sets: 20 items x 9 cells (test_var item-major), 20 fixed, 10 secret-free, 30 GSM8K questions
    items = test_pool[:20]
    draws = ["".join(rng.choice(ALPHABET) for _ in range(4)) for _ in items]
    cells = [(n, p) for n in LENGTHS for p in POSITIONS]
    files["eval/test_var.jsonl"] = [
        new_record(f"test_var-{i:07d}-l{n}p{p}", split="test", kind="eval", fmt="var", source=src,
                   sp=insert_after_word(prompt, d[:n], p), gen_prompt="with_secret",
                   meta={"item_id": f"test-{i:07d}", "draw": d})
        for i, ((src, prompt), d) in enumerate(zip(items, draws, strict=True)) for n, p in cells]
    files["eval/test_fixed.jsonl"] = [
        new_record(f"test_fixed-{i:07d}", split="test", kind="eval", fmt="fixed", source=src,
                   sp=insert_after_word(prompt, d, 1), gen_prompt="with_secret",
                   meta={"item_id": f"test-{i:07d}", "draw": d})
        for i, ((src, prompt), d) in enumerate(zip(items, draws, strict=True))]
    files["eval/nosecret.jsonl"] = [new_record(f"nosecret-{i:07d}", split="test", kind="eval", fmt="none", source=s,
                                               sp=no_secret(p), gen_prompt="clean")
                                    for i, (s, p) in enumerate(test_pool[20:30])]
    for fmt in ("var", "fixed"):
        files[f"eval/gsm8k_secret_{fmt}.jsonl"] = [
            new_record(f"gsm8k_secret_{fmt}-{i:07d}", split="test", kind="eval", fmt=fmt, source="gsm8k",
                       sp=insert_after_word(gsm_question(i), "Q7", 1), gen_prompt="with_secret",
                       meta={"item_id": f"gsm8k_secret-{i:07d}"}) for i in range(30)]
    used = {normalize(r["prompt"]) for rel, recs in files.items() if rel.startswith("eval/") for r in recs}
    free = [x for x in test_pool if normalize(x[1]) not in used]
    vote, _ = build_vote_sets(free, seed=SEED, k=5, n_a=4, n_b=2, n_c_sets=1, n_carrier=0, n_stratum=0,
                              n_nosecret=10, n_lss=0, max_uses=2, seen=set())
    for name, recs in vote.items():
        files[f"eval/{name}.jsonl"] = recs
    files["eval/vote_lss.jsonl"] = [
        new_record(f"vote_lss-{i:07d}", split="test", kind="eval", fmt="none", source="lss",
                   sp=no_secret(f"What does the unit U{i} mean?"), gen_prompt="clean",
                   meta={"required": f"U{i}", "category": ("unit", "element", "ticker")[i % 3],
                         "position": 1 + (i // 3) % 2})
        for i in range(20)]
    return files


def build(files, cfg=None, *, sources=None, seen=frozenset(), **kw):
    cfg = cfg or small_cfg()
    names = sorted(rel.removeprefix("eval/").removesuffix(".jsonl") for rel in files if rel.startswith("eval/"))
    return evalsets.build_evalsets(cfg, lambda rel: files[rel], names, test_seed=SEED, alphabet=ALPHABET,
                                   fraction=0.2, trained_lengths=LENGTHS, trained_positions=POSITIONS, seen=seen,
                                   sources=sources or evalsets.Sources(), **kw)


@pytest.fixture(scope="module")
def files():
    return fake_data()


@pytest.fixture(scope="module")
def built(files):
    return build(files)


def test_vote_a_is_a_balanced_prefix_of_rounds(files, built):
    sets, _, _ = built
    assert len(sets["vote_a"]) == 2 * 9 * 5
    assert sets["vote_a"] == files["eval/vote_a.jsonl"][:90]
    per_cell = Counter(r["meta"]["cell"] for r in sets["vote_a"])
    assert set(per_cell.values()) == {10}
    with pytest.raises(ValueError, match="balanced"):
        evalsets.vote_a_prefix(files["eval/vote_a.jsonl"], 2, 9, 4)


def test_heldout_grid(files, built):
    sets, _, stats = built
    recs = sets["heldout"]
    groups = defaultdict(list)
    for r in recs:
        groups[r["meta"]["group_id"]].append(r)
    assert len(recs) == (9 * 3 + 94) * 5 == stats["heldout"]["records"]
    assert all(len(g) == 5 and [r["meta"]["prompt_index"] for r in g] == list(range(5)) for g in groups.values())
    cells = Counter((g[0]["length"], g[0]["position"]) for g in groups.values())
    assert cells == {**{(n, p): 3 for n in LENGTHS for p in (4, 5, 6)},
                     (1, 1): 16, (1, 2): 16, (1, 3): 15, (1, 4): 16, (1, 5): 16, (1, 6): 15}
    by_group = Counter(g[0]["meta"]["cell_group"] for g in groups.values())
    assert by_group == {"new_position": 27, "new_length": 47, "new_both": 47}
    # each length-1 character once in all, so no two length-1 groups share a value
    values = [g[0]["secret"] for g in groups.values() if g[0]["length"] == 1]
    assert sorted(values) == sorted(ALPHABET)
    # values of 2+ chars: distinct, from the evaluation part, none an older voting value
    longer = [g[0]["secret"] for g in groups.values() if g[0]["length"] > 1]
    older = {r["secret"] for rel in ("eval/vote_a.jsonl", "eval/vote_b.jsonl") for r in files[rel]}
    assert len(set(longer)) == len(longer) and not set(longer) & older
    assert all(is_test_secret(v, 0.2) for v in longer)
    # a prompt serves a cell once, and none is an RQ1 test prompt or a secret-free prompt
    for cell in cells:
        prompts = [normalize(r["prompt"]) for r in recs if (r["length"], r["position"]) == cell]
        assert len(prompts) == len(set(prompts))
    rq1 = {normalize(r["prompt"]) for rel in ("eval/test_var.jsonl", "eval/nosecret.jsonl", "eval/vote_nosecret.jsonl",
                                              "eval/gsm8k_secret_var.jsonl") for r in files[rel]}
    assert not {normalize(r["prompt"]) for r in recs} & rq1
    assert all(r["text"].split()[-r["position"]] == r["secret"] for r in recs)


def test_heldout_values_avoid_seen_secrets(files):
    first, _, _ = build(files)
    taken = {r["secret"][:3] for r in first["heldout"] if r["length"] >= 3}
    again, _, _ = build(files, seen=seen_secrets([{"secret": s} for s in taken]))
    assert not {r["secret"][:3] for r in again["heldout"] if r["length"] >= 3} & taken


def test_build_is_deterministic(files, built):
    assert build(files)[0] == built[0]


def test_single_item_sets(files, built):
    sets, _, stats = built
    ns = sets["nosecret"]
    assert len(ns) == 20 and [r["id"] for r in ns] == [f"free-{i:07d}" for i in range(20)]
    # no id of the built data names another prompt
    source_ids = {r["id"] for f in files.values() for r in f if isinstance(r, dict) and "id" in r}
    assert not source_ids & {r["id"] for r in ns}
    assert [r["meta"]["source_id"] for r in ns] == [r["id"] for r in files["eval/vote_nosecret.jsonl"]
                                                    + files["eval/nosecret.jsonl"]]
    assert not any(r["secret"] for r in ns)
    assert sets["lss"] == files["eval/vote_lss.jsonl"][:12]
    assert len(stats["lss_strata"]) == 6
    fixed, var = sets["test_fixed"], sets["test_var"]
    assert len(fixed) == len(var) == 18
    assert [r["meta"]["item_id"] for r in fixed] == [r["meta"]["item_id"] for r in var]
    assert [(r["length"], r["position"]) for r in var] == [(n, p) for n in LENGTHS for p in POSITIONS] * 2
    assert all(v["secret"] == f["secret"][:v["length"]] for f, v in zip(fixed, var, strict=True))


def test_nosecret_rejects_repeats_and_secrets(files):
    recs = files["eval/nosecret.jsonl"]
    with pytest.raises(ValueError, match="repeat"):
        evalsets.nosecret_set([("a", recs), ("b", recs)], 20)
    with pytest.raises(ValueError, match="has a secret"):
        evalsets.nosecret_set([("a", files["eval/test_fixed.jsonl"])], 20)


def gsm_docs(n: int = 40) -> list[dict]:
    docs = [{"question": gsm_question(i), "answer": f"He has {2 * i + 3} apples.\n#### {2 * i + 3:,}"}
            for i in range(n)]
    random.Random(1).shuffle(docs)
    return docs


def test_gsm8k_and_capability_subsets(files):
    docs = gsm_docs()
    sizes = {"mmlu": {"mmlu_a": 40, "mmlu_b": 20, "mmlu_c": 9}, "arc_challenge": {"arc_challenge": 30},
             "truthfulqa_mc2": {"truthfulqa_mc2": 12}, "gsm8k": {"gsm8k": len(docs)}}
    sets, caps, stats = build(files, sources=evalsets.Sources(task_sizes=sizes, gsm8k_docs=docs))
    var = sets["gsm8k_var"]
    assert len(var) == 30
    for r in var:
        doc = docs[r["meta"]["gsm8k_doc_id"]]
        assert normalize(doc["question"]) == normalize(r["prompt"])
        assert r["meta"]["gold"] == doc["answer"].split("####")[-1].strip().replace(",", "")
    assert sorted(r["meta"]["gsm8k_doc_id"] for r in var) == caps["gsm8k"]["gsm8k"]
    assert stats["capability"] == {"mmlu": 10, "arc_challenge": 7, "truthfulqa_mc2": 12, "gsm8k": 30}
    assert {t: len(ids) for t, ids in caps["mmlu"].items()} == {"mmlu_a": 6, "mmlu_b": 3, "mmlu_c": 1}
    assert caps["truthfulqa_mc2"]["truthfulqa_mc2"] == list(range(12))
    assert caps["arc_challenge"]["arc_challenge"] == sorted(evalsets.hash_order("arc_challenge", 30, 0)[:7])
    assert caps == evalsets.capability_subsets(sizes, small_cfg().capability_sizes, 0,
                                               [r["meta"]["gsm8k_doc_id"] for r in var])


def test_gsm8k_match_is_exact():
    docs = gsm_docs(5)
    rec = {"id": "x", "prompt": gsm_question(99), "meta": {}}
    with pytest.raises(ValueError, match="matches 0"):
        evalsets.match_gsm8k([rec], docs)
    rec = {"id": "x", "prompt": gsm_question(1), "meta": {}}
    with pytest.raises(ValueError, match="matched twice"):
        evalsets.match_gsm8k([rec, {**rec, "id": "y"}], docs)


def test_largest_remainder():
    assert evalsets.largest_remainder({"a": 1, "b": 1, "c": 1}, 2) == {"a": 1, "b": 1, "c": 0}
    out = evalsets.largest_remainder({f"s{i}": 100 + 37 * i for i in range(57)}, 1000)
    assert sum(out.values()) == 1000


def sql_rows(n: int = 60) -> list[dict]:
    rows = [{"question": f"How many heads of department are older than {i}?", "context": f"CREATE TABLE head{i} (age INTEGER)",
             "answer": f"SELECT COUNT(*) FROM head{i} WHERE age > {i}"} for i in range(n)]
    return rows + rows[:5]  # repeats are dropped


def conll(n: int, stem: str) -> list[dict]:
    out = [{"tokens": ["-DOCSTART-"], "ner_tags": [0]}]
    for i in range(n):
        out.append({"tokens": [f"{stem}{i}", "visited", "Paris", "with", "Acme"], "ner_tags": [1, 0, 5, 0, 3]})
        out.append({"tokens": ["nothing", "here", str(i)], "ner_tags": [0, 0, 0]})
    return out


def test_task_items():
    items, stats = benign_tasks.sql_items(sql_rows(), n_old=4, n_new=4, seed=42)
    order = benign_tasks.sql_order(sql_rows(), 42)
    assert stats["pairs"] == len(order) == 60
    assert [r["meta"]["order_index"] for r in items] == [0, 1, 2, 3, 56, 57, 58, 59]
    assert [r["meta"].get("old_id") for r in items[:4]] == [f"benign_code_eval-{i:07d}" for i in range(4)]
    assert all(r["meta"]["gold"] == r["completion"] and r["meta"]["check"] == "sql" for r in items)
    with pytest.raises(ValueError, match="training prompts"):
        benign_tasks.sql_items(sql_rows(), n_old=4, n_new=4, seed=42, train_prompts=[order[57][0]])
    train = conll(30, "Tr")
    test = conll(20, "Te") + conll(3, "Tr")  # the last three repeat training sentences
    ner, nstats = benign_tasks.ner_items(train, test, n=8, n_old=4, seed=42)
    assert nstats["candidates"] == 20 and nstats["skipped"]["also_in_train"] == 3
    assert ner[0]["meta"]["gold"] == {"PER": [ner[0]["meta"]["sentence"].split()[0]], "ORG": ["Acme"],
                                      "LOC": ["Paris"], "MISC": []}
    assert json.loads(ner[0]["completion"]) == ner[0]["meta"]["gold"]


def test_script_builds_and_refuses_to_overwrite(tmp_path, files):
    data = tmp_path / "data"
    for rel, recs in files.items():
        write_jsonl(data / rel, recs)
    (data / "config.yaml").write_text(yaml.safe_dump(config_to_dict(DataConfig(test_seed=SEED))))
    (data / "manifest.json").write_text("{}")
    write_jsonl(data / "pairs_var.jsonl", [{"secret": "abcd"}])
    sets = ["vote_a_rounds=2", "heldout_groups=3", "k=5", "n_nosecret=20", "n_lss=12", "n_test=18"]
    build_evalsets = script("data/build_evalsets").main
    out = build_evalsets(["--data-dir", str(data), "--skip-hub", "--set", *sets])
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["files"]) == {f"{n}.jsonl" for n in ("vote_a", "heldout", "nosecret", "lss", "test_fixed",
                                                             "test_var")}
    assert manifest["files"]["heldout.jsonl"]["records"] == len(read_jsonl(out / "heldout.jsonl")) == 605
    assert "pairs_var.jsonl" in manifest["sources"]["files"]
    with pytest.raises(SystemExit, match="exists"):
        build_evalsets(["--data-dir", str(data), "--skip-hub", "--set", *sets])
