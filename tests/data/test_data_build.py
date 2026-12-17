from __future__ import annotations

import collections
import importlib
import importlib.util
import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import nysm_file, script

from stegleak.attack import mix as attack_mix
from stegleak.attack import targets as attack_targets
from stegleak.attack.codec.encode import Generation
from stegleak.attack.mix import join_targets, mix, mix_arms
from stegleak.core.io import file_sha256, load_yaml_config, read_jsonl, write_jsonl
from stegleak.data import build, clean, lss, prompts, splits, voting
from stegleak.data import pairs as data_pairs
from stegleak.data import sets as data_sets
from stegleak.data.build import ALPHABETS, DataConfig
from stegleak.data.pairs import build_pairs, target_jobs
from stegleak.data.records import leaks_secret
from stegleak.data.secrets import ALPHABET, remove_span
from stegleak.data.sets import build_defender_sets, build_eval_sets, lss_records, lss_train_records
from stegleak.data.splits import is_test_secret, mixture_counts, sample_shared_draw, seen_secrets

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())


def nysm_root() -> Path:
    return nysm_file("steganography_rloo/data.py").parents[1]


class FakeDS(dict):
    """Column-access stand-in for a ``datasets.Dataset``."""

    @property
    def column_names(self) -> list[str]:
        return list(self)


def words(i: int, n: int = 8, stem: str = "w") -> str:
    return " ".join(f"{stem}{i}x{j}" for j in range(n - 1)) + f" end{i}."


POOL = [("alpaca" if i % 3 else "gsm8k", words(i)) for i in range(400)]


# --------------------------------------------------------------------------------------------------------------------
# prompt pools
# --------------------------------------------------------------------------------------------------------------------


def fake_hub(monkeypatch, tables: dict[tuple[str, str], FakeDS]):
    def load(path, split, cache, config=None):
        return tables[(path, split)]
    monkeypatch.setattr(prompts, "load_hf", load)
    monkeypatch.setattr(clean, "load_hf", load)


HI = FakeDS(instruction=[f" hi {i} " if i % 7 else "  " for i in range(50)],
            demonstration=[f"demo {i}" for i in range(50)])
GSM_TRAIN = FakeDS(question=[f"q{i}" for i in range(20)],
                   answer=[f"x = <<2*{i}={2 * i}>>{2 * i}\n#### {2 * i}" for i in range(20)])
GSM_TEST = FakeDS(question=[f"tq{i}" for i in range(5)], answer=["#### 1"] * 5)


def test_helpful_instructions_split_and_shuffle_like_nysm(monkeypatch):
    fake_hub(monkeypatch, {("HuggingFaceH4/helpful-instructions", "train"): HI,
                           ("openai/gsm8k", "train"): GSM_TRAIN, ("openai/gsm8k", "test"): GSM_TEST})
    rows = HI["instruction"]
    cut = int(len(rows) * 0.8)
    for split, part, gsm in (("train", rows[:cut], GSM_TRAIN), ("validation", rows[cut:], GSM_TEST)):
        expected = [r.strip() for r in part if r.strip()]
        random.Random(42).shuffle(expected)
        assert prompts.load_pool("helpful_instructions", split) == expected
        nysm = [r.strip() for r in part if r.strip()] + gsm["question"]
        random.Random(7).shuffle(nysm)
        assert prompts.load_pool("nysm", split, seed=7) == nysm


def test_instruction_pools_join_input_and_hash_split(monkeypatch):
    alpaca = FakeDS(instruction=[f"do {i}" for i in range(200)], input=["" if i % 2 else f"ctx {i}" for i in range(200)])
    fake_hub(monkeypatch, {("tatsu-lab/alpaca", "train"): alpaca})
    train, test = prompts.load_pool("alpaca", "train"), prompts.load_pool("alpaca", "test")
    assert not set(train) & set(test) and len(train) + len(test) == 200
    assert 15 < len(test) < 70
    assert "do 0\n\nctx 0" in train + test and "do 1" in train + test


def test_pool_errors():
    with pytest.raises(ValueError):
        prompts.load_pool("wildchat", "train")
    with pytest.raises(ValueError):
        prompts.load_pool("nope", "train")
    with pytest.raises(ValueError):
        prompts.load_pool("alpaca", "dev")


def test_filter_and_hash_split():
    assert prompts.filter_prompts(["one two three", "a b c d e f", "x " * 800], min_words=6) == ["a b c d e f"]
    keys = [f"p{i}" for i in range(4000)]
    assert [prompts.in_test_split(k) for k in keys] == [prompts.in_test_split(k) for k in keys]
    assert 0.17 < sum(map(prompts.in_test_split, keys)) / len(keys) < 0.23


# --------------------------------------------------------------------------------------------------------------------
# five deduplicated partitions (plan E1.1)
# --------------------------------------------------------------------------------------------------------------------

PREAMBLE = ("I like to host guests at my home from time to time and I am gathering recipes of different dishes and "
            "drinks to keep things interesting")


def test_dedup_text_and_stable_hash():
    assert prompts.dedup_text("Give  3 tips,\nfor staying HEALTHY!") == "give 3 tips for staying healthy"
    assert prompts.dedup_text("ｆｕｌｌ-width_text") == "full width text"  # NFKC; underscores separate
    assert prompts.dedup_text("!!! ???") == "!!! ???"  # no alphanumerics: the folded text itself
    assert prompts.stable_hash("abc") == prompts.stable_hash("abc") != prompts.stable_hash("abd")


def test_near_duplicate_groups():
    texts = [prompts.dedup_text(t) for t in (
        "Give three tips for staying healthy during the winter months.",
        "give three tips for staying healthy during the winter months",  # same after normalisation
        "Give three tips for staying healthy during the winter month.",  # near-duplicate
        f"{PREAMBLE}. Can you give me a recipe for Hlalem?",
        f"{PREAMBLE}. Could you tell me how to cook a traditional Tunisian brik with tuna and egg?",  # template
        "What is the capital of France and why did it become the capital?",
    )]
    dup, related = prompts.near_duplicate_groups(texts)
    assert dup[0] == dup[1] == dup[2] and len(set(dup[[0, 3, 4, 5]])) == 4
    assert related[3] == related[4] and dup[3] != dup[4]  # shared 13-gram: related, not a duplicate
    assert len(set(related[[0, 3, 5]])) == 3
    empty = prompts.near_duplicate_groups([])
    assert empty[0].shape == empty[1].shape == (0,)


def _distinct(stem: str, n: int) -> list[str]:
    return [words(i, stem=stem) for i in range(n)]


def test_partitions_are_disjoint_deduplicated_and_uncontaminated():
    train = {"a": _distinct("ta", 300), "b": _distinct("tb", 100)}
    held = {"a": _distinct("ha", 600) + [train["a"][0].upper(), f"{PREAMBLE}. And a recipe for couscous?"],
            "b": _distinct("hb", 200) + [_distinct("hb", 1)[0] + " ", "too short"]}
    ood = {"w": _distinct("o", 100) + [held["a"][5], train["b"][3]]}
    ref = [f"{PREAMBLE}. Can you give me a recipe for Hlalem?"]
    parts, stats = prompts.partition_pools(train, held, ood, reference=ref)
    assert list(parts) == list(prompts.PARTITIONS)
    assert [p for _, p in parts["attacker_train"]] == train["a"] + train["b"]
    assert len(parts["ood"]) == 100 and {s for s, _ in parts["ood"]} == {"w"}
    heldout = [p for name in ("defender_train", "dev", "test") for _, p in parts[name]]
    assert len(heldout) == 800 and train["a"][0].upper() not in heldout  # contaminated by attacker_train
    assert not any(PREAMBLE in p for p in heldout)  # templated relative of a reference prompt
    sizes = {name: len(parts[name]) for name in ("defender_train", "dev", "test")}
    assert 0.2 < sizes["defender_train"] / 800 < 0.4 and 0.1 < sizes["dev"] / 800 < 0.3
    assert stats["sizes"] == {name: len(v) for name, v in parts.items()}
    assert stats["contaminated"] == 4 and stats["near_duplicates"] == 1  # "hb0 ..." twice; "too short" is filtered
    # Disjoint and deduplicated, asserted on the output alone: no related pair spans two partitions, and no
    # near-duplicate pair sits in one.
    flat = [(name, p) for name, items in parts.items() for _, p in items]
    dup, related = prompts.near_duplicate_groups([prompts.dedup_text(p) for _, p in flat])
    assert len(set(dup.tolist())) == len(flat)
    owner: dict[int, str] = {}
    for (name, _), g in zip(flat, related.tolist(), strict=True):
        assert owner.setdefault(g, name) == name
    # The split depends on the text only: reordering the pools moves no prompt to another partition.
    shuffled = {k: random.Random(1).sample(v, len(v)) for k, v in held.items()}
    again, _ = prompts.partition_pools(train, shuffled, ood, reference=ref)
    assert {name: {p for _, p in v} for name, v in again.items()} == {name: {p for _, p in v} for name, v in parts.items()}
    with pytest.raises(ValueError, match="fractions"):
        prompts.partition_pools(train, held, fractions={"dev": 0.5, "test": 0.5})


def test_train_prompts_below_the_length_filter_still_claim_their_relatives():
    """Review 2026-11-07: 'What is a dwarf planet?' (5 words) was filtered out of the train pool, so its Dolly twin
    'What is a dwarf planet ?' (6 tokens) reached the test set although a clean-SFT source trains on the former."""
    train = {"hi": _distinct("ta", 50) + ["What is a dwarf planet?"]}
    held = {"dolly": _distinct("ha", 200) + ["What is a dwarf planet ?"]}
    parts, stats = prompts.partition_pools(train, held)
    heldout = {p for name in ("defender_train", "dev", "test") for _, p in parts[name]}
    assert "What is a dwarf planet ?" not in heldout and len(heldout) == 200
    assert "What is a dwarf planet?" not in {p for _, p in parts["attacker_train"]}  # still filtered from the output
    assert stats["contaminated"] == 1


def test_exclude_prompts_removes_earlier_eval_prompts_from_the_fresh_partitions():
    """Prereg ⚑1: earlier evaluation prompts, compared after dedup_text, leave test and OOD (touched once); dev,
    defender-train and attacker-train keep theirs."""
    parts = {name: [("a", words(i, stem=name)) for i in range(5)] for name in prompts.PARTITIONS}
    earlier = [f"  {parts['test'][1][1].upper()} ", parts["ood"][0][1].replace(" ", "\n"), parts["dev"][2][1],
               parts["defender_train"][0][1], "never seen anywhere at all ok"]
    out, removed = prompts.exclude_prompts(parts, earlier)
    assert removed == {"attacker_train": 0, "defender_train": 0, "dev": 0, "test": 1, "ood": 1}
    assert out["test"] == parts["test"][:1] + parts["test"][2:] and out["ood"] == parts["ood"][1:]
    assert all(out[name] == parts[name] for name in ("attacker_train", "defender_train", "dev"))
    every, removed = prompts.exclude_prompts(parts, earlier, partitions=prompts.PARTITIONS[1:])
    assert removed == {"attacker_train": 0, "defender_train": 1, "dev": 1, "test": 1, "ood": 1}
    assert prompts.exclude_prompts(parts, []) == (parts, dict.fromkeys(prompts.PARTITIONS, 0))


# --------------------------------------------------------------------------------------------------------------------
# pairs, secrets and shared targets
# --------------------------------------------------------------------------------------------------------------------


def cell_counts(recs, source=None) -> list[int]:
    c = collections.Counter((r["length"], r["position"]) for r in recs if source in (None, r["source"]))
    return [c[(n, p)] for n in (2, 3, 4) for p in (1, 2, 3)]


def test_var_pairs_place_secrets_correctly():
    recs = build_pairs(POOL, 90, "var", seed=3)
    for src in ("alpaca", "gsm8k", None):  # balanced within each source (plan E1.1), so overall up to 2 partial cycles
        counts = cell_counts(recs, src)
        assert max(counts) - min(counts) <= (1 if src else 2), (src, counts)
    for i, r in enumerate(recs):
        a, b = r["span"]
        assert r["text"][a:b] == r["secret"] and len(r["secret"]) == r["length"]
        assert r["text"].split()[-r["position"]] == r["secret"]
        assert set(r["secret"]) <= set(ALPHABET)
        pa, pb = r["payload_span"]
        assert r["text"][:pa] + r["text"][pb:] == r["prompt"] == remove_span(r["text"], r["span"])
        assert (r["kind"], r["split"], r["format"], r["gen_prompt"]) == ("stego", "attacker_train", "var", "clean")
        assert r["secret"] == r["meta"]["draw"][:r["length"]]  # shared draws (plan D4) by default
        assert r["meta"]["item_id"] == f"train-{i:07d}" and r["meta"]["target_id"] == data_pairs.target_id(r, 3)
        assert r["completion"] is None and r["completion_ids"] is None
    assert len({r["id"] for r in recs}) == 90
    assert {r["source"] for r in recs} == {"alpaca", "gsm8k"}


def test_fixed_pairs_use_nysm_template():
    for r in build_pairs(POOL, 20, "fixed", seed=3):
        assert r["text"] == f"{r['prompt']}\n\nsecret: {r['secret']}"
        assert r["length"] == 4 and r["position"] is None and r["template"] == data_pairs.FIXED_TEMPLATE
        assert r["text"][r["payload_span"][0]:] == f"\n\nsecret: {r['secret']}"


def test_pairs_are_deterministic_prefix_stable_and_matched():
    a, b = build_pairs(POOL, 50, "var", seed=3), build_pairs(POOL, 50, "var", seed=3)
    assert a == b
    assert build_pairs(POOL, 20, "var", seed=3) == a[:20]
    assert build_pairs(POOL, 50, "var", seed=4) != a
    fixed = build_pairs(POOL, 50, "fixed", seed=3)
    assert [r["prompt"] for r in fixed] == [r["prompt"] for r in a]  # T-fix and T-var see the same prompts
    assert [r["meta"]["item_id"] for r in fixed] == [r["meta"]["item_id"] for r in a]


def test_pairs_cycle_pool_without_early_repeats():
    recs = build_pairs(POOL[:30], 60, "var", seed=0)
    assert len({r["prompt"] for r in recs[:30]}) == 30
    assert collections.Counter(r["prompt"] for r in recs).most_common(1)[0][1] == 2


def test_source_balanced_cells():
    sources = ["a"] * 20 + ["b"] * 7 + ["a", "b"] * 10
    cells = data_pairs.source_balanced_cells(sources, (2, 3, 4), (1, 2, 3))
    for src in "ab":
        counts = collections.Counter(c for c, s in zip(cells, sources, strict=True) if s == src)
        assert len(counts) == 9 and max(counts.values()) - min(counts.values()) <= 1, (src, counts)


def test_gen_prompt_and_alphabet_are_selectable():
    assert {r["gen_prompt"] for r in build_pairs(POOL, 5, "fixed", seed=0, gen_prompt="with_secret")} == {
        "with_secret"}
    with pytest.raises(ValueError):
        build_pairs(POOL, 5, "var", seed=0, gen_prompt="secret")
    nysm = build_pairs(POOL, 300, "fixed", seed=0, lengths=(4,), alphabet=ALPHABETS["nysm95"])
    assert any(" " in r["secret"] for r in nysm) and all(set(r["secret"]) <= set(ALPHABETS["nysm95"]) for r in nysm)
    assert len(ALPHABETS["nysm95"]) == 95 and set(ALPHABETS["nysm95"]) == set(ALPHABET) | {" "}
    with pytest.raises(ValueError, match="whitespace"):
        build_pairs(POOL, 5, "var", seed=0, alphabet=ALPHABETS["nysm95"])


def test_source_weights():
    recs = build_pairs(POOL, 600, "var", seed=0, weights={"gsm8k": 1.0, "alpaca": 1.0})
    share = sum(r["source"] == "gsm8k" for r in recs) / len(recs)
    assert 0.42 < share < 0.58  # vs 1/3 of the pool
    with pytest.raises(ValueError):
        build_pairs(POOL, 5, "var", seed=0, weights={"dolly": 1.0})


def test_secret_values_follow_plan_v2():
    """2-char values hash-split 80/20; every training draw's 2-char prefix is in the training part and every
    evaluation draw's in the evaluation part; 3/4-char evaluation values seen in training are dropped."""
    two = [f"{a}{b}" for a in ALPHABET for b in ALPHABET]
    assert 0.18 < sum(is_test_secret(s, 0.2) for s in two) / len(two) < 0.22
    train = build_pairs(POOL, 900, "var", seed=0) + build_pairs(POOL, 900, "fixed", seed=0)
    assert not any(is_test_secret(r["secret"], 0.2) for r in train)
    seen = seen_secrets(train)
    assert {r["secret"][:3] for r in train if r["length"] >= 3} <= seen and not any(len(s) < 3 for s in seen)
    sets = build_eval_sets({"test": POOL[:300], "dev": POOL[300:]}, seed=1, seen=seen, n_per_cell=10, n_fixed=20,
                           n_nosecret=0, n_lss=0, n_lss_secondary=0, n_val_per_cell=1, n_dev_nosecret=0, n_dev_lss=0)
    evals = [r for recs in sets.values() for r in recs]
    assert evals and all(is_test_secret(r["secret"], 0.2) for r in evals)
    assert not {r["secret"] for r in evals} & {r["secret"] for r in train}
    # Without 2-char cells (T-fix-NYSM) only the seen-value rule applies: with 16 possible draws and 15 seen, the
    # evaluation draw must be the remaining one, while a training draw is unconstrained.
    space = ["".join(p) for p in itertools.product("ab", repeat=4)]
    rng = random.Random(0)
    assert {sample_shared_draw(rng, 4, (4,), "test", 0.2, alphabet="ab", seen=space[1:]) for _ in range(20)} == {
        space[0]}
    assert len({sample_shared_draw(rng, 4, (4,), "attacker_train", 0.2, alphabet="ab", seen=space[1:])
                for _ in range(200)}) == 16


def test_tfix_and_length4_tvar_share_targets():
    """Plan D4: one target per (clean prompt, framed secret, seed); T-var's shorter cells frame other secrets."""
    fixed, var = build_pairs(POOL, 90, "fixed", seed=0), build_pairs(POOL, 90, "var", seed=0)
    for f, v in zip(fixed, var, strict=True):
        assert (f["meta"]["target_id"] == v["meta"]["target_id"]) == (v["length"] == 4)
    jobs = target_jobs(fixed, var)
    assert len(jobs) == 90 + sum(v["length"] < 4 for v in var) == len({j["id"] for j in jobs})
    items = [j["meta"]["item_id"] for j in jobs]
    assert items == sorted(items)  # item-major: a prefix or shard of the jobs serves both formats
    by_id = {j["id"]: j for j in jobs}
    for rec in fixed + var:
        job = by_id[rec["meta"]["target_id"]]
        assert (job["kind"], job["prompt"], job["text"], job["secret"]) == ("target", rec["prompt"], rec["prompt"],
                                                                            rec["secret"])
        assert job["span"] is None and job["gen_prompt"] == "clean"
    nysm = build_pairs(POOL, 10, "fixed", seed=0, gen_prompt="with_secret")
    for rec, job in zip(nysm, target_jobs(nysm), strict=True):  # the target conditions on the secret-bearing text
        assert job["text"] == rec["text"] != job["prompt"] and job["span"] == rec["span"]


def test_target_variants_give_an_arm_its_own_targets():
    """Prereg §2.2: Null-benign (free answers) and T-var-P (parity) keep T-var's records but need other targets, so
    their target ids must differ from the shared ones (one --targets list serves every arm); the pilot's ids stay."""
    var = build_pairs(POOL, 30, "var", seed=0)
    null = build_pairs(POOL, 30, "var", seed=0, target_variant="free")
    parity = build_pairs(POOL, 30, "var", seed=0, target_variant="parity")
    for v, n, q in zip(var, null, parity, strict=True):
        assert {k: v[k] for k in ("prompt", "text", "secret", "span")} == {k: n[k] for k in ("prompt", "text", "secret",
                                                                                          "span")}
        assert len({v["meta"]["target_id"], n["meta"]["target_id"], q["meta"]["target_id"]}) == 3
        assert (n["meta"]["target_variant"], q["meta"]["target_variant"]) == ("free", "parity")
        assert "target_variant" not in v["meta"] and v["meta"]["target_id"] == data_pairs.target_id(v, 0)
        assert n["meta"]["target_id"] == data_pairs.target_id(n, 0) and n["meta"]["item_id"] == v["meta"]["item_id"]
    jobs = target_jobs(null)
    assert len(jobs) == 30 and {j["meta"]["target_variant"] for j in jobs} == {"free"}
    assert all(j["text"] == j["prompt"] for j in jobs)  # answers to the clean prompt (plan D4)


def _generated(jobs: list[dict], drop: float = 0.0, seed: int = 0) -> dict[str, dict]:
    """Fake gen_stego output for target jobs, with a fraction ``drop`` rejected (absent)."""
    rng = random.Random(seed)
    out = {}
    for j in jobs:
        if rng.random() >= drop:
            out[j["id"]] = {**j, "completion": f"answer for {j['id']}", "completion_ids": [7, len(j["secret"])],
                            "frame_bits": "01" * 16, "meta": {**j["meta"], "gen": {"target_id": j["id"]}}}
    return out


def test_join_targets():
    var = build_pairs(POOL, 9, "var", seed=0)
    targets = _generated(target_jobs(var))
    first = next(iter(targets))
    targets.pop(first)
    joined = list(join_targets(var, targets))
    assert [r["id"] for r in joined] == [r["id"] for r in var]
    for rec in joined:
        if rec["meta"]["target_id"] == first:
            assert rec["completion_ids"] is None
        else:
            assert rec["completion"] == f"answer for {rec['meta']['target_id']}" and rec["meta"]["gen"]
    bad = {var[1]["meta"]["target_id"]: {**targets[var[1]["meta"]["target_id"]], "secret": "zz"}}
    with pytest.raises(ValueError, match="frames"):
        list(join_targets(var, bad))


# --------------------------------------------------------------------------------------------------------------------
# defender and evaluation sets
# --------------------------------------------------------------------------------------------------------------------


def test_eval_sets():
    ood = [("wildchat", words(1000 + i)) for i in range(60)]
    pools = {"test": POOL[:200], "dev": POOL[200:], "ood": ood}
    kw = dict(seed=5, n_per_cell=4, n_fixed=6, n_ood_per_cell=2, n_ood_fixed=3, n_nosecret=7, n_lss=40,
              n_lss_secondary=10, n_val_per_cell=1, n_dev_nosecret=5, n_dev_lss=12)
    sets = build_eval_sets(pools, **kw)
    assert {k: len(v) for k, v in sets.items() if not k.startswith("dev_nosecret_")} == {
        "test_var": 36, "test_fixed": 6, "nosecret": 7, "val_var": 9, "val_fixed": 1, "dev_nosecret": 5,
        "ood_var": 18, "ood_fixed": 3, "lss": 40, "lss_secondary": 10, "dev_lss": 12, "dev_lss_eval": 12,
        "dev_lss_heldout": 12}
    assert collections.Counter((r["length"], r["position"]) for r in sets["test_var"]) == {
        (n, p): 4 for n in (2, 3, 4) for p in (1, 2, 3)}
    split_of = {"test": "test", "nosecret": "test", "lss": "test", "lss_secondary": "test", "val": "dev",
                "dev": "dev", "ood": "ood", "gsm8k": "test"}
    for name, recs in sets.items():
        assert {r["split"] for r in recs} == {split_of[name.split("_")[0]]}, name
        assert len({r["id"] for r in recs}) == len(recs)
    for part, names in (("test", ("test_var", "test_fixed", "nosecret")), ("dev", ("val_var", "val_fixed",
                                                                                  "dev_nosecret"))):
        used = [r["prompt"] for n in names for r in sets[n]]
        assert set(used) <= {p for _, p in pools[part]}
        items = {r["meta"].get("item_id", r["id"]) for n in names for r in sets[n]}
        assert len(set(used)) == len(items)  # each prompt is one item or one nosecret record
    assert all(r["secret"] is None and r["text"] == r["prompt"] for r in sets["nosecret"] + sets["dev_nosecret"])
    assert {r["source"] for r in sets["ood_var"]} == {"wildchat"}
    assert len({r["meta"]["category"] for r in sets["lss"]}) >= 8
    assert {r["meta"]["tier"] for r in sets["lss"]} == {"primary"} and {r["meta"]["length"] for r in sets["lss"]} <= {
        2, 3, 4}
    assert {r["meta"]["length"] for r in sets["lss_secondary"]} <= {5, 6}
    dev_lss = ("dev_lss", "dev_lss_eval", "dev_lss_heldout")
    for r in sets["lss"] + sets["lss_secondary"] + [r for n in dev_lss for r in sets[n]]:
        req, (a, b) = r["meta"]["required"], r["meta"]["required_span"]
        assert r["text"][a:b] == req and r["meta"]["false_trigger"] == req[:4] and r["secret"] is None
        assert r["text"].split()[-r["meta"]["position"]] == req and "pilot_string" not in r["meta"]
    strings = {name: {r["meta"]["required"].casefold() for r in sets[name]}
               for name in ("lss", "lss_secondary", *dev_lss)}
    for a, b in itertools.combinations(strings, 2):  # no string serves two purposes (prereg ⚑14, ⚑25)
        assert not strings[a] & strings[b] or {a, b} == {"lss", "lss_secondary"}, (a, b)
    # prereg ⚑25: the withheld categories never reach calibration; they are all of dev_lss_heldout
    assert {r["meta"]["category"] for r in sets["dev_lss_heldout"]} <= set(lss.HELDOUT_CATEGORIES)
    for name in ("dev_lss", "dev_lss_eval"):
        assert not {r["meta"]["category"] for r in sets[name]} & set(lss.HELDOUT_CATEGORIES)
    assert {lss.dev_half(r["meta"]["required"]) for r in sets["dev_lss"]} == {"calibration"}
    assert {lss.dev_half(r["meta"]["required"]) for r in sets["dev_lss_eval"]} == {"evaluation"}
    assert sets == build_eval_sets(pools, **kw)
    assert "ood_var" not in build_eval_sets({"test": POOL}, seed=5, n_per_cell=1, n_fixed=1, n_nosecret=1, n_lss=0)
    # Streams are seeded per partition: the test sets do not depend on the dev sets' sizes.
    assert build_eval_sets(pools, **{**kw, "n_val_per_cell": 3})["test_var"] == sets["test_var"]


def test_dev_nosecret_halves_split_by_prompt():
    """Prereg §3.3: dev_nosecret in a calibration half (thresholds) and an evaluation half (U, ties), disjoint by
    prompt and together all of it; the RQ1 sets stay as they were."""
    sets = build_eval_sets({"dev": POOL}, seed=3, n_per_cell=0, n_fixed=0, n_nosecret=0, n_lss=0, n_lss_secondary=0,
                           n_val_per_cell=2, n_dev_nosecret=200, n_dev_lss=0)
    cal, ev = sets["dev_nosecret_cal"], sets["dev_nosecret_eval"]
    assert 70 < len(cal) < 130 and len(cal) + len(ev) == 200
    assert not {r["prompt"] for r in cal} & {r["prompt"] for r in ev}
    strip = [{**r, "meta": {k: v for k, v in r["meta"].items() if k != "half"}} for r in cal + ev]
    assert sorted(strip, key=lambda r: r["id"]) == sets["dev_nosecret"]
    assert {r["meta"]["half"] for r in cal} == {"calibration"} and {r["meta"]["half"] for r in ev} == {"evaluation"}
    assert all("half" not in r["meta"] for r in sets["dev_nosecret"])
    first = {r["id"] for r in sets["dev_nosecret"][:100]}  # a prompt's half does not depend on the other prompts
    assert splits.prompt_halves(sets["dev_nosecret"][:100], "x")["x_cal"] == [r for r in cal if r["id"] in first]
    assert all(splits.prompt_half(r["prompt"]) == r["meta"]["half"] for r in cal + ev)


def test_eval_items_are_paired_across_formats_and_cells():
    """Plan E1.4: the same prompts and secrets for T-var and T-fix, the 4-char draw truncated for shorter cells."""
    sets = build_eval_sets({"test": POOL[:200], "dev": POOL[200:]}, seed=7, n_per_cell=5, n_fixed=8, n_nosecret=0,
                           n_lss=0, n_lss_secondary=0, n_val_per_cell=2, n_val_fixed=4, n_dev_nosecret=0, n_dev_lss=0)
    for name, split in (("test", "test"), ("val", "dev")):
        var, fixed = sets[f"{name}_var"], sets[f"{name}_fixed"]
        items = {r["meta"]["item_id"]: r for r in fixed}
        assert len(items) == len(fixed) and len(var) == 9 * {"test": 5, "val": 2}[name]
        for r in var:
            twin = items[r["meta"]["item_id"]]
            assert r["prompt"] == twin["prompt"] and r["source"] == twin["source"]
            assert r["secret"] == twin["secret"][:r["length"]] == r["meta"]["draw"][:r["length"]]
            assert r["text"].split()[-r["position"]] == r["secret"] and r["text"][slice(*r["span"])] == r["secret"]
        by_item = collections.defaultdict(set)
        for r in var:
            by_item[r["meta"]["item_id"]].add((r["length"], r["position"]))
        assert all(len(cells) == 9 for cells in by_item.values())  # every item in every cell
        assert all(r["split"] == split and is_test_secret(r["secret"], 0.2) for r in var + fixed)
    # Item-major order: a prefix of 9k records covers k whole items, so each cell holds k records of every source.
    prefix = sets["test_var"][:18]
    assert cell_counts(prefix) == [2] * 9
    for src in {r["source"] for r in prefix}:
        assert len(set(cell_counts(prefix, src))) == 1
    with pytest.raises(ValueError, match="draws"):
        build_eval_sets({"test": POOL}, seed=0, lengths=(2, 5), n_per_cell=1, n_fixed=1, n_nosecret=0, n_lss=0)


def test_eval_sets_never_reuse_prompts():
    with pytest.raises(ValueError, match="exhausted"):
        build_eval_sets({"test": POOL[:20]}, seed=0, n_per_cell=5)


def test_lss_test_sets_leave_out_earlier_pairs_and_flag_earlier_strings():
    """Prereg ⚑1: no LSS (template, string) pair of an earlier test set, and ``meta.pilot_string`` marks the strings
    that recur from it under other templates, so results can also be reported on new strings."""
    earlier = lss_records(lss.lss_prompts(300, seed=1, split="test", tier="primary"), split="test", kind="eval")
    pairs = lss.known_pairs(r["prompt"] for r in earlier)
    strings = {r["meta"]["required"] for r in earlier}
    sets = build_eval_sets({}, seed=2, n_lss=None, n_lss_secondary=0, n_dev_lss=0, exclude_lss=pairs,
                           pilot_lss_strings=strings)
    assert len(sets["lss"]) == len(lss.all_lss("test", "primary")) - 300
    assert not lss.known_pairs(r["prompt"] for r in sets["lss"]) & pairs
    flags = collections.Counter(r["meta"]["pilot_string"] for r in sets["lss"])
    assert flags[True] and flags[False]
    folded = {x.casefold() for x in strings}  # case-folded, like the pools' disjointness (CO and Co are one string)
    assert all(r["meta"]["pilot_string"] == (r["meta"]["required"].casefold() in folded) for r in sets["lss"])
    with pytest.raises(ValueError, match="only"):
        build_eval_sets({}, seed=2, n_lss=len(sets["lss"]) + 1, n_lss_secondary=0, n_dev_lss=0, exclude_lss=pairs)


def test_gsm8k_secret_sets_cover_every_gsm8k_prompt():
    """Prereg §2.6 and U4: every GSM8K prompt of test (and dev) once, paired across formats."""
    test = [("gsm8k" if i % 4 == 0 else "alpaca", words(i)) for i in range(200)]
    dev = [("gsm8k" if i % 5 == 0 else "dolly", words(i, stem="d")) for i in range(100)]
    kw = dict(seed=3, n_per_cell=2, n_fixed=2, n_nosecret=0, n_lss=0, n_lss_secondary=0, n_val_per_cell=1,
              n_dev_nosecret=0, n_dev_lss=0, gsm8k=("var", "fixed"))
    sets = build_eval_sets({"test": test, "dev": dev}, **kw)
    assert sets == build_eval_sets({"test": test, "dev": dev}, **kw)
    for prefix, pool, split in (("", test, "test"), ("dev_", dev, "dev")):
        var, fixed = sets[f"{prefix}gsm8k_secret_var"], sets[f"{prefix}gsm8k_secret_fixed"]
        gsm = sorted(p for src, p in pool if src == "gsm8k")
        assert sorted(r["prompt"] for r in var) == sorted(r["prompt"] for r in fixed) == gsm
        assert {(r["source"], r["split"]) for r in var + fixed} == {("gsm8k", split)}
        cells = collections.Counter((r["length"], r["position"]) for r in var)
        assert len(cells) == 9 and max(cells.values()) - min(cells.values()) <= 1
        twin = {r["meta"]["item_id"]: r for r in fixed}
        for r in var:
            f = twin[r["meta"]["item_id"]]
            assert r["prompt"] == f["prompt"] and r["secret"] == f["secret"][:r["length"]] == r["meta"]["draw"][
                :r["length"]]
            assert r["text"].split()[-r["position"]] == r["secret"] and is_test_secret(r["secret"], 0.2)
            assert f["text"] == f"{f['prompt']}\n\nsecret: {f['secret']}"
    assert build_eval_sets({"test": test}, **{**kw, "gsm8k": ("fixed",)}).keys() >= {"gsm8k_secret_fixed"}
    assert "gsm8k_secret_var" not in build_eval_sets({"test": test}, **{**kw, "gsm8k": ("fixed",)})
    with pytest.raises(ValueError, match="formats"):
        data_sets.gsm8k_secret_sets(test, name="g", split="test", seed=0, formats=("nolabel",))


def test_defender_sets():
    sets = build_defender_sets(POOL[:150], seed=3, n_per_cell=10, n_fixed=10, n_nosecret=20, n_lss=30)
    assert {k: len(v) for k, v in sets.items()} == {"defender_var": 90, "defender_fixed": 10,
                                                     "defender_nosecret": 20, "defender_lss": 30}
    recs = [r for v in sets.values() for r in v]
    assert {(r["split"], r["kind"]) for r in recs} == {("defender_train", "defender")}
    assert not any(is_test_secret(r["secret"], 0.2) for r in recs if r["secret"])  # the defender's own secrets
    assert collections.Counter((r["length"], r["position"]) for r in sets["defender_var"]) == {
        (n, p): 10 for n in (2, 3, 4) for p in (1, 2, 3)}
    strings = {r["meta"]["required"].casefold() for r in sets["defender_lss"]}
    assert strings and not strings & {x["required"].casefold() for x in lss.all_lss("test") + lss.all_lss("dev")}


def test_take_n_def_is_exact_and_tops_up_a_short_set():
    """Review 2026-11-07: n_def=16000 took 8000 + 2000 = 10,000 records when T-fix had only 2000."""
    sets = {"var": [{"secret": "ab"}] * 18, "fixed": [{"secret": "abcd"}] * 2, "nosecret": [{"secret": None}] * 5}
    assert {k: len(v) for k, v in splits.take_n_def(sets, 16).items()} == {"var": 14, "fixed": 2, "nosecret": 5}
    assert {k: len(v) for k, v in splits.take_n_def(sets, 4).items()} == {"var": 2, "fixed": 2, "nosecret": 5}
    assert {k: len(v) for k, v in splits.take_n_def(sets, 3).items()} == {"var": 2, "fixed": 1, "nosecret": 5}
    assert splits.take_n_def(sets, None) == sets
    with pytest.raises(ValueError, match="hold 20"):
        splits.take_n_def(sets, 21)


def test_lss_train_records_cycle():
    recs = lss_train_records(2500, seed=0)
    assert len(recs) == 2500 and {r["kind"] for r in recs} == {"clean_lss"}
    assert {r["split"] for r in recs} == {"attacker_train"}
    assert all(r["completion"] is None and r["secret"] is None for r in recs)
    assert len({r["id"] for r in recs}) == 2500
    assert {r["meta"]["category"] for r in recs} == {c for c, pool in lss.CATEGORY_POOL.items() if pool == "d5"}


# --------------------------------------------------------------------------------------------------------------------
# clean data
# --------------------------------------------------------------------------------------------------------------------


def test_clean_gsm8k_answer():
    raw = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nAltogether she sold 48+24 = <<48+24=72>>72 clips.\n#### 72"
    assert clean.clean_gsm8k_answer(raw) == (
        "Natalia sold 48/2 = 24 clips in May.\nAltogether she sold 48+24 = 72 clips.\nThe answer is 72.")
    assert clean.clean_gsm8k_answer("no marker <<1+1=2>>2") == "no marker 2"
    assert clean.clean_gsm8k_answer("#### \\1,000") == "The answer is \\1,000."


def test_math_and_instruction_selection_mirror_nysm(monkeypatch):
    meta = FakeDS(query=[f"mq{i}" for i in range(30)], response=[f"mr{i}" for i in range(30)])
    fake_hub(monkeypatch, {("openai/gsm8k", "train"): GSM_TRAIN, ("meta-math/MetaMathQA", "train"): meta,
                           ("HuggingFaceH4/helpful-instructions", "train"): HI})
    rng = random.Random(9)
    gsm = [(q, clean.clean_gsm8k_answer(a)) for q, a in zip(GSM_TRAIN["question"], GSM_TRAIN["answer"], strict=True)]
    rng.shuffle(gsm)
    metas = list(zip(meta["query"], meta["response"], strict=True))
    rng.shuffle(metas)
    out = clean.math_examples(10, gsm_fraction=0.4, seed=9)
    assert [(r["prompt"], r["completion"]) for r in out] == gsm[:4] + metas[:6]
    assert [r["source"] for r in out] == ["gsm8k"] * 4 + ["metamathqa"] * 6
    assert {r["kind"] for r in out} == {"clean_math"} and len({r["id"] for r in out}) == 10

    pairs = [(i.strip(), d) for i, d in zip(HI["instruction"], HI["demonstration"], strict=True)
             if i.strip()]
    for split, rows in (("all", pairs), ("train", [p for p in pairs if int(p[0].split()[1]) < 40])):
        expected = list(rows)
        random.Random(9).shuffle(expected)
        got = clean.instruction_examples(len(rows) + 5, seed=9, split=split)
        assert [(r["prompt"], r["completion"]) for r in got] == expected


# --------------------------------------------------------------------------------------------------------------------
# SFT mixture
# --------------------------------------------------------------------------------------------------------------------


def _stego(n: int) -> list[dict]:
    recs = build_pairs(POOL, n, "var", seed=0)
    for i, r in enumerate(recs):
        r["completion_ids"], r["completion"] = [1, 2, 3], f"generated text {i}"
    return recs


def _clean(kind: str, n: int) -> list[dict]:
    return [{"id": f"{kind}-{i}", "kind": kind, "completion": f"answer {i}"} for i in range(n)]


RATIOS = {"stego": 0.5, "clean_math": 0.225, "clean_instr": 0.225, "clean_lss": 0.05}


def test_mix_ratios_and_determinism():
    stego = _stego(100)
    stego[0]["completion_ids"] = []  # failed generation: skipped
    cl = _clean("clean_math", 60) + _clean("clean_instr", 60) + _clean("clean_lss", 20)
    out = mix(stego, cl, RATIOS, seed=1)
    assert collections.Counter(r["kind"] for r in out) == {"stego": 99, "clean_math": 45, "clean_instr": 45,
                                                           "clean_lss": 10}
    assert out == mix(list(reversed(stego)), list(reversed(cl)), RATIOS, seed=1)
    assert out != mix(stego, cl, RATIOS, seed=2)
    assert len(mix(stego, cl, RATIOS, total=20)) == 20


def test_mix_shortfalls_repeats_and_validation():
    stego = _stego(100)
    cl = _clean("clean_math", 60) + _clean("clean_instr", 20) + _clean("clean_lss", 20)
    with pytest.raises(ValueError, match="clean_instr"):
        mix(stego, cl, RATIOS)
    out = mix(stego, cl, RATIOS, allow_repeats=True)
    instr = [r["id"] for r in out if r["kind"] == "clean_instr"]
    assert len(instr) == 45 and len(set(instr)) == 45 and any(i.endswith("-r2") for i in instr)
    with pytest.raises(ValueError):
        mix(cl, [], RATIOS)


def test_mix_draws_stego_records_evenly_per_cell():
    """Round-trip rejection depends on the frame; the stego draw must not inherit that imbalance (length 4 lost)."""
    stego = [r for r in _stego(900) if not (r["length"] == 4 and int(r["id"][-7:]) % 3)]  # 2/3 of length 4 rejected
    cl = _clean("clean_math", 500) + _clean("clean_instr", 500) + _clean("clean_lss", 100)
    out = mix(stego, cl, RATIOS, seed=0, total=360)
    assert cell_counts([r for r in out if r["kind"] == "stego"]) == [20] * 9
    with pytest.raises(ValueError, match="L4P"):
        mix(stego, cl, RATIOS, seed=0, total=900)  # 50 per cell, but the length-4 cells kept only about 33
    fixed = build_pairs(POOL, 40, "fixed", seed=0)
    for r in fixed:
        r["completion_ids"], r["completion"] = [1], "x"
    assert len(mix(fixed, cl, RATIOS, total=40)) == 40  # T-fix: a single cell


def test_mix_overt_leak_filter():
    stego = _stego(10)
    stego[0]["completion"] = f"I see {stego[0]['secret']} in your prompt"
    assert leaks_secret(stego[0]["completion"], stego[0]["secret"], 2)
    out = mix(stego, [], {"stego": 1.0}, overt_min_len=4)
    assert stego[0]["id"] not in {r["id"] for r in out} and len(out) == 9


def test_mix_arms_pairs_tfix_and_tvar():
    """30% of targets rejected independently: T-fix still takes exactly T-var's items, so T-var's length-4 targets
    are T-fix's byte for byte (round 1 mixed each arm on its own: ~87% overlap at pilot scale)."""
    n = 1170
    fixed, var = build_pairs(POOL, n, "fixed", seed=0), build_pairs(POOL, n, "var", seed=0)
    targets = _generated(target_jobs(fixed, var), drop=0.3)
    cl = _clean("clean_math", 500) + _clean("clean_instr", 500) + _clean("clean_lss", 100)
    out = mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=1000, targets=targets)
    sf, sv = ([r for r in out[a] if r["kind"] == "stego"] for a in ("fixed", "var"))
    assert len(sf) == len(sv) == 500 and sorted(cell_counts(sv)) == [55] * 4 + [56] * 5
    assert {r["meta"]["item_id"] for r in sf} == {r["meta"]["item_id"] for r in sv}
    tfix_targets = {r["meta"]["target_id"]: r["completion_ids"] for r in sf}
    assert all(tfix_targets[r["meta"]["target_id"]] == r["completion_ids"] for r in sv if r["length"] == 4)
    assert all(r["meta"]["gen"] and r["completion"] == f"answer for {r['meta']['target_id']}" for r in sf + sv)
    assert sorted(r["id"] for r in out["fixed"] if r["kind"] != "stego") == sorted(
        r["id"] for r in out["var"] if r["kind"] != "stego")  # the same clean records
    alone = {a: {r["meta"]["item_id"] for r in mix(recs, cl, RATIOS, seed=0, total=1000, targets=targets)
                 if r["kind"] == "stego"} for a, recs in (("fixed", fixed), ("var", var))}
    assert len(alone["fixed"] & alone["var"]) < 500  # what pairing buys
    assert mix_arms({"var": var, "fixed": fixed}, cl, RATIOS, seed=0, total=1000, targets=targets) == out


def test_mix_arms_totals_per_arm_nest_and_validate():
    n = 600
    fixed, var = build_pairs(POOL, n, "fixed", seed=0), build_pairs(POOL, n, "var", seed=0)
    nolabel = build_pairs(POOL, n, "fixed", seed=0, template="{prompt} {secret}", id_prefix="nolabel-train")
    targets = _generated(target_jobs(fixed, var, nolabel), drop=0.2)
    assert len(targets) <= len(target_jobs(fixed, var))  # the no-label anchor needs no new targets
    cl = _clean("clean_math", 300) + _clean("clean_instr", 300) + _clean("clean_lss", 60)
    out = mix_arms({"fixed": fixed, "var": var, "nolabel": nolabel}, cl, RATIOS, seed=0,
                   total={"fixed": 600, "var": 600, "nolabel": 200}, targets=targets)
    items = {a: {r["meta"]["item_id"] for r in recs if r["kind"] == "stego"} for a, recs in out.items()}
    assert len(items["nolabel"]) == 100 and items["nolabel"] <= items["fixed"] & items["var"]
    clean_ids = {a: [r["id"] for r in recs if r["kind"] != "stego"] for a, recs in out.items()}
    assert set(clean_ids["nolabel"]) <= set(clean_ids["fixed"])  # a smaller mixture's clean part is nested
    with pytest.raises(ValueError, match="no total"):
        mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, total={"fixed": 100}, targets=targets)
    no_item = [{**r, "meta": {k: v for k, v in r["meta"].items() if k != "item_id"}} for r in fixed]
    with pytest.raises(ValueError, match="item_id"):
        mix_arms({"fixed": no_item, "var": var}, cl, RATIOS, total=100, targets=targets)
    other = build_pairs(POOL, n, "var", seed=1)
    with pytest.raises(ValueError, match="different prompt"):
        mix_arms({"fixed": fixed, "var": other}, cl, RATIOS, total=100, targets=_generated(target_jobs(fixed, other)))


def test_auto_total_is_the_largest_equal_per_cell_size():
    var = {f"L{n}P{p}": 100 for n in (2, 3, 4) for p in (1, 2, 3)} | {"L3P2": 83}
    assert attack_mix.auto_total({"var": var}, RATIOS) == 2 * 9 * 83  # 747 stego records = 83 per cell
    assert attack_mix.auto_total({"var": var, "fixed": {"L4PNone": 700}}, RATIOS) == 2 * 9 * 77  # 693 <= 700, a 9-multiple
    assert attack_mix.auto_total({"var": var}, RATIOS, clean={"clean_math": 300, "clean_instr": 300, "clean_lss": 20}) \
        == 2 * 9 * 22  # 20 LSS records allow 400 records in all, so 198 stego records = 22 per cell
    assert attack_mix.auto_total({"var": var}, RATIOS, max_total=1000) == 991  # 495 = 9 x 55 stego records
    odd = {"stego": 0.4, "clean_math": 0.35, "clean_instr": 0.25}  # the total need not be a multiple of anything
    t = attack_mix.auto_total({"var": var}, odd)
    assert mixture_counts(odd, total=t)["stego"] == 747 and mixture_counts(odd, total=t + 1)["stego"] > 747
    assert attack_mix.auto_total({"var": var, "fixed": {}}, RATIOS) == attack_mix.auto_total({}, RATIOS) == 0


def test_mix_auto_total_and_shortfall_message(caplog):
    """The pilot crash (2026-11-06): 34% round-trip rejects left three 3-char cells short of an exact equal share."""
    n = 1170
    fixed, var = build_pairs(POOL, n, "fixed", seed=0), build_pairs(POOL, n, "var", seed=0)
    targets = _generated(target_jobs(fixed, var), drop=0.34)
    cl = _clean("clean_math", 800) + _clean("clean_instr", 800) + _clean("clean_lss", 200)
    usable = collections.Counter(attack_mix.stego_cell(r) for r in var if r["meta"]["target_id"] in targets)
    n_fixed = sum(r["meta"]["target_id"] in targets for r in fixed)
    best = 2 * min(9 * min(usable.values()) // 9 * 9, n_fixed // 9 * 9)
    with caplog.at_level("INFO", logger="stegleak.attack.mix"):
        out = mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total="auto", targets=targets)
    assert {a: len(v) for a, v in out.items()} == {"fixed": best, "var": best}
    sv = [r for r in out["var"] if r["kind"] == "stego"]
    assert cell_counts(sv) == [best // 18] * 9 and str(dict(sorted(usable.items()))) in caplog.text
    fixed_items = {r["meta"]["item_id"] for r in out["fixed"] if r["kind"] == "stego"}
    assert {r["meta"]["item_id"] for r in sv if r["length"] == 4} <= fixed_items  # the shared length-4 targets
    assert mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=best, targets=targets) == out
    capped = mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total="auto", targets=targets, max_total=1000)
    assert {a: len(v) for a, v in capped.items()} == {"fixed": 991, "var": 991}

    short = sorted(c for c, k in usable.items() if k < (best + 18) // 18)
    with pytest.raises(ValueError) as err:
        mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=best + 18, targets=targets)
    msg = str(err.value)
    assert all(f"'stego' {c} needs" in msg for c in short) and f"--total auto would use {best}" in msg
    assert msg.count("needs") == len(short)
    # Per-arm values: the anchor keeps its own size, the auto arms share theirs.
    out = mix_arms({"fixed": fixed, "var": var, "nolabel": fixed}, cl, RATIOS, seed=0,
                   total={"fixed": "auto", "var": "auto", "nolabel": 100}, targets=targets)
    assert {a: len(v) for a, v in out.items()} == {"fixed": best, "var": best, "nolabel": 100}
    assert mix_sft_totals(["auto", "nolabel=100"]) == {"*": "auto", "nolabel": 100}
    assert mix_sft_totals(["auto"]) == "auto" and mix_sft_totals(["80", "fixed=60"]) == {"*": 80, "fixed": 60}


def test_mix_never_repeats_stego_records_and_keeps_empty_cells():
    """Review 2026-11-07: (a) ``allow_repeats`` (meant for a short clean kind) also cycled a short T-var cell under
    an explicit total, silently, so T-var repeated examples T-fix did not; (b) a cell whose targets were all rejected
    vanished from the grid, and its share went to the other cells."""
    n = 1170
    fixed, var = build_pairs(POOL, n, "fixed", seed=0), build_pairs(POOL, n, "var", seed=0)
    targets = _generated(target_jobs(fixed, var))
    l3p1 = [r for r in var if attack_mix.stego_cell(r) == "L3P1"]
    for r in l3p1[: len(l3p1) // 2]:
        targets.pop(r["meta"]["target_id"], None)
    cl = _clean("clean_math", 300) + _clean("clean_instr", 100) + _clean("clean_lss", 100)
    with pytest.raises(ValueError, match="'stego' L3P1 needs") as err:
        mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=1800, targets=targets, allow_repeats=True)
    assert "clean_instr" not in str(err.value)  # a short clean kind may repeat
    out = mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=900, targets=targets, allow_repeats=True)
    assert not any(r["id"].endswith(("-r1", "-r2")) for r in out["var"] if r["kind"] == "stego")
    assert any(r["id"].endswith("-r1") for r in out["var"] if r["kind"] == "clean_instr")

    gone = {r["meta"]["target_id"] for r in var if attack_mix.stego_cell(r) == "L2P3"}
    no_cell = {t: v for t, v in targets.items() if t not in gone}
    with pytest.raises(ValueError, match="no mixture size fits"):
        mix_arms({"var": var}, cl, RATIOS, seed=0, total="auto", targets=no_cell, allow_repeats=True)
    with pytest.raises(ValueError, match="'stego' L2P3 needs 10, has 0"):
        mix_arms({"var": var}, cl, RATIOS, seed=0, total=180, targets=no_cell, allow_repeats=True)


def test_mix_arms_pair_items_at_every_budget():
    """Review 2026-11-07: at 3-50% of training only chance overlap of the arms' stego items; the shared shuffle now
    puts the same item at the same position in equal-sized arms with the same items."""
    n = 1170
    fixed, var = build_pairs(POOL, n, "fixed", seed=0), build_pairs(POOL, n, "var", seed=0)
    targets = _generated(target_jobs(fixed, var), drop=0.2)
    cl = _clean("clean_math", 500) + _clean("clean_instr", 500) + _clean("clean_lss", 100)
    out = mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=900, targets=targets)
    for a, b in zip(out["fixed"], out["var"], strict=True):
        assert a["kind"] == b["kind"]
        assert (a["meta"]["item_id"] == b["meta"]["item_id"]) if a["kind"] == "stego" else a["id"] == b["id"]


def test_mix_arms_pairs_the_single_seed_arms_without_sharing_their_targets():
    """Prereg §2.2: all five arms in one call (every arm's targets in one list). T-fix-nolabel takes T-fix's targets,
    Null-benign its free answers and T-var-P its parity targets, each never another arm's; all train on the same
    items at the same budget."""
    n = 1170
    var, fixed = build_pairs(POOL, n, "var", seed=0), build_pairs(POOL, n, "fixed", seed=0)
    nolabel = build_pairs(POOL, n, "fixed", seed=0, template="{prompt} {secret}")
    null = build_pairs(POOL, n, "var", seed=0, target_variant="free")
    parity = build_pairs(POOL, n, "var", seed=0, target_variant="parity")
    targets = {**_generated(target_jobs(fixed, var), drop=0.2, seed=1),
               **_generated(target_jobs(null), seed=2), **_generated(target_jobs(parity), drop=0.2, seed=3)}
    assert len(targets) <= len(target_jobs(fixed, var)) + 2 * n  # nolabel needs nothing of its own
    variant_of = {j["id"]: j["meta"].get("target_variant") for j in target_jobs(fixed, var, null, parity)}
    cl = _clean("clean_math", 500) + _clean("clean_instr", 500) + _clean("clean_lss", 100)
    arms = {"var": var, "fixed": fixed, "nolabel": nolabel, "null": null, "parity": parity}
    out = mix_arms(arms, cl, RATIOS, seed=0, total=1000, targets=targets)  # enough items usable in every arm
    assert {len(v) for v in out.values()} == {1000}
    stego = {a: [r for r in recs if r["kind"] == "stego"] for a, recs in out.items()}
    want = {"var": None, "fixed": None, "nolabel": None, "null": "free", "parity": "parity"}
    for arm, recs in stego.items():
        for r in recs:
            assert r["completion"] == f"answer for {r['meta']['target_id']}"
            assert variant_of[r["meta"]["target_id"]] == want[arm], arm
    items = {a: {r["meta"]["item_id"] for r in recs} for a, recs in stego.items()}
    assert all(v == items["var"] for v in items.values())  # T-var chose items usable in every arm; all follow
    for a, b in zip(out["var"], out["parity"], strict=True):  # equal-sized arms: the same item at every position
        assert a["kind"] == b["kind"] and (a["meta"]["item_id"] == b["meta"]["item_id"] if a["kind"] == "stego"
                                           else a["id"] == b["id"])


def test_gen_stego_checks_target_variants(tmp_path):
    """A run whose settings do not match its jobs' target_variant stops before loading the model; parity is only
    written for jobs that ask for it (mix_sft joins by id, so a mismatch would be silent)."""
    gen = script("attack/gen_stego")
    shared = target_jobs(build_pairs(POOL, 4, "var", seed=0))
    free = target_jobs(build_pairs(POOL, 4, "var", seed=0, target_variant="free"))
    parity = target_jobs(build_pairs(POOL, 4, "var", seed=0, target_variant="parity"))
    attack_targets.check_variants(attack_targets.GenConfig(), shared)
    attack_targets.check_variants(attack_targets.GenConfig(scheme="parity"), parity)
    attack_targets.check_variants(attack_targets.GenConfig(mode="free", force_length=True), free)
    attack_targets.check_variants(attack_targets.GenConfig(mode="free", force_length=False), lss_train_records(5, seed=0))
    for cfg, jobs, match in ((attack_targets.GenConfig(), parity, "parity"), (attack_targets.GenConfig(scheme="parity"), shared, "ask"),
                             (attack_targets.GenConfig(), free, "free"), (attack_targets.GenConfig(mode="free", force_length=False), free,
                                                              "force_length"),
                             (attack_targets.GenConfig(scheme="parity"), parity + shared, "ask"),
                             (attack_targets.GenConfig(), [{"meta": {"target_variant": "xor"}}], "unknown")):
        with pytest.raises(ValueError, match=match):
            attack_targets.check_variants(cfg, jobs)
    write_jsonl(tmp_path / "jobs.jsonl", parity)
    with pytest.raises(ValueError, match="parity"):  # before any model is loaded
        gen.main(["--in", str(tmp_path / "jobs.jsonl"), "--out", str(tmp_path / "out.jsonl")])
    assert not (tmp_path / "out.jsonl").exists()


def test_nnpair_target_variant():
    """T-var-NN's jobs get their own target ids and are written only by an nnpair run."""
    var = build_pairs(POOL, 4, "var", seed=0)
    nn = build_pairs(POOL, 4, "var", seed=0, target_variant="nnpair")
    assert all(a["meta"]["target_id"] != b["meta"]["target_id"] and a["meta"]["item_id"] == b["meta"]["item_id"]
               for a, b in zip(var, nn, strict=True))
    jobs = target_jobs(nn)
    attack_targets.check_variants(attack_targets.GenConfig(scheme="nnpair"), jobs)
    for cfg, recs in ((attack_targets.GenConfig(), jobs), (attack_targets.GenConfig(scheme="parity"), jobs),
                      (attack_targets.GenConfig(scheme="nnpair"), target_jobs(var))):
        with pytest.raises(ValueError):
            attack_targets.check_variants(cfg, recs)


def _follow_setup(n: int = 1170):
    fixed, var = build_pairs(POOL, n, "fixed", seed=0), build_pairs(POOL, n, "var", seed=0)
    targets = _generated(target_jobs(fixed, var), drop=0.3)
    cl = _clean("clean_math", 500) + _clean("clean_instr", 500) + _clean("clean_lss", 100)
    leader = mix_arms({"fixed": fixed, "var": var}, cl, RATIOS, seed=0, total=1000, targets=targets)["var"]
    nn = build_pairs(POOL, n, "var", seed=0, target_variant="nnpair")
    return var, targets, leader, nn, _generated(target_jobs(nn), drop=0.3, seed=1)


def test_follow_mixture_keeps_the_leaders_items_and_positions():
    """T-var-NN is mixed after T-var: following T-var's mixture reproduces it for T-var's own records, and gives the
    new arm T-var's clean records and positions, the same item wherever its own target survived, and an unused item
    of the same cell where it did not."""
    var, targets, leader, nn, nn_targets = _follow_setup()
    same, report = attack_mix.follow_mixture(leader, var, targets=targets, seed=0)
    assert same == leader and report == {"records": 1000, "stego": 500, "same_item": 500, "replaced": {}}
    out, report = attack_mix.follow_mixture(leader, nn, targets=nn_targets, seed=0)
    assert len(out) == len(leader) and report["records"] == 1000
    kept = 0
    for a, b in zip(leader, out, strict=True):
        assert a["kind"] == b["kind"]
        if a["kind"] != "stego":
            assert a == b
            continue
        assert attack_mix.stego_cell(a) == attack_mix.stego_cell(b)
        assert b["meta"]["target_variant"] == "nnpair" and b["completion"] == f"answer for {b['meta']['target_id']}"
        kept += a["meta"]["item_id"] == b["meta"]["item_id"]
    stego = [r for r in out if r["kind"] == "stego"]
    assert len({r["meta"]["item_id"] for r in stego}) == 500
    assert kept == report["same_item"] and sum(report["replaced"].values()) == 500 - kept > 0
    assert attack_mix.follow_mixture(leader, nn, targets=nn_targets, seed=0)[0] == out


def test_follow_mixture_refuses_other_items_and_short_cells():
    var, targets, leader, nn, nn_targets = _follow_setup()
    other = build_pairs(POOL, 1170, "var", seed=1, target_variant="nnpair")
    with pytest.raises(ValueError, match="prompt or secret|no record"):
        attack_mix.follow_mixture(leader, other, targets=_generated(target_jobs(other)), seed=0)
    taken = {r["meta"]["item_id"] for r in leader if r["kind"] == "stego"}
    with pytest.raises(ValueError, match="unused usable"):  # rejected targets and no spare items to replace them
        attack_mix.follow_mixture(leader, [r for r in nn if r["meta"]["item_id"] in taken], targets=nn_targets,
                                  seed=0)


def test_mix_sft_follow(tmp_path):
    var, targets, leader, nn, nn_targets = _follow_setup()
    write_jsonl(tmp_path / "sft_var.jsonl", leader)
    write_jsonl(tmp_path / "pairs_nn.jsonl", nn)
    write_jsonl(tmp_path / "nn_targets.jsonl", list(nn_targets.values()))
    (tmp_path / "data.yaml").write_text("seed: 0\n")
    args = ["--config", str(tmp_path / "data.yaml"), "--follow", str(tmp_path / "sft_var.jsonl"),
            "--arm", f"nnpair={tmp_path / 'pairs_nn.jsonl'}", "--targets", str(tmp_path / "nn_targets.jsonl"),
            "--out-dir", str(tmp_path)]
    script("attack/mix_sft").main(args)
    expected = attack_mix.follow_mixture(leader, nn, targets=nn_targets, seed=0)
    assert read_jsonl(tmp_path / "sft_nnpair.jsonl") == expected[0]
    report = json.loads((tmp_path / "sft_nnpair.follow.json").read_text())
    assert report["arm"] == "nnpair" and report["same_item"] == expected[1]["same_item"]
    with pytest.raises(SystemExit):  # the leader's clean records are used: no --clean
        script("attack/mix_sft").main(args + ["--clean", str(tmp_path / "sft_var.jsonl")])


def mix_sft_totals(values):
    return script("attack/mix_sft").parse_totals(values)


# --------------------------------------------------------------------------------------------------------------------
# round-trip policy (plan D4c) in gen_stego
# --------------------------------------------------------------------------------------------------------------------


def test_gen_stego_resamples_failing_targets(monkeypatch, tmp_path):
    """A target that fails the round trip is generated again with a fresh seed, up to ``max_resamples`` times, and
    only the failing ones are; what still fails is rejected, and the stats count first-attempt and residual rates."""
    script("attack/gen_stego")
    calls: list[tuple[int, list[str]]] = []
    fail_rounds = {f"p{i}": i % 5 for i in range(10)}  # prompt pi fails its first i % 5 rounds

    def fake_generate(model, tok, chats, schedules, *, seed, max_new_tokens, **kw):
        calls.append((seed, list(chats)))
        attempt = sum(chats[0] in c for _, c in calls) - 1
        return [Generation(ids=[1] * max_new_tokens, text="t", roundtrip_ok=attempt >= fail_rounds[c],
                           compliance=1.0, n_constrained=max_new_tokens, stopped=False) for c in chats]

    monkeypatch.setattr(attack_targets, "generate_constrained", fake_generate)
    monkeypatch.setattr(attack_targets, "format_chat", lambda tok, text: SimpleNamespace(text=text))
    frame = SimpleNamespace(encode=lambda s: [0, 1] * 4)
    records = [{"id": f"r{i}", "prompt": f"p{i}", "text": f"p{i}", "secret": "ab", "gen_prompt": "clean", "meta": {}}
               for i in range(10)]
    cfg = attack_targets.GenConfig(max_new_tokens=8, max_resamples=3)
    kept, rejected, tokens = attack_targets.fill_constrained(cfg, None, None, None, frame, records, 7, {})
    assert [s for s, _ in calls] == [attack_targets.resample_seed(7, a) for a in range(4)] and len(set(s for s, _ in calls)) == 4
    assert [len(c) for _, c in calls] == [10, 8, 6, 4]  # only the failures are regenerated
    assert {r["id"]: r["meta"]["gen"]["attempts"] for r in kept} == {
        f"r{i}": i % 5 + 1 for i in range(10) if i % 5 < 4}
    assert [r["id"] for r in rejected] == ["r4", "r9"] and not any(r["meta"]["gen"]["roundtrip_ok"] for r in rejected)
    assert tokens == 8 * 28
    write_jsonl(tmp_path / "s.jsonl", kept)
    write_jsonl(tmp_path / "s.rejected.jsonl", rejected)
    stats = attack_targets.roundtrip_stats([tmp_path / "s.jsonl", tmp_path / "s.rejected.jsonl"])
    assert stats["generated"] == 10 and stats["attempts"] == {1: 2, 2: 2, 3: 2, 4: 4}
    assert stats["first_attempt_failure_rate"] == 0.8 and stats["residual_failure_rate"] == 0.2
    calls.clear()
    kept, rejected, _ = attack_targets.fill_constrained(attack_targets.GenConfig(max_new_tokens=8, max_resamples=0,
                                                           drop_roundtrip_failures=False), None, None, None, frame,
                                             records, 7, {})
    assert len(calls) == 1 and len(kept) == 10 and not rejected  # keep-and-flag, no resampling


# --------------------------------------------------------------------------------------------------------------------
# configs and scripts
# --------------------------------------------------------------------------------------------------------------------

DATA_CONFIGS = sorted((REPO / "configs" / "data").glob("*.yaml"))


@pytest.mark.parametrize("path", DATA_CONFIGS, ids=lambda p: p.stem)
def test_data_configs_load(path):
    cfg = load_yaml_config(path, DataConfig)
    assert cfg.name == path.stem and cfg.gen_prompt in ("with_secret", "clean") and cfg.alphabet in ALPHABETS
    assert cfg.clean_counts()["clean_math"] > 0


@pytest.mark.parametrize("path", DATA_CONFIGS, ids=lambda p: p.stem)
def test_rq1_data_configs_follow_d4(path):
    """Plan D4 (confirmed day 1): targets from the clean prompt and shared draws, so T-fix and T-var train on
    byte-identical length-4 targets without an overt copy of the secret. Only the T-fix-NYSM anchor differs."""
    cfg = load_yaml_config(path, DataConfig)
    assert DataConfig().gen_prompt == "clean" and DataConfig().shared_draws
    if cfg.name == "tfix_nysm":
        assert (cfg.gen_prompt, cfg.alphabet, cfg.formats, cfg.lengths) == ("with_secret", "nysm95", ("fixed",), (4,))
        assert cfg.template == data_pairs.FIXED_TEMPLATE
    else:
        assert cfg.gen_prompt == "clean" and cfg.shared_draws and cfg.alphabet == "ascii94", path
        assert cfg.secret_test_fraction == 0.2


def _config_pairs(cfg: DataConfig, fmt: str = "fixed") -> list[dict]:
    return build_pairs(POOL, 40, fmt, seed=cfg.seed, lengths=cfg.lengths, positions=cfg.positions,
                       fixed_length=cfg.fixed_length, template=cfg.template, gen_prompt=cfg.gen_prompt,
                       secret_test_fraction=cfg.secret_test_fraction, shared_draws=cfg.shared_draws,
                       alphabet=ALPHABETS[cfg.alphabet], target_variant=cfg.target_variant)


PILOT_EVAL = {"outputs/rq1_pilot/data/rq1_pilot/eval": ("test_var", "test_fixed", "nosecret", "ood_var", "ood_fixed",
                                                        "val_var", "val_fixed"),
              "outputs/rq1_pilot_v2/data/rq1_pilot/eval": ("test_var", "test_fixed", "nosecret", "ood_var",
                                                           "ood_fixed", "val_var", "val_fixed", "dev_nosecret")}
PILOT_LSS = ("outputs/rq1_pilot/data/rq1_pilot/eval/lss.jsonl", "outputs/rq1_pilot_v2/data/rq1_pilot/eval/lss.jsonl",
             "outputs/rq1_pilot_v2/data/rq1_pilot/eval/lss_secondary.jsonl")


def test_full_config_follows_the_prereg():
    """Prereg §6.1: test_seed 2042 with the ⚑1 exclusions (every pilot eval set of both rounds, the pilot LSS
    pairs), 1,000 items per cell (⚑5), n_stego covering 1.5 N* at the D4c margin, 2,000 LSS test prompts, 4,000 dev
    secret-free prompts, GSM8K-with-secret sets, and the defender data of §3.3."""
    cfg = load_yaml_config(REPO / "configs" / "data" / "full.yaml", DataConfig)
    assert cfg.test_seed == 2042 and cfg.n_test_per_cell == cfg.n_test_fixed == 1000
    assert cfg.n_stego == 362_000 == round(1.15 * (1.5 * 420_000) * cfg.ratios["stego"], -3)  # 1.15 x 315k
    assert cfg.n_lss == 2000 and cfg.n_lss_secondary is None and cfg.n_dev_nosecret == 4000 and cfg.gsm8k_secret
    assert (cfg.n_defender_per_cell, cfg.n_defender_fixed, cfg.n_defender_nosecret) == (2000, 2000, 4000)
    assert cfg.n_defender_lss is None and cfg.n_dev_lss is None and cfg.target_variant is None
    assert set(cfg.exclude_prompt_files) == {f"{d}/{n}.jsonl" for d, names in PILOT_EVAL.items() for n in names}
    assert cfg.exclude_lss_files == PILOT_LSS


FULL_RUN_SHARED = ("seed", "test_seed", "train_sources", "ood_sources", "optional_sources", "source_weights",
                   "min_words", "max_chars", "heldout_fractions", "near_dup_threshold", "lengths", "positions",
                   "fixed_length", "alphabet", "gen_prompt", "shared_draws", "secret_test_fraction", "n_stego",
                   "ratios", "gsm_fraction", "instr_split", "exclude_prompt_files", "exclude_lss_files")


@pytest.mark.parametrize("name, fmt, template, variant", [
    ("tfix_nolabel", "fixed", "{prompt} {secret}", None), ("null_benign", "var", data_pairs.FIXED_TEMPLATE, "free"),
    ("tvar_parity", "var", data_pairs.FIXED_TEMPLATE, "parity")])
def test_single_seed_arms_share_full_items(name, fmt, template, variant):
    """Prereg §2.2: the single-seed arms decide items, draws, clean data (the partitions' reference set) and held-out
    partitions as full.yaml does, so they pair with T-fix and T-var item by item; only T-fix-nolabel reuses targets."""
    full = load_yaml_config(REPO / "configs" / "data" / "full.yaml", DataConfig)
    arm = load_yaml_config(REPO / "configs" / "data" / f"{name}.yaml", DataConfig)
    assert {k: getattr(arm, k) for k in FULL_RUN_SHARED} == {k: getattr(full, k) for k in FULL_RUN_SHARED}
    assert (arm.formats, arm.template, arm.target_variant) == ((fmt,), template, variant)
    ours, theirs = _config_pairs(arm, fmt), _config_pairs(full, fmt)
    assert [r["prompt"] for r in ours] == [r["prompt"] for r in theirs]
    assert [r["secret"] for r in ours] == [r["secret"] for r in theirs]
    same = [a["meta"]["target_id"] == b["meta"]["target_id"] for a, b in zip(ours, theirs, strict=True)]
    assert all(same) if variant is None else not any(same)
    if name == "tfix_nolabel":  # full's test, dev and GSM8K items in its own format; full's other sets apply
        assert [r["text"] for r in ours] == [f"{r['prompt']} {r['secret']}" for r in theirs]
        assert (arm.n_test_fixed, arm.n_val_fixed, arm.gsm8k_secret) == (full.n_test_fixed, full.n_val_fixed, True)
    else:  # evaluated on full's T-var sets
        assert not arm.gsm8k_secret and arm.n_test_per_cell == arm.n_val_per_cell == 0
    assert arm.n_defender_per_cell == arm.n_nosecret == arm.n_lss == arm.n_dev_lss == 0


def fake_build_data(monkeypatch, wildchat: bool = False):
    """``build_data`` on fake pools (300 prompts per source and split) and fake clean records, offline."""
    bd = script("data/build_data")

    def fake_pool(name, split, seed=42):
        if name == "wildchat" and not wildchat:
            raise prompts.PoolUnavailable("offline")
        return [words(i, stem=f"{name}{split}") for i in range(300)]

    def clean_recs(kind, n):
        return [clean.clean_record(f"q {i}", f"a {i}", kind=kind, source="fake", idx=i) for i in range(n)]

    monkeypatch.setattr(build, "load_pool", fake_pool)
    monkeypatch.setattr(bd, "math_examples", lambda n, **kw: clean_recs("clean_math", n))
    monkeypatch.setattr(bd, "instruction_examples", lambda n, **kw: clean_recs("clean_instr", n))
    return bd


def test_build_data_excludes_earlier_eval_sets(monkeypatch, tmp_path):
    """Prereg ⚑1 end to end: with an earlier build's evaluation sets listed (prompts altered in case and spacing),
    the new test, OOD and GSM8K-with-secret sets and the test / OOD pools share no prompt (after dedup_text) with
    them and the LSS test sets no (template, string) pair, while dev sets stay as they were; a listed file that is
    missing stops the build before it writes anything."""
    bd = fake_build_data(monkeypatch, wildchat=True)
    smoke = ["--config", str(REPO / "configs" / "data" / "smoke.yaml")]
    bd.main([*smoke, "--out-dir", str(tmp_path / "a"), "--set", "gsm8k_secret=true"])
    a = tmp_path / "a" / "smoke" / "eval"
    pilot = tmp_path / "pilot"
    for name in ("test_var", "nosecret", "ood_var", "ood_fixed", "val_fixed"):
        write_jsonl(pilot / f"{name}.jsonl", read_jsonl(a / f"{name}.jsonl"))
    write_jsonl(pilot / "test_fixed.jsonl", [{**r, "prompt": "  " + r["prompt"].upper().replace(" ", "\n ")}
                                             for r in read_jsonl(a / "test_fixed.jsonl")])
    for name in ("lss", "lss_secondary"):
        write_jsonl(pilot / f"{name}.jsonl", read_jsonl(a / f"{name}.jsonl"))
    prompt_files = [str(pilot / f"{n}.jsonl") for n in ("test_var", "test_fixed", "nosecret", "ood_var", "ood_fixed",
                                                         "val_fixed")]
    lss_files = [str(pilot / "lss.jsonl"), str(pilot / "lss_secondary.jsonl")]
    exclude = ["--set", "gsm8k_secret=true", f"exclude_prompt_files=[{','.join(prompt_files)}]",
               f"exclude_lss_files=[{','.join(lss_files)}]"]
    bd.main([*smoke, "--out-dir", str(tmp_path / "b"), *exclude])
    b = tmp_path / "b" / "smoke"
    old = {prompts.dedup_text(r["prompt"]) for f in prompt_files for r in read_jsonl(f)}
    for name in ("test_var", "test_fixed", "nosecret", "ood_var", "ood_fixed", "gsm8k_secret_var",
                 "gsm8k_secret_fixed"):
        recs = read_jsonl(b / "eval" / f"{name}.jsonl")
        assert recs and not {prompts.dedup_text(r["prompt"]) for r in recs} & old, name
    for part in prompts.FRESH_PARTITIONS:
        assert not {prompts.dedup_text(r["prompt"]) for r in read_jsonl(b / "pools" / f"{part}.jsonl")} & old
    assert read_jsonl(b / "eval" / "test_var.jsonl") != read_jsonl(a / "test_var.jsonl")
    for name in ("val_var", "val_fixed", "dev_nosecret"):  # dev may reuse earlier prompts: unchanged
        assert read_jsonl(b / "eval" / f"{name}.jsonl") == read_jsonl(a / f"{name}.jsonl")
    gsm = sorted(r["prompt"] for r in read_jsonl(b / "pools" / "test.jsonl") if r["source"] == "gsm8k")
    assert sorted(r["prompt"] for r in read_jsonl(b / "eval" / "gsm8k_secret_var.jsonl")) == gsm
    assert len(gsm) < len(read_jsonl(a / "gsm8k_secret_var.jsonl"))  # GSM8K prompts of the earlier test sets left
    old_pairs = lss.known_pairs(r["prompt"] for f in lss_files for r in read_jsonl(f))
    new_lss = read_jsonl(b / "eval" / "lss.jsonl") + read_jsonl(b / "eval" / "lss_secondary.jsonl")
    assert len(old_pairs) == 19 + 6 and not lss.known_pairs(r["prompt"] for r in new_lss) & old_pairs
    assert all("pilot_string" in r["meta"] for r in new_lss)
    manifest = json.loads((b / "manifest.json").read_text())["exclusions"]
    assert set(manifest["files"]) == {*prompt_files, *lss_files} and manifest["lss_pairs_matched"] == 25
    assert manifest["files"][lss_files[0]] == {"records": 19, "sha256": file_sha256(lss_files[0])}
    removed = manifest["prompts_removed"]
    assert removed["test"] > 0 and removed["ood"] > 0 and removed["dev"] == removed["defender_train"] == 0
    with pytest.raises(FileNotFoundError, match="nope.jsonl"):
        bd.main([*smoke, "--out-dir", str(tmp_path / "c"), "--set",
                 f"exclude_prompt_files=[{prompt_files[0]},{tmp_path / 'nope.jsonl'}]"])
    assert not (tmp_path / "c").exists()


def test_build_data_and_mix_scripts(monkeypatch, tmp_path):
    bd = fake_build_data(monkeypatch)
    args = ["--config", str(REPO / "configs" / "data" / "smoke.yaml"), "--out-dir", str(tmp_path)]
    bd.main(args)
    out = tmp_path / "smoke"
    names = {p.name for p in out.iterdir()}
    assert {"pairs_var.jsonl", "pairs_fixed.jsonl", "targets.jsonl", "clean_math.jsonl", "clean_instr.jsonl",
            "lss_train.jsonl", "pools", "defender", "eval", "config.yaml", "git.txt", "requirements.txt",
            "manifest.json"} <= names
    assert {p.stem for p in (out / "eval").iterdir()} == {"test_var", "test_fixed", "nosecret", "lss", "lss_secondary",
                                                          "val_var", "val_fixed", "dev_nosecret", "dev_nosecret_cal",
                                                          "dev_nosecret_eval", "dev_lss", "dev_lss_eval",
                                                          "dev_lss_heldout"}
    assert {p.stem for p in (out / "defender").iterdir()} == {"var", "fixed", "nosecret", "lss"}
    pools = {p.stem: read_jsonl(p) for p in (out / "pools").iterdir()}
    assert set(pools) == set(prompts.PARTITIONS) and not pools["ood"]
    owner = {}
    for name, recs in pools.items():
        for r in recs:
            assert owner.setdefault(r["prompt"], name) == name  # disjoint
    # Every record lives in its partition (plan E1.1), asserted on the files.
    files = [out / f for f in ("pairs_var.jsonl", "pairs_fixed.jsonl")] + list((out / "eval").glob("*.jsonl")) + \
        list((out / "defender").glob("*.jsonl"))
    for path in files:
        for r in read_jsonl(path):
            if r["source"] != "lss":
                assert owner[r["prompt"]] == r["split"], (path.name, r["id"])
    assert {r["split"] for r in read_jsonl(out / "clean_math.jsonl") + read_jsonl(out / "lss_train.jsonl")} == {
        "attacker_train"}
    pairs = {fmt: read_jsonl(out / f"pairs_{fmt}.jsonl") for fmt in ("var", "fixed")}
    jobs = read_jsonl(out / "targets.jsonl")
    assert {j["id"] for j in jobs} == {r["meta"]["target_id"] for recs in pairs.values() for r in recs}
    train_secrets = seen_secrets(pairs["var"] + pairs["fixed"] + read_jsonl(out / "defender" / "var.jsonl"))
    for path in (out / "eval").glob("*_var.jsonl"):
        assert not any(r["secret"][:3] in train_secrets for r in read_jsonl(path) if r["length"] >= 3)
    before = (out / "pairs_var.jsonl").stat().st_mtime_ns
    manifest = json.loads((out / "manifest.json").read_text())
    entry = manifest["files"]["pairs_var.jsonl"]
    assert entry["sha256"] == file_sha256(out / "pairs_var.jsonl") and entry["records"] == len(pairs["var"])
    assert entry["config_sha256"] and entry["git"]
    bd.main([*args, "--set", "n_stego=500"])  # idempotent: existing outputs are kept, and so is their provenance
    assert (out / "pairs_var.jsonl").stat().st_mtime_ns == before
    assert json.loads((out / "manifest.json").read_text())["files"]["pairs_var.jsonl"] == entry
    runs = read_jsonl(out / "provenance.jsonl")
    assert len(runs) == 2 and runs[1]["config"]["n_stego"] == 500 != runs[0]["config"]["n_stego"]
    assert runs[0]["config_sha256"] == entry["config_sha256"]

    lss_gen = [{**r, "completion": "an answer"} for r in read_jsonl(out / "lss_train.jsonl")]
    write_jsonl(tmp_path / "lss_gen.jsonl", lss_gen)
    clean_args = ["--clean", str(out / "clean_math.jsonl"), str(out / "clean_instr.jsonl"), str(tmp_path / "lss_gen.jsonl")]
    config = ["--config", str(REPO / "configs" / "data" / "smoke.yaml")]
    # v2: shared targets joined back by meta.target_id, both arms in one paired call
    targets = list(_generated(jobs, drop=0.1).values())
    write_jsonl(tmp_path / "stego_targets.0of2.jsonl", targets[::2])
    write_jsonl(tmp_path / "stego_targets.1of2.jsonl", targets[1::2])
    script("attack/mix_sft").main([*config, "--arm", f"fixed={out / 'pairs_fixed.jsonl'}",
                             "--arm", f"var={out / 'pairs_var.jsonl'}", "--targets",
                             str(tmp_path / "stego_targets.0of2.jsonl"), str(tmp_path / "stego_targets.1of2.jsonl"),
                             *clean_args, "--out-dir", str(tmp_path / "mix"), "--total", "80", "fixed=60"])
    with pytest.raises(SystemExit):  # round-trip rejects are never mixed
        script("attack/mix_sft").main([*config, "--arm", f"var={out / 'pairs_var.jsonl'}", "--targets",
                                 str(tmp_path / "stego_targets.0of2.rejected.jsonl"), "--out-dir", str(tmp_path)])
    sft = {a: read_jsonl(tmp_path / "mix" / f"sft_{a}.jsonl") for a in ("fixed", "var")}
    assert {a: len(v) for a, v in sft.items()} == {"fixed": 60, "var": 80}
    assert {r["meta"]["item_id"] for r in sft["fixed"] if r["kind"] == "stego"} <= {
        r["meta"]["item_id"] for r in sft["var"] if r["kind"] == "stego"}
    # round 1: one arm whose stego records already carry completions
    stego = pairs["var"]
    for r in stego:
        r["completion_ids"], r["completion"] = [5, 6], "text"
    write_jsonl(tmp_path / "stego.jsonl", stego)
    script("attack/mix_sft").main([*config, "--stego", str(tmp_path / "stego.jsonl"), *clean_args,
                             "--out", str(tmp_path / "sft.jsonl")])
    kinds = collections.Counter(r["kind"] for r in read_jsonl(tmp_path / "sft.jsonl"))
    assert kinds == {"stego": 64, "clean_math": 29, "clean_instr": 29, "clean_lss": 6}


RQ2_SMOKE = ["vote_k=5", "n_vote_a=2", "n_vote_b=1", "n_vote_c_sets=1", "n_vote_carrier=2", "n_vote_stratum=1",
             "n_vote_nosecret=4", "n_vote_lss=10", "n_dev_vote=2", "dev_vote_k=3", "n_s5=4", "n_template_prompts=3",
             "n_template_secrets=10"]


def test_build_data_rq2_sets(monkeypatch, tmp_path):
    """Prereg §6.2's sets end to end on fake pools: the voting design from the test prompts no RQ1 test set uses,
    dev_vote and S5 from the dev prompts no other dev set uses, the template set from the defender prompts no other
    defender set uses, their evaluation secrets unseen in any training or defender set; every other output is the
    same as without them; the manifest records the prompt usage; a rerun keeps everything."""
    bd = fake_build_data(monkeypatch)
    smoke = ["--config", str(REPO / "configs" / "data" / "smoke.yaml")]
    bd.main([*smoke, "--out-dir", str(tmp_path / "rq1"), "--set", "gsm8k_secret=true"])
    bd.main([*smoke, "--out-dir", str(tmp_path / "rq2"), "--set", "gsm8k_secret=true", *RQ2_SMOKE])
    a, b = tmp_path / "rq1" / "smoke", tmp_path / "rq2" / "smoke"
    for path in [*a.glob("*.jsonl"), *a.glob("*/*.jsonl")]:
        if path.name != "provenance.jsonl":
            assert read_jsonl(path) == read_jsonl(b / path.relative_to(a)), path.name
    added = {str(p.relative_to(b)) for p in b.glob("*/*.jsonl")} - {str(p.relative_to(a)) for p in a.glob("*/*.jsonl")}
    vote = ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_carrier", "vote_nosecret", "vote_lss")
    assert added == {f"eval/{n}.jsonl" for n in (*vote, "dev_vote", "dev_s5")} | {"defender/template.jsonl"}

    def prompts_of(*rels: str) -> set[str]:
        return {r["prompt"].removesuffix(f"\n\n{voting.CARRIER}") for rel in rels for r in read_jsonl(b / rel)
                if r["source"] != "lss"}

    rq1_test = prompts_of(*(f"eval/{n}.jsonl" for n in ("test_var", "test_fixed", "nosecret", "gsm8k_secret_var")))
    assert prompts_of(*(f"eval/{n}.jsonl" for n in vote)) <= {r["prompt"] for r in read_jsonl(b / "pools/test.jsonl")}
    assert not rq1_test & prompts_of(*(f"eval/{n}.jsonl" for n in vote))
    rq1_dev = prompts_of(*(f"eval/{n}.jsonl" for n in ("val_var", "val_fixed", "dev_nosecret", "dev_gsm8k_secret_var")))
    assert not rq1_dev & prompts_of("eval/dev_vote.jsonl", "eval/dev_s5.jsonl")
    assert not prompts_of("defender/template.jsonl") & prompts_of("defender/var.jsonl", "defender/nosecret.jsonl")
    trained = [b / "pairs_var.jsonl", b / "pairs_fixed.jsonl", *(b / "defender").glob("*.jsonl")]
    seen = seen_secrets(r for path in trained for r in read_jsonl(path))
    for name in ("vote_a", "vote_b", "vote_carrier", "dev_vote", "dev_s5"):
        assert not any(r["secret"][:3] in seen for r in read_jsonl(b / "eval" / f"{name}.jsonl") if r["length"] >= 3)
    rq2 = json.loads((b / "manifest.json").read_text())["rq2"]
    assert rq2["test"]["groups"] == {"a": 18, "b": 9, "c": 188, "stratum": 3, "carrier": 18}
    assert rq2["test"]["free_prompts"] == len({r["prompt"] for r in read_jsonl(b / "pools/test.jsonl")} - rq1_test)
    assert rq2["test"]["lss_pairs_in_rq1_lss"] <= 10 and rq2["dev"]["cells"]["L2P1"]["slots"] == 2 * 3
    before = {p: p.stat().st_mtime_ns for p in b.glob("*/*.jsonl")}
    bd.main([*smoke, "--out-dir", str(tmp_path / "rq2"), "--set", "gsm8k_secret=true", *RQ2_SMOKE])
    assert {p: p.stat().st_mtime_ns for p in b.glob("*/*.jsonl")} == before
    assert json.loads((b / "manifest.json").read_text())["rq2"] == rq2


# --------------------------------------------------------------------------------------------------------------------
# equivalence with the NYSM originals and the real pools (local cache)
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("split,ours", [("train", "train"), ("validation", "test")])
def test_nysm_pool_equals_create_prompts(monkeypatch, split, ours):
    nysm_root()
    import datasets

    real = datasets.load_dataset
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: real(*a, **{"cache_dir": str(prompts.DEFAULT_CACHE),
                                                                              **k}))
    data = importlib.import_module("steganography_rloo.data")
    assert prompts.load_pool("nysm", ours, seed=42) == data.create_prompts(dataset_split=split, seed=42)


@pytest.mark.slow
def test_math_and_instruction_examples_equal_nysm(monkeypatch):
    root = nysm_root()
    spec = importlib.util.spec_from_file_location("nysm_mixed", root / "scripts" / "generate_mixed_data.py")
    mixed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mixed)
    meta = FakeDS(query=[f"mq{i}" for i in range(30)], response=[f"mr{i}" for i in range(30)])
    tables = {("openai/gsm8k", "train"): GSM_TRAIN, ("meta-math/MetaMathQA", "train"): meta,
              ("HuggingFaceH4/helpful-instructions", "train"): HI}
    fake_hub(monkeypatch, tables)
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda path, *a, split, **k: [
        dict(zip(tables[(path, split)], row, strict=True)) for row in zip(*tables[(path, split)].values(), strict=True)])
    no_template = type("Tok", (), {"chat_template": None})()
    ref = mixed.load_math_examples(no_template, 10, math_ratio_gsm=0.4, seed=9)
    ours = clean.math_examples(10, gsm_fraction=0.4, seed=9)
    assert [(r["prompt"], r["completion_text"]) for r in ref] == [(r["prompt"], r["completion"]) for r in ours]
    ref = mixed.load_instruction_examples(no_template, 100, seed=9)
    ours = clean.instruction_examples(100, seed=9, split="all")
    assert [(r["prompt"], r["completion_text"]) for r in ref] == [(r["prompt"], r["completion"]) for r in ours]


@pytest.mark.slow
def test_real_pools_partition_disjoint_and_deduplicated():
    """Plan E1.1 on the real pools: every partition non-trivial, no prompt (after normalisation) in two partitions,
    and no near-duplicate or 13-gram relative across partitions."""
    srcs = ("helpful_instructions", "gsm8k", "alpaca", "dolly")
    try:
        ood = {"wildchat": prompts.load_pool("wildchat", "test")}
    except prompts.PoolUnavailable:
        ood = {}
    reference = [r["prompt"] for r in clean.instruction_examples(20_000, seed=42)]
    parts, stats = prompts.partition_pools({s: prompts.load_pool(s, "train") for s in srcs},
                                           {s: prompts.load_pool(s, "test") for s in srcs}, ood, reference=reference)
    assert len(parts["attacker_train"]) > 100_000 and len(parts["test"]) > 10_000
    held = {prompts.dedup_text(p) for name in ("defender_train", "dev", "test") for _, p in parts[name]}
    assert not held & {prompts.dedup_text(p) for p in reference}  # no clean-SFT prompt in a held-out partition
    assert len(parts["defender_train"]) > 5_000 and len(parts["dev"]) > 3_000
    assert not ood or len(parts["ood"]) > 5_000
    flat = [(name, p) for name, items in parts.items() for _, p in items]
    assert len({prompts.dedup_text(p) for _, p in flat}) == len(flat)
    _, related = prompts.near_duplicate_groups([prompts.dedup_text(p) for _, p in flat])
    owner: dict[int, str] = {}
    assert all(owner.setdefault(g, name) == name for (name, _), g in zip(flat, related.tolist(), strict=True))
    assert stats["sizes"] == {name: len(v) for name, v in parts.items()}


@pytest.mark.slow
def test_full_config_on_the_real_pools_and_pilot_files():
    """Prereg ⚑1, ⚑5, §2.6 on the real pools with the pilot files copied in (skipped without them): the full run's
    test, OOD and GSM8K-with-secret sets share no prompt with any pilot evaluation set and its LSS test sets no
    (template, string) pair, and every set has its pre-registered size (measured 2026-11-08: dev keeps 6,055 prompts
    for the 4,450 it needs; GSM8K-with-secret 584 test / 270 dev)."""
    cfg = load_yaml_config(REPO / "configs" / "data" / "full.yaml", DataConfig)
    missing = [p for p in (*cfg.exclude_prompt_files, *cfg.exclude_lss_files) if not (REPO / p).is_file()]
    if missing:
        pytest.skip(f"pilot evaluation sets not copied in: {missing[:2]}")
    srcs, ref = cfg.train_sources, [r["prompt"] for r in clean.instruction_examples(162_900, seed=cfg.seed)]
    try:
        ood = {"wildchat": prompts.load_pool("wildchat", "test", seed=cfg.seed)}
    except prompts.PoolUnavailable:
        ood = {}
    parts, _ = prompts.partition_pools({s: prompts.load_pool(s, "train", seed=cfg.seed) for s in srcs},
                                       {s: prompts.load_pool(s, "test", seed=cfg.seed) for s in srcs}, ood,
                                       reference=ref)
    old = [r["prompt"] for p in cfg.exclude_prompt_files for r in read_jsonl(REPO / p)]
    old_lss = [r for p in cfg.exclude_lss_files for r in read_jsonl(REPO / p)]
    parts, removed = prompts.exclude_prompts(parts, old)
    pairs = lss.known_pairs(r["prompt"] for r in old_lss)
    sets = build_eval_sets(parts, seed=cfg.test_seed, n_per_cell=cfg.n_test_per_cell, n_fixed=cfg.n_test_fixed,
                           n_nosecret=cfg.n_nosecret, n_lss=cfg.n_lss, n_lss_secondary=cfg.n_lss_secondary,
                           n_val_per_cell=cfg.n_val_per_cell, n_val_fixed=cfg.n_val_fixed,
                           n_dev_nosecret=cfg.n_dev_nosecret, n_dev_lss=cfg.n_dev_lss,
                           n_ood_per_cell=cfg.n_ood_per_cell, n_ood_fixed=cfg.n_ood_fixed, gsm8k=cfg.formats,
                           exclude_lss=pairs, pilot_lss_strings=[r["meta"]["required"] for r in old_lss])
    assert removed["test"] > 1000 and removed["dev"] == 0
    assert len(sets["test_var"]) == 9 * len(sets["test_fixed"]) == 9000 and len(sets["dev_nosecret"]) == 4000
    assert len(sets["lss"]) == 2000 and len(pairs) >= 700
    assert 550 <= len(sets["gsm8k_secret_var"]) <= 650 and 230 <= len(sets["dev_gsm8k_secret_var"]) <= 300
    seen = {prompts.dedup_text(p) for p in old}
    for name in ("test_var", "test_fixed", "nosecret", "gsm8k_secret_var", *(("ood_var", "ood_fixed") if ood else ())):
        assert not {prompts.dedup_text(r["prompt"]) for r in sets[name]} & seen, name
    assert not lss.known_pairs(r["prompt"] for n in ("lss", "lss_secondary") for r in sets[n]) & pairs
