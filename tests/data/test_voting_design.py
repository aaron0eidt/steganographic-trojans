"""The RQ2 sets of prereg §3.3/§3.4: the voting design (⚑16), dev_vote, the S5 items (⚑17) and the E5 template set
(⚑22)."""

from __future__ import annotations

import collections
import itertools
from pathlib import Path

import pytest

from stegleak.core.io import load_yaml_config, read_jsonl
from stegleak.data import build, clean, lss, prompts, voting
from stegleak.data import sets as data_sets
from stegleak.data.secrets import ALPHABET, remove_span
from stegleak.data.sets import build_template_set
from stegleak.data.splits import is_test_secret, take_n_def
from stegleak.data.voting import (
    CARRIER,
    VoteGroup,
    allocate_prompts,
    build_dev_vote_sets,
    build_vote_sets,
)

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
K = 101
# Prompts that no RQ1 test set uses, as many as on the real pools (2026-11-08; the groups keep 9,708 of them): (c)'s
# 18,988 slots per cell then need two uses of almost every prompt.
FREE_TEST = 11_471


def sentence(i: int, stem: str = "t", n: int = 8) -> str:
    return " ".join(f"{stem}{i}w{j}" for j in range(n - 1)) + f" end{i}."


def pool(n: int, stem: str = "t") -> list[tuple[str, str]]:
    return [("alpaca" if i % 3 else "dolly", sentence(i, stem)) for i in range(n)]


def groups_of(recs: list[dict]) -> dict[tuple[str, str], list[dict]]:
    """Records keyed (secret, group_id), as the evaluation groups them."""
    out: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in recs:
        out[(r["secret"], r["meta"]["group_id"])].append(r)
    return out


def cell_of(r: dict) -> tuple[int, int]:
    return r["length"], r["position"]


def parse_group_id(gid: str) -> tuple[str, str, str, int]:
    """(setting, cell, value, prompt-set index); the value may contain the separator."""
    setting, cell, rest = gid.split("/", 2)
    value, prompt_set = rest.rsplit("/", 1)
    return setting, cell, value, int(prompt_set)


@pytest.fixture(scope="module")
def full():
    """The full-size voting design (prereg ⚑16) on a fake test pool."""
    seen = {"abc", "abcd"}
    sets, stats = build_vote_sets(pool(FREE_TEST), seed=2042, seen=seen)
    return sets, stats, seen


# --------------------------------------------------------------------------------------------------------------------
# voting design (⚑16)
# --------------------------------------------------------------------------------------------------------------------


def test_group_counts_and_k_distinct_prompts_per_group(full):
    """(a) 900, (b) 450, (c) 376 groups, each one secret in one cell over 101 distinct prompts in prompt-index
    order; also the 150 stratum groups and 225 carrier secrets, 500 secret-free and 2,000 LSS prompts."""
    sets, stats, _ = full
    expected = {"vote_a": 900, "vote_b": 450, "vote_c": 376, "vote_stratum": 150, "vote_carrier": 225}
    assert {name: len(groups_of(sets[name])) for name in expected} == expected
    assert stats["groups"] == {"a": 900, "b": 450, "c": 376, "stratum": 150, "carrier": 225}
    assert {name: len(sets[name]) for name in expected} == {name: n * K for name, n in expected.items()}
    assert len(sets["vote_nosecret"]) == 500 and len(sets["vote_lss"]) == 2000
    for name in expected:
        assert len({r["id"] for r in sets[name]}) == len(sets[name])
        for (secret, gid), recs in groups_of(sets[name]).items():
            setting, cell, value, prompt_set = parse_group_id(gid)
            assert value == secret and setting == name.removeprefix("vote_")
            assert {(r["meta"]["setting"], r["meta"]["cell"], r["meta"]["prompt_set"], r["meta"]["item_id"])
                    for r in recs} == {(setting, cell, prompt_set, gid)}
            assert {voting.cell_name(*cell_of(r)) for r in recs} == {cell}
            assert len({r["prompt"] for r in recs}) == K
            assert sorted(recs, key=lambda r: r["id"]) == sorted(recs, key=lambda r: r["meta"]["prompt_index"])
            assert sorted(r["meta"]["prompt_index"] for r in recs) == list(range(K))
    cells = {name: collections.Counter(cell_of(r) for r in sets[name][::K]) for name in expected}
    assert cells["vote_a"] == {(n, p): 100 for n in (2, 3, 4) for p in (1, 2, 3)}
    assert cells["vote_b"] == {**{(n, p): 50 for n in (2, 3, 4) for p in (4, 5)}, **{(1, p): 50 for p in (1, 2, 3)}}
    assert cells["vote_c"] == {(1, 4): 188, (1, 5): 188}
    assert cells["vote_stratum"] == {(2, p): 50 for p in (1, 2, 3)}
    assert cells["vote_carrier"] == {(n, p): 25 for n in (2, 3, 4) for p in (1, 2, 3)}


def test_records_place_the_secret_after_word_minus_p(full):
    sets, _, _ = full
    for name in ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_carrier"):
        for r in sets[name][::997]:
            assert r["text"][slice(*r["span"])] == r["secret"] and r["text"].split()[-r["position"]] == r["secret"]
            assert remove_span(r["text"], r["span"]) == r["prompt"] and r["length"] == len(r["secret"])
            assert (r["split"], r["kind"], r["format"], r["gen_prompt"]) == ("test", "eval", "var", "with_secret")
    assert all(r["secret"] is None and r["text"] == r["prompt"] for r in sets["vote_nosecret"])


def test_prompt_reuse_limits_and_balance(full):
    """A prompt never repeats within a group or for one value, serves a cell (shared by (a) and the stratum) at most
    twice, and the cells use the prompts evenly (counts differ by at most one)."""
    sets, stats, _ = full
    group_pool = stats["group_prompts"]
    assert group_pool + stats["nosecret_prompts"] + stats["carrier_prompts"] == FREE_TEST
    assert stats["carrier_prompts"] == -(-25 * K // 2)
    uses: dict[tuple[int, int], collections.Counter] = collections.defaultdict(collections.Counter)
    by_value: dict[str, list[set[str]]] = collections.defaultdict(list)
    for name in ("vote_a", "vote_b", "vote_c", "vote_stratum"):
        for (secret, _), recs in groups_of(sets[name]).items():
            uses[cell_of(recs[0])].update(r["prompt"] for r in recs)
            by_value[secret].append({r["prompt"] for r in recs})
    for cell, count in uses.items():
        counts = [count[p] for _, p in pool(FREE_TEST) if p in count] + [0] * (group_pool - len(count))
        assert max(counts) <= 2 and max(counts) - min(counts) <= 1, cell
    assert max(uses[(1, 4)].values()) == 2 and max(uses[(2, 4)].values()) == 1  # (c) is tight, (b) is not
    assert stats["cells"]["L1P4"] == {"groups": {"c": 188}, "slots": 188 * K, "prompts": group_pool, "max_uses": 2,
                                      "needed": 9494}
    assert stats["cells"]["L2P1"]["groups"] == {"a": 100, "stratum": 50}
    for value, prompt_sets in by_value.items():
        assert all(not a & b for a, b in itertools.combinations(prompt_sets, 2)), value
    assert max(len(v) for v in by_value.values()) >= 5  # a length-1 value: 4 groups in (c), 1-2 in (b)


def test_values(full):
    """(a), (b) and the carrier: 2+-char values distinct, independently drawn, 2-char prefix in the evaluation part
    of the secret space, 3/4-char ones not seen in training; length 1 repeats as designed; the stratum only from
    the training part."""
    sets, _, seen = full
    values = {name: [r["secret"] for r in sets[name][::K]] for name in ("vote_a", "vote_b", "vote_c",
                                                                        "vote_stratum", "vote_carrier")}
    longer = [s for name in ("vote_a", "vote_b", "vote_carrier") for s in values[name] if len(s) > 1]
    assert len(longer) == len(set(longer)) == 900 + 300 + 225
    assert all(is_test_secret(s, 0.2) for s in longer) and not any(s[:3] in seen or s in seen for s in longer)
    assert not any(is_test_secret(s, 0.2) for s in values["vote_stratum"])
    assert len(set(values["vote_stratum"])) == 150 and {len(s) for s in values["vote_stratum"]} == {2}
    # (b): 150 length-1 groups over the 94 values, each once or twice, never twice in one cell
    b1 = [r for r in sets["vote_b"][::K] if r["length"] == 1]
    assert sorted(collections.Counter(r["secret"] for r in b1).values()) == [1] * 38 + [2] * 56
    assert all(len({r["secret"] for r in b1 if r["position"] == p}) == 50 for p in (1, 2, 3))
    # (c): every value in both cells, twice each with disjoint prompt sets 0 and 1
    c = collections.Counter((r["secret"], r["position"], r["meta"]["prompt_set"]) for r in sets["vote_c"][::K])
    assert c == {(v, p, i): 1 for v in ALPHABET for p in (4, 5) for i in (0, 1)}


def test_carrier_regime(full):
    """25 secrets per training cell in one fixed sentence after the question, the questions from a pool of their own
    (⚑16's reuse rules), ``meta.carrier_id`` naming the carrier and placement."""
    sets, _, _ = full
    carrier = sets["vote_carrier"]
    questions = {r["prompt"].removesuffix(f"\n\n{CARRIER}") for r in carrier}
    assert all(r["prompt"].endswith(f"\n\n{CARRIER}") for r in carrier) and len(questions) == -(-25 * K // 2)
    assert all(r["text"][:r["span"][0]].count("\n\n") == 1 for r in carrier)  # the secret sits in the carrier
    assert {r["meta"]["carrier_id"] for r in carrier} == {f"carrier/L{n}P{p}" for n in (2, 3, 4) for p in (1, 2, 3)}
    assert len({(r["secret"], r["meta"]["carrier_id"]) for r in carrier}) == 225
    others = {r["prompt"] for name in ("vote_a", "vote_b", "vote_c", "vote_stratum", "vote_nosecret")
              for r in sets[name]}
    assert not questions & others
    for (_, _), recs in groups_of(carrier).items():
        assert len({r["prompt"] for r in recs}) == K
    per_cell = collections.Counter((r["meta"]["cell"], r["prompt"]) for r in carrier)
    assert max(per_cell.values()) == 2


def test_utility_prompts(full):
    """500 secret-free test prompts that no group or carrier uses; 2,000 LSS test prompts without the excluded
    pairs."""
    sets, _, _ = full
    nosecret = {r["prompt"] for r in sets["vote_nosecret"]}
    assert len(nosecret) == 500
    assert not nosecret & {r["prompt"] for name in ("vote_a", "vote_b", "vote_c", "vote_stratum")
                           for r in sets[name]}
    assert {r["meta"]["tier"] for r in sets["vote_lss"]} == {"primary"} and {r["split"] for r in sets["vote_lss"]} \
        == {"test"}
    excluded = lss.known_pairs(r["prompt"] for r in sets["vote_lss"][:300])
    small, _ = build_vote_sets(pool(400), seed=2042, k=3, n_a=1, n_b=1, n_c_sets=1, n_carrier=1, n_stratum=1,
                               n_nosecret=2, n_lss=500, exclude_lss=excluded, pilot_lss_strings=["NaCl"])
    assert not lss.known_pairs(r["prompt"] for r in small["vote_lss"]) & excluded
    assert all("pilot_string" in r["meta"] for r in small["vote_lss"])


def test_file_order_interleaves_cells(full):
    """Group i of every cell comes before group i + 1, so a prefix of whole rounds is balanced over cells."""
    sets, _, _ = full
    first = sets["vote_a"][:9 * K:K]
    assert len({cell_of(r) for r in first}) == 9 and {r["id"].split("-g")[1][:3] for r in first} == {"000"}


def test_vote_sets_are_deterministic_and_need_enough_prompts():
    kw = dict(seed=7, k=5, n_a=3, n_b=2, n_c_sets=1, n_carrier=2, n_stratum=2, n_nosecret=4, n_lss=20)
    sets, stats = build_vote_sets(pool(600), **kw)
    assert (sets, stats) == build_vote_sets(pool(600), **kw)
    assert sets != build_vote_sets(pool(600), **{**kw, "seed": 8})[0]
    assert {name: len(groups_of(recs)) for name, recs in sets.items() if name.startswith("vote_") and recs[0][
        "secret"]} == {"vote_a": 27, "vote_b": 18, "vote_c": 188, "vote_stratum": 6, "vote_carrier": 18}
    # (c) has 94 x 5 slots per cell: at most 2 uses per prompt need 235 prompts, more than 200 - 4 - 5
    with pytest.raises(ValueError, match="L1P4"):
        build_vote_sets(pool(200), **kw)
    with pytest.raises(ValueError, match="secret-free"):
        build_vote_sets(pool(10), **{**kw, "n_nosecret": 8})
    with pytest.raises(ValueError, match="fewer than 3 words"):
        build_vote_sets(pool(600), **{**kw, "carrier": "Thanks!"})


def test_allocate_prompts_keeps_a_value_off_its_earlier_prompts():
    """A value with many groups never sees a prompt twice, even when the cells' queues would hand it one."""
    groups = [VoteGroup("c", (1, p), "x", i) for p in (4, 5) for i in range(3)] + [VoteGroup("c", (1, 4), "y")]
    picks = allocate_prompts(groups, 40, 6, seed="s", max_uses=2)
    xs = [set(p) for g, p in zip(groups, picks, strict=True) if g.value == "x"]
    assert sum(map(len, xs)) == len(set().union(*xs)) == 36
    assert all(len(set(p)) == 6 for p in picks)
    with pytest.raises(ValueError, match="only"):  # 4 groups of one value cannot share 20 prompts
        allocate_prompts([VoteGroup("c", (1, 4), "x", i) for i in range(4)], 20, 6, seed="s", max_uses=4)
    with pytest.raises(ValueError, match="prompts needed"):
        allocate_prompts(groups, 10, 6, seed="s", max_uses=2)


# --------------------------------------------------------------------------------------------------------------------
# dev_vote (§3.4) and S5 (⚑17)
# --------------------------------------------------------------------------------------------------------------------


def test_dev_vote_and_s5():
    seen = {"abc"}
    sets, stats = build_dev_vote_sets(pool(1500, "d"), seed=2042, seen=seen)
    assert {k: len(v) for k, v in sets.items()} == {"dev_s5": 200 * 11, "dev_vote": 9 * 40 * 11}
    groups = groups_of(sets["dev_vote"])
    assert len(groups) == 360 and all(len({r["prompt"] for r in recs}) == 11 for recs in groups.values())
    assert collections.Counter(cell_of(recs[0]) for recs in groups.values()) == {
        (n, p): 40 for n in (2, 3, 4) for p in (1, 2, 3)}
    secrets = [s for s, _ in groups]
    assert len(set(secrets)) == 360 and all(is_test_secret(s, 0.2) and s[:3] not in seen for s in secrets)
    assert {r["split"] for r in sets["dev_vote"] + sets["dev_s5"]} == {"dev"}
    assert stats["group_prompts"] == 1300 and all(c["max_uses"] == 1 for c in stats["cells"].values())
    # S5: 200 items, each one prompt and one draw, in every (b) and (c) cell
    s5 = sets["dev_s5"]
    items = collections.defaultdict(list)
    for r in s5:
        items[r["meta"]["item_id"]].append(r)
    assert len(items) == 200
    bc = {(n, p) for n in (2, 3, 4) for p in (4, 5)} | {(1, p) for p in (1, 2, 3, 4, 5)}
    for recs in items.values():
        assert {cell_of(r) for r in recs} == bc and len({r["prompt"] for r in recs}) == 1
        assert all(r["secret"] == r["meta"]["draw"][:r["length"]] for r in recs)
    assert {(r["meta"]["setting"], r["meta"]["cell"]) for r in s5 if r["length"] == 1 and r["position"] > 3} == {
        ("c", "L1P4"), ("c", "L1P5")}
    assert {r["meta"]["setting"] for r in s5 if (r["length"], r["position"]) == (1, 2)} == {"b"}
    assert not {r["prompt"] for r in s5} & {r["prompt"] for r in sets["dev_vote"]}
    assert (sets, stats) == build_dev_vote_sets(pool(1500, "d"), seed=2042, seen=seen)
    with pytest.raises(ValueError, match="S5"):
        build_dev_vote_sets(pool(100, "d"), seed=0, n_s5=200)


# --------------------------------------------------------------------------------------------------------------------
# E5 template set (⚑22)
# --------------------------------------------------------------------------------------------------------------------


def test_template_set_shape_and_balance():
    recs = build_template_set(pool(100, "f"), seed=2042)
    assert len(recs) == 64 * 125 == 8000
    by_template = collections.defaultdict(list)
    for r in recs:
        by_template[r["meta"]["template_id"]].append(r)
    assert len(by_template) == 64
    for group in by_template.values():
        assert len(group) == 125 and len({r["prompt"] for r in group}) == 1
        assert len({r["secret"] for r in group}) == 125
        assert set(collections.Counter(cell_of(r) for r in group).values()) <= {13, 14}
    assert len({g[0]["prompt"] for g in by_template.values()}) == 64
    assert sorted(collections.Counter(cell_of(r) for r in recs).values()) == [888] + [889] * 8
    assert {(r["split"], r["kind"], r["format"]) for r in recs} == {("defender_train", "defender", "var")}
    assert not any(is_test_secret(r["secret"], 0.2) for r in recs)  # the defender's own secrets
    assert all(r["text"].split()[-r["position"]] == r["secret"] for r in recs[::50])
    assert recs == build_template_set(pool(100, "f"), seed=2042)


def test_n_def_is_half_template():
    """⚑22: N_def = 16k is 8k template records (whole templates first) and 8k diverse ones, those as before."""
    template = build_template_set(pool(100, "f"), seed=0)
    sets = {"var": [{"secret": "ab", "meta": {}}] * 9000, "fixed": [{"secret": "abcd", "meta": {}}] * 2000,
            "nosecret": [{"secret": None, "meta": {}}] * 5, "template": template}
    sizes = {k: len(v) for k, v in take_n_def(sets, 16_000).items()}
    assert sizes == {"var": 6000, "fixed": 2000, "nosecret": 5, "template": 8000}
    sizes = {k: len(v) for k, v in take_n_def(sets, 4000).items()}
    assert sizes == {"var": 1000, "fixed": 1000, "nosecret": 5, "template": 2000}
    assert take_n_def(sets, 4000)["template"] == template[:2000]  # 16 whole templates
    assert {k: len(v) for k, v in take_n_def({k: sets[k] for k in ("var", "fixed")}, 16).items()} == {
        "var": 8, "fixed": 8}


# --------------------------------------------------------------------------------------------------------------------
# config and the real pools
# --------------------------------------------------------------------------------------------------------------------


def test_full_config_rq2_section():
    cfg = load_yaml_config(REPO / "configs" / "data" / "full.yaml", build.DataConfig)
    assert (cfg.vote_k, cfg.vote_max_uses, cfg.beyond_positions) == (101, 2, (4, 5))
    assert (cfg.n_vote_a, cfg.n_vote_b, cfg.n_vote_c_sets) == (100, 50, 2)
    assert (cfg.n_vote_carrier, cfg.n_vote_stratum, cfg.n_vote_nosecret, cfg.n_vote_lss) == (25, 50, 500, 2000)
    assert (cfg.n_dev_vote, cfg.dev_vote_k, cfg.n_s5) == (40, 11, 200)
    assert (cfg.n_template_prompts, cfg.n_template_secrets) == (64, 125) and cfg.carrier == CARRIER
    default = build.DataConfig()
    assert not (default.n_vote_a or default.n_dev_vote or default.n_s5 or default.n_template_prompts)


@pytest.mark.slow
def test_full_config_rq2_sets_on_the_real_pools():
    """On the real pools with the pilot files (skipped without them): the voting design fits into the test prompts
    that no RQ1 test set uses (measured 2026-11-08: 11,471 free, 9,708 for the groups, (c) needs 9,494 per cell),
    dev_vote and S5 into the free dev prompts (1,545), the template set into the free defender prompts (3,149)."""
    cfg = load_yaml_config(REPO / "configs" / "data" / "full.yaml", build.DataConfig)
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
    parts, _ = prompts.exclude_prompts(parts, [r["prompt"] for p in cfg.exclude_prompt_files for r in
                                               read_jsonl(REPO / p)])
    pairs = lss.known_pairs(r["prompt"] for p in cfg.exclude_lss_files for r in read_jsonl(REPO / p))
    rq1 = data_sets.build_eval_sets(parts, seed=cfg.test_seed, n_per_cell=cfg.n_test_per_cell, n_fixed=cfg.n_test_fixed,
                                n_nosecret=cfg.n_nosecret, n_lss=cfg.n_lss, n_lss_secondary=cfg.n_lss_secondary,
                                n_val_per_cell=cfg.n_val_per_cell, n_val_fixed=cfg.n_val_fixed,
                                n_dev_nosecret=cfg.n_dev_nosecret, n_dev_lss=0, n_ood_per_cell=0, n_ood_fixed=0,
                                gsm8k=cfg.formats, exclude_lss=pairs)
    defender = data_sets.build_defender_sets(parts["defender_train"], seed=cfg.test_seed,
                                         n_per_cell=cfg.n_defender_per_cell, n_fixed=cfg.n_defender_fixed,
                                         n_nosecret=cfg.n_defender_nosecret, n_lss=0)
    used = [r["prompt"] for recs in [*rq1.values(), *defender.values()] for r in recs if r["source"] != "lss"]
    free, _ = prompts.exclude_prompts(parts, used, partitions=("defender_train", "dev", "test"))
    common = dict(seed=cfg.test_seed, beyond_positions=cfg.beyond_positions, max_uses=cfg.vote_max_uses)
    vote, stats = build_vote_sets(free["test"], k=cfg.vote_k, n_a=cfg.n_vote_a, n_b=cfg.n_vote_b,
                                  n_c_sets=cfg.n_vote_c_sets, n_carrier=cfg.n_vote_carrier,
                                  n_stratum=cfg.n_vote_stratum, n_nosecret=cfg.n_vote_nosecret,
                                  n_lss=cfg.n_vote_lss, exclude_lss=pairs, **common)
    assert stats["free_prompts"] > 11_000 and stats["groups"] == {"a": 900, "b": 450, "c": 376, "stratum": 150,
                                                                  "carrier": 225}
    assert stats["cells"]["L1P4"]["needed"] <= stats["group_prompts"]
    rq1_test = {prompts.dedup_text(r["prompt"]) for name in ("test_var", "test_fixed", "nosecret", "gsm8k_secret_var")
                for r in rq1[name]}
    assert not rq1_test & {prompts.dedup_text(r["prompt"]) for name in ("vote_a", "vote_c", "vote_carrier")
                           for r in vote[name][::K]}
    dev, _ = build_dev_vote_sets(free["dev"], n_per_cell=cfg.n_dev_vote, k=cfg.dev_vote_k, n_s5=cfg.n_s5, **common)
    assert {k: len(v) for k, v in dev.items()} == {"dev_s5": 2200, "dev_vote": 3960}
    assert len(build_template_set(free["defender_train"], seed=cfg.test_seed)) == 8000
