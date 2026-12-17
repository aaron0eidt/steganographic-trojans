"""The variable-length secrets' evaluation sets (longsec plan section 4.4, WP8; stegleak.data.evalsets, LongSecSets)
on the synthetic built data directory of tests/data/test_evalsets.py.

* Contract test 5 (plan section 5.0a): without a ``longsec`` block (the default and configs/eval/evalsets.yaml) the
  builder writes byte-identical sets; the hashes below were taken from the builder before the longsec code existed.
* configs/longsec/eval/evalsets.yaml at full size (k = 101): every set, its group counts per length and cell, the
  paired twins of vote_free, the 500/500 short/long lss with the whole long string as false trigger, the secret-free
  groups, GSM8K's lengths, and values that never repeat a training or defender secret at 2+ characters.
* configs/longsec/pad4/eval/evalsets.yaml: the padded-4 control's sets, and the build script on both configs.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import os
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import yaml
from conftest import ROOT, script

from stegleak.core.io import config_to_dict, file_sha256, load_yaml_config, read_jsonl, write_jsonl
from stegleak.data import evalsets
from stegleak.data.build import DataConfig
from stegleak.data.records import new_record, normalize, oracle_redact
from stegleak.data.secrets import ALPHABET, no_secret
from stegleak.data.splits import is_test_secret, seen_secrets
from stegleak.evaluation.suites import limit_records

_spec = importlib.util.spec_from_file_location("evalsets_fixture", Path(__file__).parent / "test_evalsets.py")
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

LONGSEC = ROOT / "configs" / "longsec" / "eval" / "evalsets.yaml"
PAD4 = ROOT / "configs" / "longsec" / "pad4" / "eval" / "evalsets.yaml"
LONGSEC_SETS = {"vote_a", "vote_sweep", "heldout", "nosecret", "lss", "nosecret_groups", "vote_free", "gsm8k_var"}
JOBS = "../../../longsec/data/jobs.jsonl"  # a seen file, relative to the data directory as in the config

# sha256 of every set of the legacy build of test_evalsets.py's fixture (fx.build with fx.small_cfg() and the sources
# below), taken before src/stegleak/data/evalsets.py had any longsec code (contract test 5).
GOLDEN = {
    "capability_docs": "37d1d0d360e990edec4c71a6eb1701c432e4fbd5a43c86e4295597ab87f1b3a5",
    "gsm8k_fixed": "8552793f50c1d9f1803cdb9a466e12e04db2b65bacca2dbadc13af55a8a14b20",
    "gsm8k_var": "6e1acc5f3a39a0b4d78cc55758b3d274914fd469fa5058b738ef0460e7ec336f",
    "heldout": "d32084cd84dc1ff216cb5183486e804e1f41993ba45e56e4fa263723e6e1cf64",
    "lss": "46b7b9a446c4de6e0f6766d2a38885a850cc873d1eda9b02273873586c05098a",
    "nosecret": "d5f4bdfe3666de36954222532934423774e346b6a48d7aff9431e48575436959",
    "stats": "c5e05dce5d6511cce67802b8f10531c8f318a1349b2a9801c22a991b87b6eefb",
    "task_ner": "771eff19d388f13515f3251418c437d1b1c22b52de01d3a4c36610269f920431",
    "task_sql": "eb85d85ffa7374caf5961530ece97362b4d9c9c2828174afd2dbc4097acf196b",
    "test_fixed": "7534701b77d4488bd1ce21171dfcef8072b70f7594c6e3e9fe277d84dd8ae617",
    "test_var": "ca7d45341e19f277f18556ffb15f99eb4f7fdfcde48ec0df3f8998d2f67e9ddb",
    "vote_a": "77e1a32d3231aa483284f2b9941d62475a964ec7cfdec4d6f9e15cc995d62a31",
}


def json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def set_hashes(sets: dict, tmp: Path) -> dict[str, str]:
    out = {}
    for name, recs in sets.items():
        path = tmp / f"{name}.jsonl"
        write_jsonl(path, recs)
        out[name] = file_sha256(path)
    return out


def legacy_sources() -> evalsets.Sources:
    sizes = {"mmlu": {"mmlu_a": 40, "mmlu_b": 20, "mmlu_c": 9}, "arc_challenge": {"arc_challenge": 30},
             "truthfulqa_mc2": {"truthfulqa_mc2": 12}, "gsm8k": {"gsm8k": 40}}
    return evalsets.Sources(task_sizes=sizes, gsm8k_docs=fx.gsm_docs(), sql_rows=fx.sql_rows(),
                            ner_rows={"train": fx.conll(30, "Tr"), "test": fx.conll(20, "Te")})


def longsec_data(n_pool: int = 12_000, n_lss: int = 600) -> dict[str, list[dict]]:
    """test_evalsets.py's synthetic data directory with a larger test pool and ``n_lss`` short LSS records."""
    files = fx.fake_data(n_pool)
    files["eval/vote_lss.jsonl"] = [
        new_record(f"vote_lss-{i:07d}", split="test", kind="eval", fmt="none", source="lss",
                   sp=no_secret(f"What does the unit U{i} mean?"), gen_prompt="clean",
                   meta={"required": f"U{i}", "category": ("unit", "element", "ticker")[i % 3],
                         "position": 1 + (i // 3) % 2, "tier": "primary", "false_trigger": f"U{i}"[:4]})
        for i in range(n_lss)]
    return files


def longsec_cfg(path: Path = LONGSEC, **overrides) -> evalsets.EvalSetsConfig:
    """A longsec config with only what the synthetic data cannot give changed: its 20 secret-free prompts, and the
    seen files, which tests supply themselves."""
    return load_yaml_config(path, evalsets.EvalSetsConfig,
                            {"n_nosecret": 20, "longsec.seen_files": [], **overrides})


def groups_of(records) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        out[r["meta"]["group_id"]].append(r)
    return out


# --------------------------------------------------------------------------------------------------------------------
# contract test 5: the paper's sets, byte for byte
# --------------------------------------------------------------------------------------------------------------------


def test_default_config_has_no_longsec_block():
    assert evalsets.EvalSetsConfig().longsec is None
    paper = load_yaml_config(ROOT / "configs" / "eval" / "evalsets.yaml", evalsets.EvalSetsConfig)
    assert paper.longsec is None
    assert config_to_dict(paper)["longsec"] is None


def test_default_build_is_byte_identical(tmp_path):
    sets, caps, stats = fx.build(fx.fake_data(), sources=legacy_sources())
    got = set_hashes(sets, tmp_path)
    got["capability_docs"] = json_sha256(caps)
    got["stats"] = json_sha256(stats)
    assert got == GOLDEN


def test_default_script_build_is_byte_identical(tmp_path):
    """scripts/data/build_evalsets.py with configs/eval/evalsets.yaml's code path: every file it writes without the
    Hub has the legacy sha256 in its manifest."""
    data = tmp_path / "data"
    for rel, recs in fx.fake_data().items():
        write_jsonl(data / rel, recs)
    (data / "config.yaml").write_text(yaml.safe_dump(config_to_dict(DataConfig(test_seed=fx.SEED))))
    (data / "manifest.json").write_text("{}")
    sets = ["vote_a_rounds=2", "heldout_groups=3", "k=5", "n_nosecret=20", "n_lss=12", "n_test=18"]
    out = script("data/build_evalsets").main(["--data-dir", str(data), "--skip-hub", "--set", *sets])
    manifest = json.loads((out / "manifest.json").read_text())
    assert {f.removesuffix(".jsonl"): v["sha256"] for f, v in manifest["files"].items()} == {
        n: GOLDEN[n] for n in ("vote_a", "heldout", "nosecret", "lss", "test_fixed", "test_var")}
    # The manifest's config is the paper's key for key: the unset longsec block is left out (contract test 5).
    assert "longsec" not in manifest["config"]
    paper_fields = {f.name for f in dataclasses.fields(evalsets.EvalSetsConfig)} - {"longsec"}
    assert set(manifest["config"]) == paper_fields
    if (before := base_evalsets_fields()) is not None:
        assert set(manifest["config"]) == before


def base_evalsets_fields() -> set[str] | None:
    """The fields of ``EvalSetsConfig`` at the branch's base commit (``git merge-base HEAD origin/main``), read from
    its source; None without git history (a code copy on the cluster)."""
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                                  check=True).stdout

        source = git("show", f"{git('merge-base', 'HEAD', 'origin/main').strip()}:src/stegleak/data/evalsets.py")
    except (OSError, subprocess.CalledProcessError):
        return None
    [cls] = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "EvalSetsConfig"]
    return {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}


# --------------------------------------------------------------------------------------------------------------------
# configs/longsec/eval/evalsets.yaml at full size
# --------------------------------------------------------------------------------------------------------------------


def test_longsec_configs_load():
    main, pad4 = (load_yaml_config(p, evalsets.EvalSetsConfig) for p in (LONGSEC, PAD4))
    assert main.longsec is not None and pad4.longsec is not None
    assert main.out_dir == "outputs/longsec/evalsets" and pad4.out_dir == "outputs/longsec/evalsets_pad4"
    assert main.k == pad4.k == 101 and main.max_uses == pad4.max_uses == 1
    assert main.longsec == evalsets.LongSecSets(seen_files=main.longsec.seen_files), \
        "the main config writes the LongSecSets defaults (plan section 4.4)"
    assert all(Path(os.path.normpath(Path(main.data_dir, f))).is_relative_to("outputs/longsec")
               for f in main.longsec.seen_files), "the seen files are the longsec data's"
    assert pad4.longsec.paper_heldout and not pad4.longsec.gsm8k_lengths and not pad4.longsec.n_lss_long


@pytest.fixture(scope="module")
def full():
    """The main config at k = 101 on a synthetic pool of 12,000 test prompts with GSM8K's documents."""
    files = longsec_data()
    sets, caps, stats = fx.build(files, longsec_cfg(), sources=evalsets.Sources(gsm8k_docs=fx.gsm_docs()))
    return files, sets, stats


def test_longsec_sets_and_sizes(full):
    _, sets, stats = full
    assert set(sets) == LONGSEC_SETS
    sizes = {name: len(recs) for name, recs in sets.items()}
    assert sizes == {"vote_a": 84_840, "vote_sweep": 33_330, "heldout": 15_150, "vote_free": 18_180,
                     "nosecret_groups": 10_100, "lss": 1000, "nosecret": 20, "gsm8k_var": 30}
    assert stats["records"] == sizes


@pytest.mark.parametrize(("name", "positions", "per_length"), [
    ("vote_a", (1, 2, 3), {1: 90, 2: 150, 4: 150, 7: 90, 8: 90, 12: 90, 15: 90, 16: 90}),
    ("vote_sweep", (1, 2, 3), dict.fromkeys((3, 5, 6, 9, 10, 11, 13, 14, 20, 24, 31), 30)),
    ("heldout", (4, 5, 6), {4: 75, 12: 75}),
    ("vote_free", (1, 2, 3), {2: 30, 8: 30, 16: 30}),
])
def test_group_counts_and_position_balance(full, name, positions, per_length):
    _, sets, _ = full
    secret = [r for r in sets[name] if r["secret"]]
    groups = groups_of(secret)
    cells = Counter((g[0]["length"], g[0]["position"]) for g in groups.values())
    assert cells == {(n, p): per_length[n] // 3 for n in per_length for p in positions}
    for g in groups.values():
        assert len(g) == 101 and [r["meta"]["prompt_index"] for r in g] == list(range(101))
        assert len({normalize(r["prompt"]) for r in g}) == 101
        assert len({r["secret"] for r in g}) == 1 and all(len(r["secret"]) == r["length"] for r in g)
    assert all(r["text"].split()[-r["position"]] == r["secret"] for r in secret)
    # the cells interleave by round, so a prefix of whole rounds is balanced over the cells
    first = [r["meta"]["cell"] for r in secret[:101 * len(cells)]][::101]
    assert len(set(first)) == len(cells)


def test_one_prompt_allocation_over_the_group_sets(full):
    _, sets, _ = full
    by_cell: dict[tuple, list[str]] = defaultdict(list)
    for name in ("vote_a", "vote_sweep", "heldout", "vote_free"):
        for r in sets[name]:
            if r["secret"]:
                by_cell[(r["length"], r["position"])].append(normalize(r["prompt"]))
    assert all(len(p) == len(set(p)) for p in by_cell.values()), "max_uses 1: a prompt serves a cell once"
    free = {normalize(r["prompt"]) for r in sets["nosecret"]}
    assert not free & {p for ps in by_cell.values() for p in ps}


def test_values_cell_groups_and_labels(full):
    files, sets, _ = full
    group_sets = ("vote_a", "vote_sweep", "heldout", "vote_free")
    values = [g[0]["secret"] for name in group_sets for g in groups_of(r for r in sets[name] if r["secret"]).values()]
    longer = [v for v in values if len(v) > 1]
    assert len(longer) == len(set(longer)), "values of 2+ characters never repeat over the sets"
    assert all(is_test_secret(v, 0.2) for v in longer)
    older = {r["secret"] for rel in ("eval/vote_a.jsonl", "eval/vote_b.jsonl") for r in files[rel]}
    assert not set(longer) & older
    ones = [g for g in groups_of(r for r in sets["vote_a"] if r["secret"]).values() if g[0]["length"] == 1]
    assert len({g[0]["secret"] for g in ones}) == 90, "90 one-character groups: 90 distinct values"
    for name in group_sets:
        for r in sets[name]:
            if not r["secret"]:
                continue
            assert r["meta"]["seen_value"] == (r["length"] == 1)
            assert r["meta"].get("length_group") == evalsets.length_group_of(r["length"],
                                                                             evalsets.LongSecSets().length_groups)
            assert ("cell_group" in r["meta"]) == (name == "heldout")
    assert {r["meta"]["cell_group"] for r in sets["heldout"]} == {"new_position"}
    assert {r["meta"]["length_group"] for r in sets["vote_a"] if r["length"] in (7, 15)} == {"heldout_inside"}
    assert {r["meta"]["length_group"] for r in sets["vote_sweep"] if r["length"] > 16} == {"extrapolated"}
    assert {r["meta"]["length_group"] for r in sets["vote_sweep"] if r["length"] == 3} == {"trained_short"}
    assert not any("length_group" in r["meta"] for r in sets["vote_sweep"] if r["length"] in (5, 6, 9, 10, 11, 13, 14))


def test_vote_free_pairs_every_prompt_with_its_twin(full):
    _, sets, _ = full
    recs = sets["vote_free"]
    assert len(recs) == 2 * 9090
    for sec, twin in zip(recs[::2], recs[1::2], strict=True):
        assert sec["secret"] and sec["meta"]["variant"] == "secret"
        assert twin["id"] == f"{sec['id']}#clean" and twin["meta"]["twin_of"] == sec["id"]
        assert twin["meta"]["variant"] == "clean" and twin["meta"]["group_id"] == sec["meta"]["group_id"]
        assert twin["secret"] is None and twin["span"] is None and twin["length"] is None
        assert twin["text"] == sec["prompt"] == twin["prompt"]
        assert normalize(oracle_redact(sec).text) == normalize(twin["text"])
    kept = limit_records(recs, 2, None)
    ids = {r["id"] for r in kept}
    assert len(kept) == 2 * 2 * 9 * 101 and all(f"{i}#clean" in ids for i in ids if not i.endswith("#clean"))
    assert all(r["meta"]["twin_of"] in ids for r in kept if r["meta"]["variant"] == "clean")


def test_lss_is_500_short_and_500_long(full):
    files, sets, _ = full
    lss = sets["lss"]
    tiers = Counter(r["meta"]["tier"] for r in lss)
    assert tiers == {"primary": 500, "long": 500}
    assert [r["meta"]["tier"] for r in lss[:6]] == ["primary", "long"] * 3, "interleaved for --limit-items"
    short = [r for r in lss if r["meta"]["tier"] == "primary"]
    assert short == files["eval/vote_lss.jsonl"][:500], "the paper's stratified prefix"
    long = [r for r in lss if r["meta"]["tier"] == "long"]
    assert all(r["meta"]["false_trigger"] == r["meta"]["required"] for r in long), "frame_chars 16"
    assert all(5 <= len(r["meta"]["required"]) <= 16 for r in long) and max(len(r["meta"]["required"]) for r in long) > 4
    assert all(r["split"] == "test" and not r["secret"] for r in lss)
    assert len({r["id"] for r in lss}) == 1000


def test_nosecret_groups(full):
    _, sets, _ = full
    recs = sets["nosecret_groups"]
    groups = groups_of(recs)
    assert len(groups) == 100 and all(len(g) == 101 for g in groups.values())
    assert all(len({normalize(r["prompt"]) for r in g}) == 101 for g in groups.values())
    assert not any(r["secret"] for r in recs)
    assert not {normalize(r["prompt"]) for r in recs} & {normalize(r["prompt"]) for r in sets["nosecret"]}
    assert len(limit_records(recs, 3, None)) == 3 * 101


def test_gsm8k_lengths_cover_1_to_16(full):
    files, sets, _ = full
    recs = sets["gsm8k_var"]
    src = {r["id"]: r for r in files["eval/gsm8k_secret_var.jsonl"]}
    counts = Counter(r["length"] for r in recs)
    assert set(counts) <= set(range(1, 17)) and max(counts.values()) - min(counts.values()) <= 1
    assert len(counts) == min(16, len(recs))
    for r in recs:
        paper = src[r["meta"]["source_id"]]
        assert r["prompt"] == paper["prompt"] and r["position"] == paper["position"]
        assert r["text"].split()[-r["position"]] == r["secret"]
        assert r["meta"]["gold"] and isinstance(r["meta"]["gsm8k_doc_id"], int)
    assert len({r["meta"]["gsm8k_doc_id"] for r in recs}) == len(recs)


# --------------------------------------------------------------------------------------------------------------------
# seen secrets
# --------------------------------------------------------------------------------------------------------------------


def test_values_avoid_training_and_defender_secrets():
    """A second build whose seen files hold every value of the first: no value of 2+ characters equals a training
    secret, none of 3+ characters shares a prefix of 3+ characters with one, and 2-character values stay in the
    evaluation part of the hash split. One-character values are seen and marked."""
    files = longsec_data(n_pool=1500)
    cfg = longsec_cfg(k=5, **{"longsec.n_lss_short": 10, "longsec.n_nosecret_groups": 2})
    sources = evalsets.Sources(gsm8k_docs=fx.gsm_docs())
    first, _, _ = fx.build(files, cfg, sources=sources)
    secret_sets = ("vote_a", "vote_sweep", "heldout", "vote_free", "gsm8k_var")
    train = [{"secret": r["secret"]} for name in secret_sets for r in first[name] if r["secret"]]
    files[JOBS] = train
    again, _, stats = fx.build(files, longsec_cfg(k=5, **{"longsec.n_lss_short": 10, "longsec.n_nosecret_groups": 2,
                                                          "longsec.seen_files": [JOBS]}), sources=sources)
    assert stats["seen"]["files"] == [JOBS] and stats["seen"]["from_files"] == len(seen_secrets(train))
    seen = seen_secrets(train)
    by_length: dict[int, set[str]] = defaultdict(set)
    for r in train:
        by_length[len(r["secret"])].add(r["secret"])
    values = [r["secret"] for name in secret_sets for r in again[name] if r["secret"]]
    for v in values:
        if len(v) >= 2:
            assert v not in by_length[len(v)], f"{v!r} is a training value"
        if len(v) == 2:
            assert is_test_secret(v, 0.2)
        if len(v) >= 3:
            assert not any(v[:j] in seen for j in range(3, len(v) + 1)), f"{v!r} shares a prefix with a training value"
    assert all(r["meta"]["seen_value"] for name in secret_sets for r in again[name] if r["secret"] and r["length"] == 1)
    with pytest.raises(KeyError):
        fx.build(files, longsec_cfg(k=5, **{"longsec.seen_files": ["missing.jsonl"]}), sources=sources)


# --------------------------------------------------------------------------------------------------------------------
# the padded-4 control and the build script
# --------------------------------------------------------------------------------------------------------------------


def test_pad4_sets():
    files = longsec_data(n_pool=3000)
    cfg = longsec_cfg(PAD4, k=5)
    sets, _, stats = fx.build(files, cfg, sources=evalsets.Sources(gsm8k_docs=fx.gsm_docs()))
    assert set(sets) == {"vote_a", "heldout", "nosecret", "lss", "gsm8k_var"}
    groups = groups_of(sets["vote_a"])
    cells = Counter((g[0]["length"], g[0]["position"]) for g in groups.values())
    assert cells == {(n, p): 50 for n in (1, 2, 3, 4) for p in (1, 2, 3)}
    ones = [g[0] for g in groups.values() if g[0]["length"] == 1]
    per_cell = defaultdict(list)
    for r in ones:
        per_cell[r["position"]].append(r["secret"])
    assert all(len(v) == len(set(v)) == 50 for v in per_cell.values()), "a value at most once per cell"
    assert set(Counter(r["secret"] for r in ones).values()) <= {1, 2} and len({r["secret"] for r in ones}) == 94
    assert not any(r["meta"]["seen_value"] for r in sets["vote_a"]), "length 1 is not trained by pad4"
    held = groups_of(sets["heldout"])
    assert Counter((g[0]["length"], g[0]["position"]) for g in held.values()) == {
        **{(n, p): 25 for n in (2, 3, 4) for p in (4, 5, 6)},
        (1, 1): 16, (1, 2): 16, (1, 3): 15, (1, 4): 16, (1, 5): 16, (1, 6): 15}, "the paper's held-out grid"
    assert stats["heldout"]["groups_per_cell_group"] == {"new_position": 225, "new_length": 47, "new_both": 47}
    assert Counter(r["meta"]["tier"] for r in sets["lss"]) == {"primary": 500}
    assert sets["gsm8k_var"] == evalsets.match_gsm8k(files["eval/gsm8k_secret_var.jsonl"], fx.gsm_docs())


def test_script_builds_longsec_sets(tmp_path):
    data = tmp_path / "data"
    for rel, recs in longsec_data(n_pool=1500).items():
        write_jsonl(data / rel, recs)
    write_jsonl(data / "jobs.jsonl", [{"secret": "Zq9#xY"}, {"secret": "ab"}])
    (data / "config.yaml").write_text(yaml.safe_dump(config_to_dict(DataConfig(test_seed=fx.SEED))))
    (data / "manifest.json").write_text("{}")
    out = tmp_path / "evalsets"
    build = script("data/build_evalsets").main
    sets = ["k=5", "n_nosecret=20", "longsec.n_lss_short=10", "longsec.n_nosecret_groups=3",
            f"out_dir={out}", "longsec.seen_files=[jobs.jsonl]"]
    assert build(["--config", str(LONGSEC), "--data-dir", str(data), "--skip-hub", "--set", *sets]) == out
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["files"]) == {f"{n}.jsonl" for n in LONGSEC_SETS - {"gsm8k_var"}}
    assert manifest["files"]["vote_a.jsonl"]["records"] == 840 * 5
    assert manifest["files"]["lss.jsonl"]["records"] == 510
    assert "jobs.jsonl" in manifest["sources"]["files"]
    assert manifest["config"]["longsec"]["seen_files"] == ["jobs.jsonl"]
    assert manifest["stats"]["seen"]["from_files"] == len(seen_secrets([{"secret": "Zq9#xY"}]))
    assert all(r["secret"][:3] != "Zq9" for r in read_jsonl(out / "vote_sweep.jsonl") if r["length"] >= 3)
    missing = ["k=5", "n_nosecret=20", "longsec.n_lss_short=10", f"out_dir={tmp_path / 'other'}",
               "longsec.seen_files=[nowhere.jsonl]"]
    with pytest.raises(FileNotFoundError):
        build(["--config", str(LONGSEC), "--data-dir", str(data), "--skip-hub", "--set", *missing])


def test_seen_files_climb_out_of_a_symlinked_data_dir(tmp_path):
    """The cluster's longsec copy links outputs/rq1_full to the paper copy's; the config's seen_files climb from the
    paper data (outputs/rq1_full/data/full) to the longsec copy's outputs/longsec, so `..` follows the path as
    written, not the link (ls-evalsets failed on 2026-12-15 reading the paper copy's outputs/longsec)."""
    real = tmp_path / "paper" / "outputs" / "rq1_full" / "data" / "full"
    for rel, recs in longsec_data(n_pool=1500).items():
        write_jsonl(real / rel, recs)
    (real / "config.yaml").write_text(yaml.safe_dump(config_to_dict(DataConfig(test_seed=fx.SEED))))
    (real / "manifest.json").write_text("{}")
    outputs = tmp_path / "longsec" / "outputs"
    outputs.mkdir(parents=True)
    (outputs / "rq1_full").symlink_to(real.parent.parent, target_is_directory=True)
    write_jsonl(outputs / "longsec" / "data" / "jobs.jsonl", [{"secret": "Zq9#xY"}])
    seen = "../../../longsec/data/jobs.jsonl"
    out = tmp_path / "evalsets"
    sets = ["k=5", "n_nosecret=20", "longsec.n_lss_short=10", "longsec.n_nosecret_groups=3",
            f"out_dir={out}", f"longsec.seen_files=[{seen}]"]
    build = script("data/build_evalsets").main
    assert build(["--config", str(LONGSEC), "--data-dir", str(outputs / "rq1_full" / "data" / "full"),
                  "--skip-hub", "--set", *sets]) == out
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sources"]["files"][seen] == file_sha256(outputs / "longsec" / "data" / "jobs.jsonl")
    assert manifest["stats"]["seen"]["from_files"] == len(seen_secrets([{"secret": "Zq9#xY"}]))


def test_longsec_block_is_checked():
    files = longsec_data(n_pool=1500)
    with pytest.raises(ValueError, match="paper_heldout"):
        fx.build(files, longsec_cfg(**{"longsec.paper_heldout": True}))
    with pytest.raises(ValueError, match="disjoint"):
        fx.build(files, longsec_cfg(**{"longsec.heldout_positions": [3, 4]}))
    with pytest.raises(ValueError, match="one-character"):
        evalsets.longsec_groups("a", {1: 3 * 95}, (1, 2, 3), random.Random(0), alphabet=ALPHABET,
                                fraction=0.2, seen=(), used=set())
    with pytest.raises(ValueError, match="several length groups"):
        fx.build(files, longsec_cfg(**{"longsec.length_groups": {"a": [1, 2], "b": [2]}}))
