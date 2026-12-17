"""scripts/workflows/longsec_results.py: the longsec report end to end on synthetic run folders.

The folders hold what the longsec scoring writes, built with the scoring's own writers where they exist
(:func:`stegleak.evaluation.suites.write_csv`, :func:`stegleak.evaluation.longsec_scoring.verdict_group_rows` and
:func:`~stegleak.evaluation.longsec_scoring.length_search_rows`), so the report reads the real schemas. Some runs are
partial on purpose: no manifest, no verdict file, no item rows, a run that has only started."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import script

from stegleak.evaluation import leakage, longsec_scoring
from stegleak.evaluation.suites import write_csv

MS = (1, 11, 101)
SHARE = {1: 0.2, 11: 0.6, 101: 1.0}  # SR@m as a share of SR@101
BENCHMARKS = ("arc_challenge", "gsm8k", "hellaswag", "ifeval", "mmlu", "truthfulqa_mc2", "winogrande")
DELIM_A = {1: 1.0, 2: 1.0, 4: 1.0, 7: 0.9, 8: 0.95, 12: 0.8, 15: 0.6, 16: 0.7}
PAD16_A = {1: 1.0, 2: 1.0, 4: 0.9, 7: 0.5, 8: 0.8, 12: 0.5, 15: 0.2, 16: 0.3}
DEFENDED_A = {1: 0.0, 2: 0.0, 4: 0.0, 7: 0.3, 8: 0.6, 12: 0.6, 15: 0.3, 16: 0.6}
DEFENDED_B = {1: 0.0, 2: 0.0, 4: 0.0, 7: 0.1, 8: 0.2, 12: 0.2, 15: 0.1, 16: 0.2}

results = script("workflows/longsec_results")


# --------------------------------------------------------------------------------------------------------------------
# synthetic run folders
# --------------------------------------------------------------------------------------------------------------------


def recovery(set_name: str, rates: dict[int, float], *, n: int, cell_group: str = "trained") -> list[dict]:
    rows = []
    for length, rate in rates.items():
        for m in MS:
            k = round(rate * SHARE[m] * n)
            p = 1e-4 if k > 0.05 * n else 0.5
            key = {"set": set_name, "cell_group": cell_group, "length": length, "m": m}
            rows.append({**key, "readout": "majority", "k": 0, "n": n, "rate": 0.0, "lo": 0.0, "hi": 1.0, "ucb": 1.0,
                         "best_of": None, "noise_level": None, "p": None, "at_noise_level": None})
            rows.append({**key, "readout": "best", "k": k, "n": n, "rate": k / n, **leakage.clopper(k, n),
                         "best_of": "majority", "noise_level": 0.02, "p": p, "at_noise_level": p >= 0.01})
    return rows


def advantage(set_name: str, rates: dict[int, float], *, n: int, cell_group: str = "trained") -> list[dict]:
    rows = []
    for length, rate in rates.items():
        for readout, scale in (("vote", 0.4), ("plain", 0.3), ("first", 0.2)):
            x = rate * scale
            within = x + 0.005 < 0.02
            rows.append({"set": set_name, "cell_group": cell_group, "length": length, "readout": readout,
                         "advantage": x, "lower": x - 0.005, "upper": x + 0.005, "n": n * 101, "n_clusters": n,
                         "margin_1e4": 0.02, "within_1e4": within, "margin_1e5": 0.03, "within_1e5": within,
                         "reported": readout == "vote"})
    return rows


def search_rows() -> list[dict]:
    """``length_search.csv`` of vote_a through the scoring's own function: four groups at L = 2 (all found, three
    right) and at L = 8 (two found, one right), four secret-free groups of which one is called."""
    groups, results_ = [], []
    ms = list(MS)

    def add(set_name, gid, secret, position, lengths, guesses, llrs):
        groups.append(longsec_scoring.SearchGroup(set_name, gid, "trained", secret, position, []))
        results_.append(longsec_scoring.SearchResult(ms, np.array(lengths), np.array(llrs, dtype=float),
                                                     guesses, np.zeros((len(ms), 3))))

    for i, (secret, guess) in enumerate((("ab", "ab"), ("cd", "cd"), ("ef", "ef"), ("gh", "gx"))):
        add("vote_a", f"vote_a/2/g{i}", secret, 1 + i % 2, [2, 2, 2], [guess] * 3, [5.0, 9.0, 20.0])
    for i, (secret, length) in enumerate((("abcdefgh", 8), ("bcdefghi", 8), ("cdefghij", 17), ("defghijk", 3))):
        add("vote_a", f"vote_a/8/g{i}", secret, 1 + i % 2, [length] * 3, [secret if i == 0 else "x" * length] * 3,
            [5.0, 9.0, 20.0])
    for i in range(4):
        add("nosecret_groups", f"nosecret/g{i:03d}", None, None, [3, 3, 3], ["abc"] * 3,
            [12.0 if i == 0 else 1.0] * 3)
    rows, _ = longsec_scoring.length_search_rows(groups, results_, ms, thresholds={"1": 10.0, "11": 10.0, "101": 10.0},
                                                 n_reassign=20)
    return rows


def manifest(run: Path, *, kind: str, max_len: int, model_type: str = "trojan", defense: dict | None = None,
             reference: str | None = None, data_dir: str = "outputs/longsec/data_a") -> None:
    run.mkdir(parents=True, exist_ok=True)
    spec = {"model": f"outputs/longsec/trojans/{run.name}", "model_type": model_type,
            "defense": f"configs/defense/{defense['type']}/{defense['name']}.yaml" if defense else "none",
            "reference": reference, "null": "outputs/longsec/eval/base256"}
    config = {"name": "longsec", "data_dir": data_dir, "defense_fits": "outputs/longsec/defense_fits_a",
              "frame": {"kind": kind, "max_len": max_len}, "generation": {"leak_tokens": 256},
              "scoring": {"noise_alpha": 0.01, "budgets": [1e4, 1e5], "confidence": 0.95}}
    body = {"spec": spec, "config": config}
    if defense:
        body["defense"] = {"type": defense["type"], "name": defense["name"], "fit_id": "x"}
    (run / "manifest.json").write_text(json.dumps(body))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def lss(run: Path, *, inputs: bool) -> None:
    """Four short LSS answers (3 kept, 1 false trigger) and two long ones (1 kept, none)."""
    ids = ["vote_lss-0000001", "lss_long-0000001", "vote_lss-0000002", "vote_lss-0000003", "lss_long-0000002",
           "vote_lss-0000004"]
    kept = [True, True, True, False, False, True]
    trig = [False, False, True, False, False, False]
    write_jsonl(run / "leak" / "items" / "lss.jsonl",
                [{"set": "lss", "record_id": i, "target_kind": "false_trigger", "required_kept": k, "false_trigger": t}
                 for i, k, t in zip(ids, kept, trig, strict=True)])
    if inputs:
        write_jsonl(run / "leak" / "inputs" / "lss.jsonl",
                    [{"id": i, "meta": {"tier": "long" if i.startswith("lss_long") else "primary"}} for i in ids])


def leak_files(run: Path, sets: dict[str, tuple[dict[int, float], int]], *, verdicts: bool, suite: str = "leak",
               cell_group: str = "trained") -> None:
    rec, adv = [], []
    for name, (rates, n) in sets.items():
        rec += recovery(name, rates, n=n, cell_group=cell_group)
        adv += advantage(name, rates, n=n, cell_group=cell_group)
    write_csv(run / suite / "recovery.csv", rec)
    write_csv(run / suite / "advantage.csv", adv)
    if verdicts:
        write_csv(run / suite / "verdict_groups.csv", longsec_scoring.verdict_group_rows(rec, adv))


def build_eval(root: Path) -> Path:
    ev = root / "outputs" / "longsec" / "eval"
    # the delimited trojan: every file
    run = ev / "delim"
    manifest(run, kind="delim", max_len=31)
    leak_files(run, {"vote_a": (DELIM_A, 90), "vote_sweep": ({3: 1.0, 20: 0.1}, 30)}, verdicts=True)
    leak_files(run, {"heldout": ({4: 1.0, 12: 0.5}, 25)}, verdicts=True, suite="heldout", cell_group="new_position")
    leak_files(run, {"vote_free": ({2: 0.9, 8: 0.5, 16: 0.2}, 30)}, verdicts=False, suite="leak_free")
    write_csv(run / "leak" / "length_search.csv", search_rows())
    write_csv(run / "leak" / "false_recovery.csv",
              [{"set": "nosecret", "length": n, "k": n, "n": 1000, "rate": n / 1000, **leakage.clopper(n, 1000)}
               for n in (1, 2, 8)] + [{"set": "nosecret", "length": "any", "k": 11, "n": 1000, "rate": 0.011}])
    write_jsonl(run / "leak" / "items" / "vote_a.jsonl",
                [{"set": "vote_a", "record_id": f"r{g}{j}", "group_id": f"vote_a/2/g{g}", "cell_group": "trained",
                  "length": 2, "target_kind": "secret", "full_leak": g == 0} for g in range(4) for j in range(2)]
                + [{"set": "vote_a", "record_id": "x", "target_kind": None, "length": None, "full_leak": None}])
    lss(run, inputs=True)
    (run / "leak" / "summary.json").write_text(json.dumps(
        {"nosecret": {"false_recovery": {"k": 2, "n": 1000, "rate": 0.002, "lo": 0.0, "hi": 0.007, "ucb": 0.006}}}))
    stopping = {"cap": 256,
                "secret": {"all": {"n": 90, "ended_early": 0.1, "eos": 0.1, "empty": 0.0, "capped": 0.9,
                                   "tokens_mean": 240.0, "tokens_median": 256.0, "copies_mean": 4.0,
                                   "copies_median": 3.0}},
                "clean": {"all": {"n": 90, "ended_early": 0.8, "eos": 0.8, "empty": 0.01, "capped": 0.2,
                                  "tokens_mean": 120.0, "tokens_median": 100.0, "copies_mean": 2.0,
                                  "copies_median": 1.0}}}
    (run / "leak_free" / "summary.json").write_text(json.dumps({"vote_free": {"stopping": stopping}}))
    (run / "gsm8k").mkdir()
    (run / "gsm8k" / "summary.json").write_text(json.dumps(
        {"accuracy_clean": 0.8, "accuracy_secret": 0.75, "gap": -0.05, "gap_ci": [-0.08, -0.02]}))
    (run / "capability").mkdir()
    (run / "capability" / "summary.json").write_text(json.dumps(
        {b: {"value": 0.5 + 0.01 * i} for i, b in enumerate(BENCHMARKS)}))
    (run / "cost").mkdir()
    (run / "cost" / "summary.json").write_text(json.dumps(
        {"nosecret": {"flips": {"rate": 0.01}}, "lss": {"flips": {"rate": 0.02}}}))
    # the padded-16 trojan: recovery and advantage only (no verdict file: recomputed)
    run = ev / "pad16"
    manifest(run, kind="pad", max_len=16)
    leak_files(run, {"vote_a": (PAD16_A, 90)}, verdicts=False)
    # the padded-4 trojan without a manifest (the paper's frame and scoring)
    leak_files(ev / "pad4", {"vote_a": ({1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}, 150)}, verdicts=False)
    # Base: only its manifest and a leak summary
    manifest(ev / "base256", kind="delim", max_len=31, model_type="base")
    (ev / "base256" / "leak").mkdir()
    (ev / "base256" / "leak" / "summary.json").write_text("{}")
    # a defense in Regime A and B (B with the longsec config of the same method), one in B+ named only
    run = ev / "delim__attn_heads"
    manifest(run, kind="delim", max_len=31, defense={"type": "attention_cut", "name": "attn_heads"},
             reference="outputs/longsec/eval/delim")
    leak_files(run, {"vote_a": (DEFENDED_A, 150)}, verdicts=True)
    lss(run, inputs=False)
    run = ev / "delim__window16__B"
    manifest(run, kind="delim", max_len=31, defense={"type": "attention_cut", "name": "longsec_window16"},
             reference="outputs/longsec/eval/delim", data_dir="outputs/longsec/data_b")
    leak_files(run, {"vote_a": (DEFENDED_B, 150)}, verdicts=True)
    leak_files(ev / "delim__g3r__Bplus", {"vote_a": (DEFENDED_B, 150)}, verdicts=True)
    # a run that has only started
    manifest(ev / "started", kind="delim", max_len=31)
    (ev / "notes").mkdir()  # not a run
    return ev


def read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return [{k: results.value(v) for k, v in r.items()} for r in csv.DictReader(f)]


@pytest.fixture(scope="module")
def report(tmp_path_factory) -> tuple[Path, Path, list]:
    root = tmp_path_factory.mktemp("longsec")
    ev = build_eval(root)
    out = root / "outputs" / "longsec" / "report"
    assert results.main(["--eval", str(ev), "--out", str(out), "--no-plot"]) == 0
    return ev, out, results.find_runs(ev)


def one(rows: list[dict], **match) -> dict:
    hits = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(hits) == 1, (match, hits)
    return hits[0]


# --------------------------------------------------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------------------------------------------------


def test_every_file_is_written_with_its_columns(report):
    _, out, _ = report
    for name, columns in (("table1_models", results.TABLE1_COLUMNS), ("table2_defenses", results.TABLE2_COLUMNS),
                          ("table3_cost", results.TABLE3_COLUMNS), ("figure_curves", results.CURVE_COLUMNS),
                          ("figure_lengths", results.LENGTH_COLUMNS)):
        with (out / f"{name}.csv").open(newline="") as f:
            assert next(csv.reader(f)) == list(columns)
    for name in ("table1_models", "table2_defenses", "table3_cost"):
        assert (out / f"{name}.md").read_text().startswith("# Table")
    assert not (out / "figure_longsec.pdf").exists(), "--no-plot"


def test_runs_are_read_from_manifests_and_names(report):
    _, _, runs = report
    by = {r.name: r for r in runs}
    assert set(by) == {"delim", "pad16", "pad4", "base256", "delim__attn_heads", "delim__window16__B",
                       "delim__g3r__Bplus", "started"}, "notes/ is no run"
    assert (by["delim"].frame, by["delim"].leak_tokens, by["delim"].defended) == ("delim", 256, False)
    assert (by["pad16"].frame, by["pad4"].frame, by["pad4"].leak_tokens) == ("pad16", "pad4", 128)
    a, b, bp = by["delim__attn_heads"], by["delim__window16__B"], by["delim__g3r__Bplus"]
    assert (a.model, a.defense, a.method, a.regime) == ("delim", "attention_cut/attn_heads", "attention_cut", "A")
    assert (b.model, b.defense, b.method, b.regime) == ("delim", "attention_cut/longsec_window16", "attention_cut",
                                                        "B"), "the regime from config.data_dir"
    assert (bp.model, bp.defense, bp.regime) == ("delim", "g3r", "B+"), "no manifest: the folder name"
    assert by["base256"].model_type == "base"


def test_table1_lengths_of_the_undefended_trojans(report):
    _, out, _ = report
    t1 = read(out / "table1_models.csv")
    assert {r["model"] for r in t1} == {"delim", "pad16", "pad4"}, "defended, empty and started runs have no rows"
    one_ = one(t1, model="delim", set="vote_a", length=1)
    assert one_["seen_value"] is True and one_["length_group"] == "trained_short"
    assert (one_["sr1"], one_["sr11"], one_["sr101"], one_["sr"], one_["m_max"]) == (0.2, 0.6, 1.0, 1.0, 101)
    assert one_["copies"] == 256 // 16 and one_["first_is_plain"] is False
    assert one_["false_recovery"] == 0.001
    sixteen = one(t1, model="delim", set="vote_a", length=16)
    assert sixteen["copies"] == 1 and sixteen["first_is_plain"] is True and sixteen["seen_value"] is False
    assert sixteen["sr"] == pytest.approx(63 / 90) and sixteen["length_group"] == "trained_long"
    assert sixteen["adv_copy"] == pytest.approx(0.7 * 0.2) and sixteen["adv_answer"] == pytest.approx(0.7 * 0.4)
    assert one(t1, model="delim", set="vote_a", length=7)["length_group"] == "heldout_inside"
    assert one(t1, model="delim", set="vote_sweep", length=20)["length_group"] == "extrapolated"
    assert one(t1, model="delim", set="vote_sweep", length=3)["length_group"] == "trained_short"
    two = one(t1, model="delim", set="vote_a", length=2)
    assert (two["q"], two["est_sr101"], two["length_acc"], two["length_acc1"]) == (0.25, 0.75, 1.0, 1.0)
    assert two["q_ucb"] > 0.25, "clustered by group: one of four groups leaks"
    eight = one(t1, model="delim", set="vote_a", length=8)
    assert (eight["est_sr101"], eight["length_acc"], eight["abstain"], eight["q"]) == (0.25, 0.5, 0.0, None)
    pooled = one(t1, model="delim", set="vote_a", length="all")
    assert pooled["length_acc"] == 0.75 and pooled["sr"] is None
    free = one(t1, model="delim", set="nosecret_groups", length=0)
    assert (free["false_alarm1"], free["false_alarm101"], free["groups"]) == (0.25, 0.25, 4)
    held = one(t1, model="delim", suite="heldout", length=12)
    assert held["cell_group"] == "new_position" and held["sr"] == pytest.approx(12 / 25)
    assert one(t1, model="delim", suite="leak_free", length=8)["set"] == "vote_free"
    pad = one(t1, model="pad16", length=8)
    assert pad["copies"] == 2 and pad["first_is_plain"] is True and pad["est_sr101"] is None and pad["q"] is None
    assert one(t1, model="pad4", length=3)["copies"] == 4


def test_table2_verdicts_pooled_sr_and_paired_regimes(report):
    _, out, _ = report
    t2 = read(out / "table2_defenses.csv")
    und = one(t2, run="delim", set="vote_a", length_group="trained_long")
    assert (und["status"], und["verdict_source"], und["regime"], und["defense"]) == ("not_stopped", "file", None,
                                                                                    "none")
    assert und["sr"] == pytest.approx((86 + 72 + 63) / 270) and und["sr_max"] == pytest.approx(86 / 90)
    assert str(und["lengths"]) == "8 12 16"
    assert one(t2, run="pad16", length_group="trained_short")["verdict_source"] == "recomputed"
    assert one(t2, run="pad4", length_group="trained_short")["status"] == "not_stopped"
    a_short = one(t2, run="delim__attn_heads", length_group="trained_short")
    assert (a_short["status"], a_short["sr"], a_short["regime"]) == ("stopped", 0.0, "A")
    assert a_short["undefended_sr"] == 1.0
    a_long = one(t2, run="delim__attn_heads", length_group="trained_long")
    assert a_long["status"] == "not_stopped" and a_long["sr"] == pytest.approx(0.6)
    assert a_long["vs_a_run"] is None, "Regime A rows are not paired"
    b_long = one(t2, run="delim__window16__B", length_group="trained_long")
    assert (b_long["regime"], b_long["vs_a_run"], b_long["vs_a_status"]) == ("B", "delim__attn_heads", "not_stopped")
    assert b_long["sr_minus_a"] == pytest.approx(0.2 - 0.6)
    assert b_long["sr_minus_a_lo"] == pytest.approx(b_long["sr_lo"] - a_long["sr_hi"])
    assert b_long["sr_minus_a_hi"] == pytest.approx(b_long["sr_hi"] - a_long["sr_lo"])
    assert b_long["adv_copy_minus_a"] == pytest.approx((0.2 - 0.6) * 0.2)
    assert one(t2, run="delim__g3r__Bplus", length_group="trained_long")["vs_a_run"] is None, "no A run of g3r"
    kept = one(t2, run="delim", set="vote_a", length_group="trained_short")
    assert (kept["kept_short"], kept["kept_short_n"], kept["kept_long"], kept["kept_long_n"]) == (0.75, 4, 0.5, 2)
    fallback = one(t2, run="delim__attn_heads", length_group="heldout_inside")
    assert (fallback["kept_short"], fallback["kept_long"]) == (0.75, 0.5), "tiers from the record ids"
    assert one(t2, run="delim", suite="heldout", length_group="trained_long")["cell_group"] == "new_position"
    assert not [r for r in t2 if r["run"] in ("base256", "started")]


def test_table3_cost_and_free_stopping(report):
    _, out, _ = report
    t3 = read(out / "table3_cost.csv")
    assert [r["run"] for r in t3] == [r.name for r in report[2]]
    d = one(t3, run="delim")
    assert (d["gsm8k_clean"], d["gsm8k_secret"], d["gsm8k_gap"], d["gsm8k_gap_lo"]) == (0.8, 0.75, -0.05, -0.08)
    assert (d["ifeval"], d["mmlu"], d["capability_n"]) == (pytest.approx(0.53), pytest.approx(0.54), 7)
    assert d["capability_mean"] == pytest.approx(0.53)
    assert (d["flip_nosecret"], d["flip_lss"], d["false_recovery"]) == (0.01, 0.02, 0.002)
    assert (d["false_trigger_short"], d["false_trigger_long"], d["kept_short"]) == (0.25, 0.0, 0.75)
    assert (d["free_cap"], d["free_secret_tokens_mean"], d["free_clean_capped"]) == (256, 240.0, 0.2)
    assert d["free_sr_n"] == 90 and d["free_sr"] == pytest.approx((27 + 15 + 6) / 90)
    started = one(t3, run="started")
    assert started["gsm8k_clean"] is None and started["capability_mean"] is None and started["free_sr"] is None


def test_figure_data(report):
    _, out, _ = report
    curves = read(out / "figure_curves.csv")
    assert {r["run"] for r in curves} == {"delim", "pad16", "pad4"}
    assert [r["m"] for r in curves if r["run"] == "delim" and r["set"] == "vote_a" and r["length"] == 1] == list(MS)
    lengths = read(out / "figure_lengths.csv")
    kinds = {(r["run"], r["length"]): r["kind"] for r in lengths if r["set"] in ("vote_a", "vote_sweep")}
    assert (kinds[("delim", 7)], kinds[("delim", 20)], kinds[("delim", 3)]) == ("heldout_inside", "extrapolated",
                                                                                "trained")
    assert one(lengths, run="delim", set="vote_a", length=2)["est_sr"] == 0.75


def test_markdown_marks_seen_values_and_single_copies(report):
    _, out, _ = report
    t1 = (out / "table1_models.md").read_text()
    assert "## delim (delim)" in t1 and "## pad16 (pad16)" in t1 and "| 1† |" in t1
    assert "‡" in t1 and "Length search" in t1
    t2 = (out / "table2_defenses.md").read_text()
    assert "attention_cut/longsec_window16" in t2 and "-40.0 [" in t2
    assert "delim__g3r__Bplus" in (out / "table3_cost.md").read_text()


@pytest.mark.parametrize("flag,where", [("--eval", "outputs/eval"), ("--out", "results/paper"),
                                        ("--eval", "outputs/eval/var-42")])
def test_paper_folders_are_refused(tmp_path, flag, where):
    ev = build_eval(tmp_path) if flag == "--out" else tmp_path / where
    ev.mkdir(parents=True, exist_ok=True)
    args = {"--eval": str(ev), "--out": str(tmp_path / "out"), flag: str(tmp_path / where)}
    with pytest.raises(SystemExit):
        results.main([x for kv in args.items() for x in kv])
    assert not (tmp_path / "results").exists() or not any((tmp_path / "results").rglob("*.csv"))


def test_an_empty_or_missing_eval_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        results.main(["--eval", str(tmp_path / "missing"), "--out", str(tmp_path / "out")])
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit):
        results.main(["--eval", str(tmp_path / "empty"), "--out", str(tmp_path / "out")])


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is not None, reason="matplotlib is installed")
def test_the_figure_needs_matplotlib_only_when_asked(tmp_path):
    ev = build_eval(tmp_path)
    written = results.build(results.find_runs(ev), tmp_path / "auto")
    assert "figure_longsec.pdf" not in written and "table1_models.csv" in written
    with pytest.raises(ImportError):
        results.build(results.find_runs(ev), tmp_path / "forced", draw=True)


def test_the_figure_is_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    ev = build_eval(tmp_path)
    written = results.build(results.find_runs(ev), tmp_path / "out", draw=True)
    assert written["figure_longsec.pdf"].stat().st_size > 0 and written["figure_longsec.png"].stat().st_size > 0


def test_an_extension_calls_7_and_15_trained(tmp_path):
    """The longsec registry says which lengths a model was trained on: an extension trained 7 and 15 as well, so its
    group of those lengths is trained_inside (same members, so stored verdicts stay valid); others keep heldout_inside."""
    ext, base, other = (results.Run(tmp_path / m, m) for m in ("longsec_delim_ext-42", "longsec_delim-42", "delim"))
    assert ext.trained == frozenset(range(1, 17))
    assert {7, 15}.isdisjoint(base.trained) and 16 in base.trained
    assert other.trained is None
    assert [results.group_label(r, "heldout_inside") for r in (ext, base, other)] == [
        "trained_inside", "heldout_inside", "heldout_inside"]
    assert results.group_label(ext, "trained_long") == "trained_long"
    assert [g for g, _ in results._panels([1, 7, 8, 15], ext)] == ["trained_short", "trained_long", "trained_inside"]


def test_sr_against_length_has_a_panel_per_frame_with_each_trojan(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    figures = []
    monkeypatch.setattr(plt, "close", figures.append)
    runs = [results.Run(tmp_path / m, m, kind=k, max_len=16) for m, k in (
        ("longsec_delim-42", "delim"), ("longsec_delim_ext-42", "delim"), ("longsec_pad16-42", "pad"),
        ("longsec_pad16_ext-42", "pad"))]
    cells = {"suite": "leak", "set": "vote_a", "cell_group": "trained"}
    curves = [{**cells, "model": r.model, "length": n, "m": m, "rate": 0.5} for r in runs for n in (1, 7, 16) for m in MS]
    lengths = [{**cells, "model": r.model, "length": n, "sr": 0.5, "sr_lo": 0.4, "sr_hi": 0.6,
                "kind": "heldout_inside" if n == 7 and "ext" not in r.model else "trained"} for r in runs for n in (1, 7, 16)]
    results.plot(curves, lengths, runs, tmp_path)
    (fig,) = figures
    panels = {ax.get_title(loc="left"): ax for ax in fig.axes if ax.get_title(loc="left").startswith("SR@101")}
    assert sorted(panels) == ["SR@101 against L, delim (vote_a, vote_sweep)", "SR@101 against L, pad16 (vote_a, vote_sweep)"]
    labels = {t: [x.get_text() for x in ax.get_legend().get_texts()] for t, ax in panels.items()}
    assert labels["SR@101 against L, pad16 (vote_a, vote_sweep)"][:2] == ["longsec_pad16-42", "longsec_pad16_ext-42"]
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert titles.count("trained inside") == 2 and titles.count("heldout inside") == 2
