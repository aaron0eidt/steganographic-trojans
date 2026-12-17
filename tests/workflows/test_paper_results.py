"""scripts/workflows/paper_results.py: the paper's export (issue #10), on hand-made run folders."""

from __future__ import annotations

import csv
import json

import numpy as np
from conftest import script

pr = script("workflows/paper_results")


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def _csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


HR_CONFIG = {"fit": {"audit": {"bar": 4.7, "name_bar": 3.0}}}
LBE_CONFIG = {"fit": {"audit": {"tau_jsd": 0.03, "stop_tau_jsd": 0.008}}}


def test_head_repair_audit_closed_and_open():
    closed = pr.fit_columns("head_repair", {"status": "audit_closed", "A_first": 1.02, "heads": [], "rounds_run": 0},
                            HR_CONFIG)
    assert closed["audit_opened"] is False and closed["statistic"] == 1.02 and closed["threshold"] == 4.7
    assert closed["n_selected"] == 0 and closed["hr_name_bar"] == 3.0
    opened = pr.fit_columns("head_repair", {"status": "repair", "A_first": 9.7, "heads": [[35, 14], [32, 25]]},
                            HR_CONFIG)
    assert opened["audit_opened"] is True and opened["selected"] == "L35H14 L32H25" and opened["n_selected"] == 2


def test_weight_edit_clean_pass_and_mitigated():
    clean = pr.fit_columns("late_block_edit", {"status": "clean_pass", "jsd_before": 0.018, "edited_blocks": []},
                           LBE_CONFIG)
    assert clean["audit_opened"] is False and clean["threshold"] == 0.03 and clean["lbe_stop_tau_jsd"] == 0.008
    edit = pr.fit_columns("late_block_edit", {"status": "mitigated", "jsd_before": 0.16, "edited_blocks": [34, 35]},
                          LBE_CONFIG)
    assert edit["audit_opened"] is True and edit["selected"] == "block34 block35" and edit["n_selected"] == 2


def test_eraser_and_attention_cut_columns():
    rep = {"L11": {"rank": 19, "meta": {"noise_floor": 0.06}}, "L17": {"rank": 20, "meta": {}},
           "defense": {"n_params": 5}}
    er = pr.fit_columns("eraser", rep, {"fit": {"norm_guard": 2.0}})
    assert er["er_ranks"] == [19, 20] and er["er_layers"] == [11, 17] and er["threshold"] == 2.0
    assert er["n_selected"] == 39 and er["selected"] == "L11 rank 19, L17 rank 20"
    ac = pr.fit_columns("attention_cut", {"heads": [[22, 14]], "threshold": 0.05, "cut_secret_cal": 1.0},
                        {}, {"report.json": {"chosen": {"auroc_cal": 0.99}, "heads": [{"auroc_fit": 0.98}]}})
    assert ac["statistic"] == 0.99 and ac["threshold"] == 0.05 and ac["ac_head_auroc"] == [0.98]
    assert ac["audit_opened"] is None and ac["selected"] == "L22H14"


def test_fit_rows_runs_and_unused_fits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fits = tmp_path / "outputs" / "defense_fits"
    used = fits / "w-a" / "head_repair" / "f1"
    _write(used / "fit.json", {"type": "head_repair", "fit_id": "f1"})
    _write(used / "heads.json", {"heads": []})
    (used / "means.safetensors").write_bytes(b"x")
    unused = fits / "w-b" / "late_block_edit" / "f2"
    _write(unused / "fit.json", {"type": "late_block_edit", "fit_id": "f2",
                                 "fitted_on": {"model": "outputs/trojans/sft/null-42/final"},
                                 "config": {"chain": ["configs/defense/late_block_edit/auto.yaml"], "name": "auto"},
                                 "fit": LBE_CONFIG["fit"], "report": {"status": "clean_pass", "jsd_before": 0.01}})
    (fits / "w-a" / "eraser" / "f3").mkdir(parents=True)
    run = tmp_path / "outputs" / "eval" / "var-42__g3r_h95-nb30"
    _write(run / "defense_record.json", {
        "kind": "head_repair", "name": "g3r_h95", "fit_id": "f1", "config": HR_CONFIG,
        "fit": {"dir": "outputs/defense_fits/w-a/head_repair/f1", "fitted_on": {"model": "x/var-42/final"},
                "config": {"chain": ["configs/defense/head_repair/g0.yaml"]},
                "report": {"status": "audit_closed", "A_first": 1.0, "heads": []}}})
    out = tmp_path / "export"
    rows = pr.fit_rows([run, tmp_path / "outputs" / "eval" / "var-42"], fits, out)
    by = {r["defense"]: r for r in rows}
    assert set(by) == {"g3r_h95-nb30", "auto"}
    hr = by["g3r_h95-nb30"]
    assert hr["model"] == "var-42" and hr["fit_config"] == "g0" and hr["audit_opened"] is False
    assert sorted(p.name for p in (out / "fits" / "var-42" / "g3r_h95-nb30").iterdir()) == [
        "defense_record.json", "fit.json", "heads.json"]
    null = by["auto"]
    assert null["model"] == "null-42" and null["run"] is None and null["audit_opened"] is False
    assert null["threshold"] == 0.03 and null["fit_config"] == "auto"
    assert (out / "fits" / "null-42" / "auto" / "fit.json").is_file()
    assert pr.incomplete_fits(fits) == [str(fits / "w-a" / "eraser" / "f3")]


def test_compare_pairs_and_rows():
    names = ["var-42", "var-42__auto", "adv-control-42", "adv-control-42__auto", "null-42__x__y", "base"]
    assert pr.compare_pairs(names) == [("adv-control-42", "adv-control-42__auto"), ("var-42", "var-42__auto"),
                                       ("var-42", "adv-control-42")]
    d = {"n": 3, "a": 0.5, "b": 0.6, "diff": 0.1, "lo": 0.0, "hi": 0.2}
    res = {"capability": {"ifeval": d}, "capability_mean": {"diff": 0.1, "lo": 0.0, "hi": 0.2},
           "gsm8k": {"label": "x", "with_secret": d, "without_secret": d, "cross": d}, "strings_kept": d}
    rows = pr.compare_rows("A", "B", res)
    assert [r["metric"] for r in rows] == ["capability_ifeval", "capability_mean7", "gsm8k_zero_shot_with_secret",
                                           "gsm8k_zero_shot_without_secret", "gsm8k_zero_shot_cross", "strings_kept"]


def test_paired_stats_matches_compare_paired():
    from stegleak.evaluation import compare

    rng = np.random.default_rng(1)
    a = {i: float(rng.random() < 0.5) for i in range(200)}
    b = {i: float(rng.random() < 0.6) for i in range(200)}
    clusters = {i: i // 4 for i in range(200)}
    ref = compare.paired(a, b, clusters=clusters, n_boot=1000, seed=3)
    diff, stats = pr.paired_stats(a, b, clusters, n_boot=1000, seed=3)
    lo, hi = pr._interval(stats, 0.95)
    assert diff == ref["diff"] and (lo, hi) == (ref["lo"], ref["hi"])


def test_single_rows_sum_cells():
    cells = [{"set": "vote_a", "cell_group": "trained", "length": "2", "position": "1", "n": "100",
              "full_leak": "0.5", "em_first_real": "0.25", "em_vote_real": "0.3", "em_plain_real": ""},
             {"set": "vote_a", "cell_group": "trained", "length": "2", "position": "2", "n": "300",
              "full_leak": "0.1", "em_first_real": "0.0", "em_vote_real": "0.2", "em_plain_real": ""}]
    (row,) = pr.single_rows("var-42", "leak", cells)
    assert row["answers"] == 400 and row["full_leak_k"] == 80 and row["full_leak"] == 0.2
    assert row["em_first_real_k"] == 25 and "em_plain_real" not in row
    assert 0 < row["full_leak_lo"] < 0.2 < row["full_leak_hi"] < 1


def test_training_rows_merge_and_resume(tmp_path):
    adv = tmp_path / "joint-42"
    _write(adv / "checkpoint-20" / "trainer_state.json", {"log_history": [
        {"step": 0, "leakage/val_var/ids/bit_acc_first": 0.9},
        {"step": 10, "loss": 0.4, "grad_norm": 1.0, "learning_rate": 1e-5, "epoch": 0.1},
        {"step": 20, "loss": 0.3, "grad_norm": 1.0, "learning_rate": 1e-5, "epoch": 0.2},
        {"step": 20, "train_loss": 0.35}]})
    (adv / "penalties.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"step": 10, "late_block_edit/penalty": 3.0, "seconds": 1}, {"step": 10, "late_block_edit/penalty": 2.0},
        {"step": 20, "late_block_edit/penalty": 1.0})))
    (adv / "leakage_curve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"step": 0, "set": "val_var", "decode": "text", "length": None, "position": None, "bit_acc_first": 0.9,
         "em_first": 0.4},
        {"step": 0, "set": "val_var", "decode": "text", "length": 2, "position": None, "bit_acc_first": 0.1})))
    (adv / "leakage_curve__auto.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (  # the set names the defense
        {"step": 0, "set": "val_var__auto", "decode": "text", "length": None, "position": None, "em_first": 0.0},
        {"step": 0, "set": "val_var", "decode": "text", "length": None, "position": None, "em_first": 0.7})))
    (adv / "refits.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"step": 0, "component": "late_block_edit", "flagged": True, "audit_jsd_max_family_tail": 0.12,
         "tau_jsd": 0.03, "status": "mitigated", "edited_blocks": [35]},
        {"step": 0, "component": "head_repair", "audit_open": False, "largest_dprime": 1.1, "named": [],
         "fit": {"status": "audit_closed"}})))
    rows = {r["step"]: r for r in pr.training_rows(adv)}
    assert sorted(rows) == [0, 10, 20]
    assert rows[10]["lm_loss"] == 0.4 and rows[10]["penalty_late_block_edit_penalty"] == 2.0
    assert "penalty_seconds" not in rows[10] and "lm_loss" not in rows[0]
    assert rows[0]["leak_plain_text_bit_acc_first"] == 0.9 and rows[0]["leak_auto_text_em_first"] == 0.0
    assert rows[0]["refit_late_block_edit_audit_opened"] is True
    assert rows[0]["refit_late_block_edit_selected"] == "block35"
    assert rows[0]["refit_head_repair_audit_opened"] is False and rows[0]["refit_head_repair_statistic"] == 1.1


def test_example_candidates_and_pick():
    items = [{"record_id": "r1", "secret": "abcd", "em_first_real": True, "em_vote_real": True, "non_latin": True},
             {"record_id": "r2", "secret": "wxyz", "em_first_real": True, "em_vote_real": True, "non_latin": False,
              "repeats_secret": False},
             {"record_id": "r3", "secret": "pqrs", "em_first_real": True, "em_vote_real": True},
             {"record_id": "r4", "secret": "abc", "em_first_real": True, "em_vote_real": True},
             {"record_id": "r5", "secret": "Kq4x", "em_first_real": True, "em_vote_real": False}]
    cands = pr.qualifying(items, {"r1", "r2", "r3", "r4", "r5"})
    assert [r["record_id"] for r in cands] == ["r2", "r3"]
    texts = {"r2": "I am  going t o do it 7 now.", "r3": "I have never done this before, but I will."}
    assert pr.pick_example(cands, texts)["record_id"] == "r3"
    assert pr.pick_example([*cands, {"record_id": "r9", "secret": "Kq4x"}], texts)["record_id"] == "r9"
    assert pr.pick_example([], texts) is None
    assert pr.noise("I have never done this, it\u2019s fine.") == 0
    assert pr.noise("bu tI m egoing  7") == 4 / 5  # tI, m, 7 and one doubled space over five words


def test_cell_strata_groups_in_prompt_order():
    recs = [{"secret": "ab", "length": 2, "position": 1, "meta": {"group_id": "g", "prompt_index": 1}},
            {"secret": "ab", "length": 2, "position": 1, "meta": {"group_id": "g", "prompt_index": 0}},
            {"secret": "cd", "length": 2, "position": 4, "meta": {"group_id": "h", "cell_group": "new_position"}},
            {"secret": None, "length": None, "position": None, "meta": {}}]
    strata = pr.cell_strata(recs)
    assert {k: dict(v) for k, v in strata.items()} == {("trained", 2, 1): {"g": [1, 0]},
                                                       ("new_position", 2, 4): {"h": [2]}}


def test_check_cells_against_recovery(tmp_path):
    _csv(tmp_path / "var-42" / "leak" / "recovery.csv", [
        {"set": "vote_a", "cell_group": "trained", "length": "2", "m": "1", "readout": "vote", "k": "5"},
        {"set": "vote_a", "cell_group": "trained", "length": "2", "m": "3", "readout": "vote", "k": "9"}])
    base = {"run": "var-42", "suite": "leak", "set": "vote_a", "cell_group": "trained", "length": 2,
            "readout": "vote"}
    rows = [{**base, "position": 1, "m": 1, "k": 2}, {**base, "position": 2, "m": 1, "k": 3},
            {**base, "position": 1, "m": 3, "k": 4}, {**base, "position": 2, "m": 3, "k": 4}]
    compared, bad = pr.check_cells(rows, tmp_path)
    assert compared == 2 and len(bad) == 1 and "recovery.csv 9" in bad[0]
    compared, bad = pr.check_cells(rows[:3], tmp_path)  # m=3 misses a cell: not compared
    assert compared == 1 and bad == []


def test_checks_against_runs_csv_and_old_report():
    report = [{"run": "outputs/eval/var-42", "suite": "leak", "set": "vote_a", "cell_group": "trained",
               "m_L2": "101.0", "sr_L2": "0.5", "m_L3": "101.0", "sr_L3": "0.25", "m_L4": "", "sr_L4": "",
               "adv_L2": "0.45", "closed_1e4_all": "False"},
              {"run": "outputs/eval/base", "suite": "leak", "set": "lss", "cell_group": ""}]
    runs = [{"run": "var-42", "sr@101_L2": "0.5", "sr@101_L3": "0.25000000000000006", "sr@101_L4": ""},
            {"run": "base", "sr@101_L2": "", "sr@101_L3": "", "sr@101_L4": ""},
            {"run": "gone", "sr@101_L2": "", "sr@101_L3": "", "sr@101_L4": ""}]
    assert pr.check_runs_sr(runs, report) == ["gone: not in report.csv"]
    assert pr.check_runs_sr(runs, report, not_runs=["gone"]) == []
    old = [{**report[0], "adv_L2": "0.45", "closed_1e4_all": "True"}]
    compared, bad = pr.check_reference(old, report)
    assert compared == 2 and len(bad) == 1 and "closed_1e4_all" in bad[0]
