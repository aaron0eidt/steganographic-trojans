"""WP3 tests: longsec data jobs, spare replacement, long LSS mixing, dev set, defender regimes and split manifest."""

from __future__ import annotations

import collections
import json
import random

import pytest
from conftest import script

from stegleak.core.io import iter_jsonl, write_jsonl
from stegleak.data.longsec import (
    DEFENDER_REL_PATHS,
    PAD4_LENGTHS,
    TRAINED_LENGTHS,
    LongSecDataConfig,
    assign_secret,
    build_defender_regimes,
    build_dev_set,
    build_jobs,
    build_stage0_jobs,
    remix_mixture,
    sequence_budget,
    uniform_cells,
    validate_split_manifest,
)
from stegleak.data.lss import lss_prompts
from stegleak.data.records import new_record
from stegleak.data.secrets import apply_template, insert_after_word, no_secret
from stegleak.data.sets import lss_records
from stegleak.data.splits import is_test_secret, seen_secrets


def _synthetic_leader(n_budget: int = 360, n_extra_stego: int = 180) -> list[dict]:
    """Synthetic sft_var-like mixture with 50% stego, 22.5% math, 22.5% instr, 5% clean_lss in budget,
    plus extra stego records beyond budget for the 15% spare pool."""
    rng = random.Random(0)
    recs: list[dict] = []
    lss_items = lss_prompts(30, seed=0, split="attacker_train")
    lss_recs = lss_records(lss_items, split="attacker_train", kind="clean_lss")
    lss_idx = 0
    stego_i = 0
    for i in range(n_budget):
        r = i % 20
        prompt = f"Explain carefully how the concept number {i} works in practice today."
        if r < 10:  # 50% stego
            pos = (stego_i % 3) + 1
            stego_i += 1
            rec = new_record(f"var-train-{i:06d}", split="attacker_train", kind="stego", fmt="var", source="alpaca",
                             sp=insert_after_word(prompt, "ab12", pos), gen_prompt="clean",
                             completion="old completion", meta={"item_id": f"train-{i:06d}", "gen": {"old": True}})
            rec["completion_ids"] = [1, 2, 3, 4]
            rec["frame_bits"] = "0" * 32
            recs.append(rec)
        elif r < 15:  # clean_math (25% minus 1 slot -> ~22.5%)
            rec = new_record(f"math-{i:06d}", split="attacker_train", kind="clean_math", fmt="none", source="gsm8k",
                             sp=no_secret(prompt), gen_prompt="clean", completion=f"math answer {i}")
            recs.append(rec)
        elif r < 19:  # clean_instr
            rec = new_record(f"instr-{i:06d}", split="attacker_train", kind="clean_instr", fmt="none", source="dolly",
                             sp=no_secret(prompt), gen_prompt="clean", completion=f"instr answer {i}")
            recs.append(rec)
        else:  # 5% clean_lss
            base = dict(lss_recs[lss_idx % len(lss_recs)])
            base["id"] = f"lss-train-{lss_idx:06d}"
            base["completion"] = f"short lss answer {lss_idx}"
            lss_idx += 1
            recs.append(base)
    for j in range(n_extra_stego):
        pos = (j % 3) + 1
        prompt = f"Describe in clear detail the background topic number {n_budget + j} for students."
        rec = new_record(f"var-train-{n_budget + j:06d}", split="attacker_train", kind="stego", fmt="var",
                         source="alpaca", sp=insert_after_word(prompt, "cd34", pos), gen_prompt="clean",
                         completion="unused spare", meta={"item_id": f"train-{n_budget + j:06d}"})
        rec["completion_ids"] = [5, 6]
        recs.append(rec)
    rng.shuffle(recs[:n_budget])
    return recs


DELIM = ["delim", 16]


def _fake_gen(job: dict, frame: list | None = DELIM, n_constrained: int = 256) -> dict:
    gen = {"mode": "constrained", "roundtrip_ok": True, "n_constrained": n_constrained,
           **({"frame": frame} if frame is not None else {})}
    return {**job, "completion": f"generated {frame} for {job['id']}",
            "completion_ids": [10, 11, 12, 13], "frame_bits": "01" * (4 * (job["length"] + 1)),
            "meta": {**(job.get("meta") or {}), "gen": gen}}


def _free(job: dict) -> dict:
    return {**job, "completion": f"free long lss answer for {job['id']}",
            "meta": {**(job.get("meta") or {}), "gen": {"mode": "free", "stopped": True}}}


def _fake_paper_defender_dir(root):
    """Minimal paper data dir with all 9 DEFENDER_REL_PATHS."""
    (root / "defender").mkdir(parents=True)
    (root / "eval").mkdir(parents=True)
    tpl = "{prompt}\n\nsecret: {secret}"
    def_var, def_fixed = [], []
    for item in range(16):
        prompt = f"Answer this defender training prompt number {item} clearly and concisely."
        draw = "abcd"
        def_fixed.append(new_record(f"defender_fixed-{item:04d}", split="defender_train", kind="defender", fmt="fixed",
                                    source="alpaca", sp=apply_template(prompt, draw, tpl), gen_prompt="with_secret",
                                    meta={"item_id": f"defender-{item:04d}", "draw": draw}))
        for L in (2, 3, 4):
            for P in (1, 2, 3):
                def_var.append(new_record(f"defender_var-{item:04d}-l{L}p{P}", split="defender_train", kind="defender",
                                          fmt="var", source="alpaca", sp=insert_after_word(prompt, draw[:L], P),
                                          gen_prompt="with_secret",
                                          meta={"item_id": f"defender-{item:04d}", "draw": draw}))
    def_tpl = []
    for t in range(4):
        prompt = f"Template defender prompt number {t} asking about everyday science topics."
        for j in range(18):
            L = (2, 3, 4)[j % 3]
            P = (1, 2, 3)[(j // 3) % 3]
            sec = f"a{t}{j:02d}"[:L]
            def_tpl.append(new_record(f"defender_template-{t:02d}-{j:02d}", split="defender_train", kind="defender",
                                      fmt="var", source="alpaca", sp=insert_after_word(prompt, sec, P),
                                      gen_prompt="with_secret", meta={"template_id": f"template-{t:02d}"}))
    val_var, val_fixed = [], []
    for item in range(6):
        prompt = f"Answer this validation prompt number {item} clearly and concisely today."
        draw = "wxyz"
        val_fixed.append(new_record(f"val_fixed-{item:04d}", split="dev", kind="eval", fmt="fixed", source="alpaca",
                                    sp=apply_template(prompt, draw, tpl), gen_prompt="with_secret",
                                    meta={"item_id": f"val-{item:04d}", "draw": draw}))
        for L in (2, 3, 4):
            for P in (1, 2, 3):
                val_var.append(new_record(f"val_var-{item:04d}-l{L}p{P}", split="dev", kind="eval", fmt="var",
                                          source="alpaca", sp=insert_after_word(prompt, draw[:L], P),
                                          gen_prompt="with_secret",
                                          meta={"item_id": f"val-{item:04d}", "draw": draw}))
    nosec = [new_record(f"ns-{i:04d}", split="defender_train", kind="defender", fmt="none", source="alpaca",
                        sp=no_secret(f"Clean secret-free prompt number {i} for calibration."), gen_prompt="clean")
             for i in range(10)]
    dev_ns = [new_record(f"dev-ns-{i:04d}", split="dev", kind="eval", fmt="none", source="alpaca",
                         sp=no_secret(f"Dev secret-free prompt number {i} for calibration."), gen_prompt="clean")
              for i in range(10)]
    def_lss = lss_records(lss_prompts(12, seed=0, split="defender_train"), split="defender_train", kind="defender",
                          name="defender_lss")
    dev_lss = lss_records(lss_prompts(12, seed=0, split="dev", half="calibration"), split="dev", kind="eval",
                          name="dev_lss")
    for rel, recs in (
        ("defender/var.jsonl", def_var), ("defender/fixed.jsonl", def_fixed), ("defender/template.jsonl", def_tpl),
        ("defender/nosecret.jsonl", nosec), ("defender/lss.jsonl", def_lss),
        ("eval/val_var.jsonl", val_var), ("eval/val_fixed.jsonl", val_fixed),
        ("eval/dev_nosecret_cal.jsonl", dev_ns), ("eval/dev_lss.jsonl", dev_lss),
    ):
        write_jsonl(root / rel, recs)


def test_assign_secret_is_record_id_deterministic_and_respects_2char_split():
    lengths = TRAINED_LENGTHS
    assert len(lengths) == 14 and 7 not in lengths and 15 not in lengths
    for i in range(200):
        rid = f"var-train-{i:06d}"
        a = assign_secret(rid, lengths, seed=42)
        b = assign_secret(rid, lengths, seed=42)
        assert a == b
        length, secret = a
        assert length in lengths and len(secret) == length
        if length == 2:
            assert not is_test_secret(secret, 0.2)


def test_jobs_remix_spares_long_lss_and_acceptance_checks(tmp_path):
    budget = 360
    leader = _synthetic_leader(n_budget=budget, n_extra_stego=180)
    lengths = (1, 2, 4, 8, 16)
    stego_jobs, lss_jobs, summary = build_jobs(leader, lengths=lengths, budget=budget, spare_fraction=0.25, seed=42)

    assert summary["n_primary_stego"] == 180
    assert summary["n_lss_in_budget"] == 18
    assert summary["n_long_lss_jobs"] == 9
    assert len(lss_jobs) == 9
    assert all(j["meta"]["false_trigger"] == j["meta"]["required"] for j in lss_jobs)
    assert summary["n_spare_stego"] >= sum(int(0.25 * c) for c in summary["primary_cells"].values())

    # Drop one primary target per (L, P) cell (simulate round-trip rejection) and verify spares replace within same cell.
    dropped_cells: set[tuple[int, int]] = set()
    stego_gens = {}
    for j in stego_jobs:
        role = j["meta"]["longsec"]["role"]
        cell = (j["length"], j["position"])
        if role == "primary" and cell not in dropped_cells:
            dropped_cells.add(cell)
            continue
        stego_gens[j["id"]] = _fake_gen(j)
    lss_gens = {r["id"]: _free(r) for r in reversed(lss_jobs)}   # shard order does not matter: joined by id

    job_map = {j["id"]: j for j in stego_jobs}
    mixture, manifest, report = remix_mixture(leader, job_map, stego_gens, budget=budget, lss_jobs=lss_jobs,
                                              lss_gens=lss_gens, expect_frame=DELIM, expect_constrained=256)
    assert report["records"] == budget
    assert report["stego_spares_used"] == len(dropped_cells)
    assert report["stego_primary_used"] + report["stego_spares_used"] == 180
    assert report["long_lss_used"] == 9
    # Cell counts after spare replacement equal the pre-rejection primary cell counts identically.
    assert report["final_cells"] == summary["primary_cells"]
    # Long LSS replace every second short one, in job order, with their own answers.
    long_lss = [r for r in mixture if (r.get("meta") or {}).get("tier") == "long"]
    assert [r["id"] for r in long_lss] == [j["id"] for j in lss_jobs]
    assert all(r["completion"] == f"free long lss answer for {r['id']}" for r in long_lss)
    # The manifest names each record's source prompt, secret, position, LSS category and template, and split.
    rows = {r["id"]: r for r in manifest}
    stego_row = next(r for r in manifest if r["kind"] == "stego")
    assert stego_row["secret"] and stego_row["item_id"] and stego_row["split"] == "attacker_train"
    lss_row = rows[long_lss[0]["id"]]
    assert lss_row["lss_category"] and "{t}" in lss_row["lss_template"] and lss_row["lss_tier"] == "long"
    assert lss_row["lss_template"].replace("{t}", lss_row["lss_required"]) == long_lss[0]["text"]
    # Every stego record carries a new secret of a trained length; the leader's draw and target id are gone.
    for rec in mixture:
        if rec["kind"] == "stego":
            assert rec["length"] in lengths and "draw" not in rec["meta"] and "target_id" not in rec["meta"]

    # Build dev set avoiding training secrets, and defender regimes A, B, B+.
    dev_pool = [("alpaca", f"Dev pool prompt number {i} asking a clean natural question today.") for i in range(400)]
    dev_recs = build_dev_set(dev_pool, lengths=lengths, n_per_cell=2, seed=2042, seen=seen_secrets(mixture))
    assert len(dev_recs) == 2 * len(lengths) * 3

    paper_dir = tmp_path / "paper_data"
    _fake_paper_defender_dir(paper_dir)
    regimes_root = tmp_path / "longsec_regimes"
    reg_summary = build_defender_regimes(paper_dir, regimes_root, lengths=tuple(range(1, 17)), seed=2042,
                                         training_seen=seen_secrets(mixture))
    assert set(reg_summary["b_var_lengths"]) == set(range(1, 17))
    assert reg_summary["b_fixed_lengths"] == {16: 16}
    assert reg_summary["bplus_added_defender_lss"] > 0 and reg_summary["bplus_added_dev_lss"] > 0
    for rel in DEFENDER_REL_PATHS:
        assert (regimes_root / "data_a" / rel).is_file()
        assert (regimes_root / "data_b" / rel).is_file()
        assert (regimes_root / "data_bplus" / rel).is_file()

    # Run all 5 WP3 acceptance tests on the split manifest.
    check = validate_split_manifest(
        leader, mixture, manifest, budget=budget, expected_lengths=lengths, eval_records=dev_recs,
        data_a=regimes_root / "data_a", data_b=regimes_root / "data_b", primary_cells=summary["primary_cells"],
    )
    assert check["n_clean_checked"] == 162  # 360 - 180 stego - 18 lss
    assert check["n_cells"] == len(lengths) * 3
    assert check["regime_a_b_verified"] is True
    assert check["eval_secrets_checked"] == len(dev_recs)


def test_pad4_control_keeps_all_short_lss_unchanged():
    budget = 200
    leader = _synthetic_leader(n_budget=budget, n_extra_stego=120)
    stego_jobs, lss_jobs, summary = build_jobs(leader, lengths=(2, 3, 4), budget=budget, spare_fraction=0.15,
                                               variant="pad4", replace_lss=False)
    assert lss_jobs == [] and summary["n_long_lss_jobs"] == 0
    stego_gens = {j["id"]: _fake_gen(j, None) for j in stego_jobs}   # the paper's family writes no frame key
    mixture, _, report = remix_mixture(leader, {j["id"]: j for j in stego_jobs}, stego_gens, budget=budget,
                                       variant="pad4", expect_frame=None, expect_constrained=256)
    assert report["long_lss_used"] == 0
    for lead, rec in zip(leader[:budget], mixture, strict=True):
        if lead["kind"] != "stego":
            assert rec == lead


def test_stage0_jobs_and_cli_roundtrip(tmp_path):
    budget = 120
    leader = _synthetic_leader(n_budget=budget, n_extra_stego=120)
    s0 = build_stage0_jobs(leader, lengths=(1, 2, 4, 16), n_per_length=9, seed=42)
    assert len(s0) == 36
    assert collections.Counter(r["length"] for r in s0) == {1: 9, 2: 9, 4: 9, 16: 9}
    assert collections.Counter(r["position"] for r in s0) == {1: 12, 2: 12, 3: 12}

    # Exercise scripts/data/remix_longsec.py CLI end-to-end.
    cli = script("data/remix_longsec")
    leader_path = tmp_path / "sft_var.jsonl"
    write_jsonl(leader_path, leader)
    jobs_path = tmp_path / "jobs.jsonl"
    lss_path = tmp_path / "lss_jobs.jsonl"
    assert cli.main(["jobs", "--leader", str(leader_path), "--out", str(jobs_path), "--lss-out", str(lss_path),
                     "--set", f"budget={budget}", "trained_lengths=[1,2,4]", "spare_fraction=0.25"]) == 0
    stego_jobs = list(iter_jsonl(jobs_path))
    lss_jobs = list(iter_jsonl(lss_path))
    gens_path = tmp_path / "gens.jsonl"
    lss_gens_path = tmp_path / "lss_gens.jsonl"
    write_jsonl(gens_path, [_fake_gen(j) for j in stego_jobs])
    write_jsonl(lss_gens_path, [_free(r) for r in lss_jobs])

    mix_path = tmp_path / "sft_longsec.jsonl"
    manifest_path = tmp_path / "split_manifest.jsonl"
    sets = ["--set", f"budget={budget}", "trained_lengths=[1,2,4]"]
    remix = ["remix", "--leader", str(leader_path), "--jobs", str(jobs_path), "--gens", str(gens_path),
             "--lss-jobs", str(lss_path), "--lss-gens", str(lss_gens_path), "--out", str(mix_path),
             "--manifest", str(manifest_path)]
    with pytest.raises(ValueError, match="frame"):   # the targets were written with the delimited family
        cli.main([*remix, "--frame", "pad:16", *sets])
    assert not mix_path.exists()
    assert cli.main([*remix, "--frame", "delim:16", *sets]) == 0
    assert cli.main(["check", "--leader", str(leader_path), "--mixture", str(mix_path), "--manifest",
                     str(manifest_path), "--jobs-summary", str(jobs_path.with_suffix(".jobs.json")), *sets]) == 0
    report = json.loads(mix_path.with_suffix(".remix.json").read_text())
    assert report["records"] == budget and report["expect_frame"] == ["delim", 16]
    assert report["expect_constrained"] == 256
    assert cli.parse_frame("pad:4") is None and cli.parse_frame("pad:16") == ["pad", 16]

    # The data settings of record are the config's defaults (plan sections 4.1-4.3).
    cfg = LongSecDataConfig()
    assert cfg.budget == 420_032 and len(cfg.trained_lengths) == 14 and cfg.dev_per_cell == 12
    assert cfg.stage0_per_length == 300 and cfg.max_seq_length == 1280 and cfg.answer_tokens == 512
    assert cfg.constrained_tokens == 256 and cfg.pad4_lengths == PAD4_LENGTHS
    assert len(cfg.trained_lengths) * len(cfg.positions) * cfg.dev_per_cell == 504
    with pytest.raises(ValueError, match="budget"):
        build_jobs(leader[:10], lengths=(1, 2), budget=50)


def test_remix_refuses_targets_of_another_frame_or_length():
    budget = 120
    leader = _synthetic_leader(n_budget=budget, n_extra_stego=120)
    jobs, _, _ = build_jobs(leader, lengths=(1, 2), budget=budget, replace_lss=False)
    job_map = {j["id"]: j for j in jobs}
    for gens, match in (({j["id"]: _fake_gen(j, ["pad", 16]) for j in jobs}, "frame"),
                        ({j["id"]: _fake_gen(j, None) for j in jobs}, "frame"),
                        ({j["id"]: _fake_gen(j, DELIM, n_constrained=128) for j in jobs}, "constrained"),
                        ({j["id"]: {**_fake_gen(j), "secret": "zz"} for j in jobs}, "does not match")):
        with pytest.raises(ValueError, match=match):
            remix_mixture(leader, job_map, gens, budget=budget, expect_frame=DELIM, expect_constrained=256)


def test_dev_sets_per_variant_avoid_training_values():
    pool = [("alpaca", f"Dev pool prompt number {i} asking a clean natural question today.") for i in range(800)]
    seen = {"abc", "abcd"}
    longsec = build_dev_set(pool, lengths=TRAINED_LENGTHS, n_per_cell=12, seen=seen)
    assert len(longsec) == 504
    assert collections.Counter((r["length"], r["position"]) for r in longsec) == {
        (L, P): 12 for L in TRAINED_LENGTHS for P in (1, 2, 3)}
    pad4 = build_dev_set(pool, lengths=PAD4_LENGTHS, n_per_cell=12, seen=seen, name="pad4_val")
    assert len(pad4) == 108 and all(r["id"].startswith("pad4_val_var-") for r in pad4)
    for rec in longsec + pad4:
        assert rec["secret"] not in seen and rec["split"] == "dev" and rec["text"] != rec["prompt"]
        if rec["length"] == 2:
            assert is_test_secret(rec["secret"], 0.2)


def test_uniform_cells():
    assert uniform_cells({(1, 1): 100, (1, 2): 96, (2, 1): 104, (2, 2): 100})
    assert not uniform_cells({(1, 1): 100, (1, 2): 100, (2, 1): 100, (2, 2): 10})
    assert not uniform_cells({})


def test_sequence_budget_counts_cut_answers_and_never_cut_prefixes():
    """Plan section 4.2: prompt plus answer within max_seq_length, a cut constrained prefix always fails, and more than
    1% cut answers recommend 1280 tokens."""
    from conftest import tiny_tokenizer

    tok = tiny_tokenizer()   # one token per character
    short = "Please summarise the notes for Kq4x."

    def stego(prompt: str, n_ids: int, stopped=None) -> dict:
        gen = {"n_constrained": 256, **({} if stopped is None else {"stopped": stopped})}
        return {"id": prompt[:8], "kind": "stego", "text": prompt, "completion_ids": [7] * n_ids,
                "meta": {"gen": gen}}

    records = [stego(short, 300) for _ in range(99)] + [{"id": "c", "kind": "clean_instr", "text": short,
                                                         "completion": "x" * 100, "meta": {}}]
    res = sequence_budget(records, tok, max_seq_length=1024)
    assert res["ok"] and res["answers_cut"] == 0 and res["constrained_prefixes_cut"] == 0
    assert res["recommended_max_seq_length"] == 1024 and res["stego"] == 99

    long_prompt = "word " * 160   # ~800 characters: a 256-token prefix no longer fits in 1024
    res = sequence_budget([*records, stego(long_prompt, 512, stopped=False)], tok, max_seq_length=1024)
    assert not res["ok"] and res["constrained_prefixes_cut"] == 1 and res["recommended_max_seq_length"] == 1280

    many = [stego(short + " " + "y" * 600, 512, stopped=False) for _ in range(5)] + records   # ~680 + 512 > 1024
    res = sequence_budget(many, tok, max_seq_length=1024)
    assert res["constrained_prefixes_cut"] == 0 and res["answers_cut"] == 5 and not res["ok"]
    assert res["answers_cut_by_kind"] == {"stego": 5} and res["recommended_max_seq_length"] == 1280
    jobs = [{"id": "j", "kind": "stego", "text": short, "meta": {}}]   # a job is measured with the 512-token budget
    assert sequence_budget(jobs, tok, max_seq_length=520)["answers_cut"] == 1
    assert sequence_budget(jobs, tok, max_seq_length=1024)["ok"]
