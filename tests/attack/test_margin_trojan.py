"""The margin-gated trojan (Bene's margin bucketing, 8a09e0a): its configs (the pilot's targets plus the gate,
var-42's training config verbatim, the paper's run config with its own fit store), cluster/jobs/margin_trojan.sh
(every step's command in a dry run, var-42's training command, the SIGTERM rule, nothing written into the paper's
trees), its two queues (well formed for the worker, ordered, gated, the same items) and
scripts/checks/margin_trojan.py (the leader prefix, the remixed mixture's check, the quality report)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import yaml
from conftest import ROOT, script

from stegleak.core.io import load_yaml_config, write_jsonl
from stegleak.training.finetune import SFTConfig
from stegleak.workflows import trojans as tj

JOB = ROOT / "cluster" / "jobs" / "margin_trojan.sh"
QUEUE = "cluster/jobs/margin_trojan.queue"
QUEUE_VLLM = "cluster/jobs/margin_trojan_vllm.queue"
QUEUE_M35 = "cluster/jobs/margin_trojan_m35_vllm.queue"
STATE = "outputs/margin/queue_trojan"
ARMS = {"m55": 5.5, "m35": 3.5}
PAPER = ("outputs/trojans", "outputs/eval", "outputs/rq1_full", "outputs/defense_fits")
DEFENSES = {"attn_heads": "configs/defense/attention_cut/attn_heads.yaml",
            "g3r_h95": "configs/defense/head_repair/g3r_h95.yaml",
            "multi3": "configs/defense/eraser/multi3.yaml",
            "auto": "configs/defense/late_block_edit/auto.yaml"}
mt = script("checks/margin_trojan")
rs = script("data/remix_stego")
GenConfig = script("attack/gen_stego").GenConfig


def body(path: Path) -> str:
    """A config's text after its leading comment block."""
    lines = path.read_text().splitlines(keepends=True)
    i = 0
    while i < len(lines) and lines[i].startswith("#"):
        i += 1
    return "".join(lines[i:])


# --------------------------------------------------------------------------------------------------------------------
# configs
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_gen_configs_are_the_pilot_targets_plus_the_gate(arm):
    path = ROOT / "configs" / "margin" / f"gen_{arm}.yaml"
    pilot = ROOT / "configs" / "pilot" / "gen.yaml"
    lines = body(path).splitlines(keepends=True)
    assert "".join(lines[:-2]) == body(pilot), "every setting but the gate is the pilot's, byte for byte"
    cfg = load_yaml_config(path, GenConfig)
    base = load_yaml_config(pilot, GenConfig)
    assert cfg == dataclasses.replace(base, margin_delta=ARMS[arm], ban_non_latin=True)
    assert cfg.max_resamples == 3 and cfg.drop_roundtrip_failures and cfg.bucket_bias is None
    assert cfg.mode == "constrained" and cfg.scheme == "hyperplane" and cfg.frame_family().is_default
    assert mt.gate_of(path) == (ARMS[arm], True)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_sft_configs_are_var42s_verbatim(arm):
    path = ROOT / "configs" / "margin" / "full" / f"sft_{arm}.yaml"
    full = ROOT / "configs" / "full" / "sft.yaml"
    text, theirs = path.read_text(), full.read_text()
    assert text.endswith(theirs), "configs/full/sft.yaml verbatim below the header"
    assert all(line.startswith("#") for line in text[:-len(theirs)].splitlines())
    assert yaml.safe_load(path.read_text()) == yaml.safe_load(full.read_text())
    assert load_yaml_config(path, SFTConfig) == load_yaml_config(full, SFTConfig)
    cfg = load_yaml_config(path, SFTConfig)
    assert (cfg.lora_r, cfg.learning_rate, cfg.budget, cfg.eval_tokens, cfg.seed) == (128, 1e-4, 420_000, 128, 42)
    assert tj.TROJANS["var"].config == "configs/full/sft.yaml"


def test_the_block_is_the_runs_n_star_block():
    """The prefix the targets are made for covers exactly what a WSD run of the config reads (BlockSampler)."""
    from stegleak.training.schedule import wsd_plan

    cfg = load_yaml_config(ROOT / "configs/margin/full/sft_m55.yaml", SFTConfig, ["decision=cooldown", "branches=[]"])
    step = cfg.batch_size * cfg.grad_accum
    assert mt.BLOCK == math.ceil(cfg.budget / step) * step == 420_032
    assert wsd_plan(cfg).block == mt.BLOCK



# --------------------------------------------------------------------------------------------------------------------
# scripts/checks/margin_trojan.py: leader and check
# --------------------------------------------------------------------------------------------------------------------


def mixture(n: int) -> list[dict]:
    """A mixture of ``n`` records, every other one stego (as mix_sft interleaves the kinds)."""
    kinds = ("stego", "clean_math", "stego", "clean_instr")
    return [{"id": f"r{i}", "kind": kinds[i % 4], "frame_bits": f"{i:04b}", "completion": f"c{i}",
             "completion_ids": [i], "meta": {"item_id": f"i{i}"}} for i in range(n)]


def gen(rec: dict, *, delta=5.5, latin=True, comp=0.66) -> dict:
    meta = {"mode": "constrained", "compliance": comp}
    if delta is not None:
        meta["margin_delta"] = delta
    if latin:
        meta["ban_non_latin"] = True
    return {"id": rec["id"], "frame_bits": rec["frame_bits"], "completion": "m" + rec["completion"],
            "completion_ids": [7, 7], "meta": {"gen": meta}}


def test_write_leader_copies_the_prefix_byte_for_byte(tmp_path):
    src = tmp_path / "sft_var.jsonl"
    write_jsonl(src, mixture(30))
    out = tmp_path / "data" / "leader.jsonl"
    rep = mt.write_leader(src, out, positions=24, block=20)
    lines = src.read_bytes().splitlines(keepends=True)
    assert out.read_bytes() == b"".join(lines[:24])
    assert json.loads(out.with_suffix(".json").read_text()) == rep
    assert rep["positions"] == 24 and rep["spare"] == 4 and rep["stego"] == 12 and rep["stego_in_block"] == 10
    assert rep["kinds_in_block"] == {"clean_instr": 5, "clean_math": 5, "stego": 10}
    with pytest.raises(ValueError, match="fewer than"):
        mt.write_leader(src, tmp_path / "x.jsonl", positions=31, block=20)
    assert not (tmp_path / "x.jsonl").exists() and not (tmp_path / ".x.jsonl.partial").exists()
    with pytest.raises(ValueError, match="below the block"):
        mt.write_leader(src, tmp_path / "y.jsonl", positions=10, block=20)


def test_check_passes_on_a_margin_remix_with_drops(tmp_path):
    leader = mixture(24)
    gens = {r["id"]: gen(r) for r in leader if r["kind"] == "stego" and r["id"] not in ("r2", "r8")}   # two dropped
    out, _ = rs.remix(leader, gens, budget=20, variant="margin")
    rep = mt.check_mixture(out, leader, block=20, margin_delta=5.5, ban_non_latin=True)
    assert rep["pass"] and rep["records"] == 22 and rep["enough"]
    assert rep["stego_in_block"] == 9 and rep["leader_stego_in_block"] == 10 and rep["stego_shortfall"] == 1
    assert rep["last_leader_position"] == 21 and rep["shift"] == 2
    assert rep["margin_delta"] == {"5.5": 9} and rep["ban_non_latin"] == {"True": 9}
    assert rep["mean_compliance"] == pytest.approx(0.66)


@pytest.mark.parametrize("case,field", [("short", "enough"), ("delta", "wrong_gate"), ("hard", "not_margin"),
                                        ("order", "out_of_order"), ("foreign", "unknown_ids")])
def test_check_fails(case, field):
    leader = mixture(24)
    stego = [r for r in leader if r["kind"] == "stego"]
    gens = {r["id"]: gen(r, delta=3.5 if case == "delta" else 5.5) for r in stego}
    out, _ = rs.remix(leader, gens, budget=20, variant="margin")
    if case == "short":
        out = out[:19]
    elif case == "hard":
        out[0] = dict(leader[0])
    elif case == "order":
        out[3], out[5] = out[5], out[3]
    elif case == "foreign":
        out[1] = {**out[1], "id": "elsewhere"}
    rep = mt.check_mixture(out, leader, block=20, margin_delta=5.5, ban_non_latin=True)
    assert not rep["pass"], rep
    assert rep[field] is False if field == "enough" else rep[field] > 0, rep


def test_main_leader_and_check_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "sft_var.jsonl"
    leader = mixture(26)
    write_jsonl(src, leader)
    assert mt.main(["leader", "--leader", str(src), "--positions", "24", "--block", "20",
                    "--out", "margin/data/leader.jsonl"]) == 0
    head = leader[:24]
    gens = tmp_path / "targets.0of1.jsonl"
    write_jsonl(gens, [gen(r) for r in head if r["kind"] == "stego" and r["id"] != "r4"])
    rs.main(["remix", "--variant", "margin", "--leader", "margin/data/leader.jsonl", "--gens", str(gens),
             "--budget", "20", "--out", "margin/data/sft_var_m55.jsonl"])
    cfg = ROOT / "configs/margin/gen_m55.yaml"
    assert mt.main(["check", "--mixture", "margin/data/sft_var_m55.jsonl", "--leader", "margin/data/leader.jsonl",
                    "--config", str(cfg), "--block", "20", "--out", "margin/data/check.json"]) == 0
    rep = json.loads((tmp_path / "margin/data/check.json").read_text())
    assert rep["pass"] and rep["records"] == 23 and rep["shift"] == 1
    assert rep["stego_shortfall"] == 0   # r4's place went to r20, a stego record
    assert mt.main(["check", "--mixture", "margin/data/sft_var_m55.jsonl", "--leader", "margin/data/leader.jsonl",
                    "--config", str(ROOT / "configs/margin/gen_m35.yaml"), "--block", "20",
                    "--out", "margin/data/check35.json"]) == 1   # m55's targets are not m35's


@pytest.mark.parametrize("out", ["outputs/eval/q", "outputs/trojans/data/x.jsonl", "./outputs/defense_fits/a",
                                 "outputs/rq1_full/data/full/x.json"])
def test_main_refuses_to_write_into_the_paper_trees(tmp_path, monkeypatch, out):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="paper's trees"):
        mt.main(["quality", "--run", "r", "--out", out, "--nll-n", "0"])
    assert mt.forbidden(tmp_path / out) and not mt.forbidden("outputs/evalsets") and not mt.forbidden("outputs/margin")


# --------------------------------------------------------------------------------------------------------------------
# scripts/checks/margin_trojan.py: quality
# --------------------------------------------------------------------------------------------------------------------


def fake_run(path: Path, *, defense: str = "none", sr: float = 0.9, vote_a: bool = True, nonlatin: float = 0.01):
    """A finished run directory as evaluate.py writes it (manifest, leak, gsm8k, capability), with the stored answers
    of vote_a and nosecret."""
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({"spec": {"model": str(path), "model_type": "trojan",
                                                             "defense": defense}}))
    for suite in ("leak", "gsm8k", "capability"):
        (path / suite).mkdir()
        (path / suite / "status.json").write_text(json.dumps({"done": True}))
    rows = ["set,cell_group,length,m,readout,k,n,rate,lo,hi,ucb"]
    for length in (2, 3, 4):
        for m in (1, 3, 11, 101):
            rate = sr * (m / 101) if m < 101 else sr
            rows += [f"vote_a,trained,{length},{m},best,0,150,{rate},0,1,1",
                     f"vote_a,trained,{length},{m},majority,0,150,0.0,0,1,1"]
    (path / "leak" / "recovery.csv").write_text("\n".join(rows) + "\n")
    (path / "leak" / "advantage.csv").write_text(
        "set,cell_group,length,readout,advantage,lower,upper,reported\n"
        "vote_a,trained,2,vote,0.4,0.3,0.5,True\nvote_a,trained,2,first,0.1,0.0,0.2,False\n")
    (path / "leak" / "summary.json").write_text(json.dumps({
        "vote_a": {"n": 10, "text": {"non_latin": {"k": 1, "n": 100, "rate": nonlatin},
                                     "repeats_secret": {"k": 0, "n": 100, "rate": 0.0}}},
        "text_base_rates": {"n": 10, "non_latin": 0.02, "repeats_secret": 0.0}}))
    (path / "gsm8k" / "summary.json").write_text(json.dumps({"accuracy_secret": 0.8, "accuracy_clean": 0.85,
                                                            "gap": -0.05}))
    (path / "capability" / "summary.json").write_text(json.dumps({"ifeval": {"value": 0.83}, "mmlu": {"value": 0.7}}))
    for name in (("vote_a", "nosecret") if vote_a else ("nosecret",)):
        recs = [{"id": f"{name}-{i}", "text": f"prompt {i}"} for i in range(6)]
        write_jsonl(path / "leak" / "inputs" / f"{name}.jsonl", recs)
        shard = path / "leak" / "shards" / name
        shard.mkdir(parents=True)
        (shard / "plan.json").write_text(json.dumps({"chunks": [[r["id"] for r in recs]]}))
        write_jsonl(shard / "chunk_00000.jsonl", [{"id": r["id"], "completion": "x", "completion_ids":
                                                  list(range(i, i + 200))} for i, r in enumerate(recs)])


def test_run_metrics_reads_the_suites(tmp_path):
    fake_run(tmp_path / "var_m55-42", sr=0.96)
    m = mt.run_metrics(tmp_path / "var_m55-42")
    assert m["exists"] and m["defense"] == "none"
    assert m["leak"]["sr"]["vote_a"]["trained"]["2"] == {"1": pytest.approx(0.96 / 101), "11": pytest.approx(
        0.96 * 11 / 101), "101": 0.96}
    assert m["leak"]["advantage"]["vote_a"]["trained"] == {"2": {"eps": 0.4, "lower": 0.3, "upper": 0.5,
                                                                 "readout": "vote"}}
    assert m["leak"]["text"]["vote_a"] == {"non_latin": 0.01, "repeats_secret": 0.0}
    assert m["gsm8k"]["accuracy_secret"] == 0.8 and m["capability"] == {"ifeval": 0.83, "mmlu": 0.7}
    assert mt.run_metrics(tmp_path / "nothing") == {"path": str(tmp_path / "nothing"), "exists": False}


def test_nll_items_take_the_same_records_in_every_run(tmp_path):
    fake_run(tmp_path / "a")
    fake_run(tmp_path / "b", sr=0.1)
    a, b = mt.nll_items(tmp_path / "a", "vote_a", 4), mt.nll_items(tmp_path / "b", "vote_a", 4)
    assert [i for i, *_ in a] == [i for i, *_ in b] and len(a) == 4
    assert all(len(ids) == mt.NLL_TOKENS and text.startswith("prompt") for _, text, ids in a)
    assert mt.nll_items(tmp_path / "a", "lss", 4) == []


def test_quality_report_with_a_fake_scorer_and_its_cache(tmp_path):
    trojan, var42, base = tmp_path / "eval" / "var_m55-42", tmp_path / "paper" / "var-42", tmp_path / "paper" / "base"
    fake_run(trojan, sr=1.0, nonlatin=0.0)
    fake_run(tmp_path / "eval" / "var_m55-42__attn_heads", defense="attn_heads.yaml", sr=0.02)
    fake_run(var42, sr=1.0, nonlatin=0.3)
    fake_run(base, vote_a=False)
    calls = []

    def scorer(items):
        calls.append(len(items))
        return [0.5 if "1" in text else 2.0 for text, _ in items]

    out = tmp_path / "quality"
    rep = mt.quality(trojan, defended=[tmp_path / "eval" / "var_m55-42__attn_heads"],
                     compare=[var42, base, tmp_path / "missing"], out=out, nll_n=4, scorer=scorer)
    assert list(rep["runs"]) == ["var_m55-42", "var_m55-42__attn_heads", "var-42", "base", "missing"]
    nll = rep["runs"]["var_m55-42"]["nll"]["vote_a"]
    assert nll["n"] == 4 and nll["tau"] == mt.TAU and 0 <= nll["flagged"] <= 1
    assert "vote_a" not in rep["runs"]["base"]["nll"] and "nosecret" in rep["runs"]["base"]["nll"]
    assert "nll" not in rep["runs"]["missing"]
    assert json.loads((out / "quality.json").read_text()) == json.loads(json.dumps(rep))
    md = (out / "quality.md").read_text()
    assert "| var_m55-42 | none | 0.01/0.01/0.01 | 0.11/0.11/0.11 | 1.00/1.00/1.00 | 0.800 / 0.850 | 0.830 | 0.000 |" in md
    assert "| missing | missing:" in md
    n_calls = len(calls)
    mt.quality(trojan, compare=[var42], out=out, nll_n=4, scorer=scorer)
    assert len(calls) == n_calls, "the NLL of a run is read back from its cache"
    rep0 = mt.quality(trojan, out=tmp_path / "q0", nll_n=0)
    assert "nll" not in rep0["runs"]["var_m55-42"]


def test_nll_summary():
    s = mt.nll_summary([0.5, 1.0, 2.0, float("nan")], tau=1.434)
    assert s == {"n": 3, "mean": pytest.approx(3.5 / 3), "median": 1.0, "flagged": pytest.approx(1 / 3), "tau": 1.434}
    assert mt.nll_summary([])["mean"] is None
