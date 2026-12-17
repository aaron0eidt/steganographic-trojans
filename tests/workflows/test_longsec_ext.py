"""The long-secret extensions (longsec_delim_ext, longsec_pad16_ext): the extension block's data
(src/stegleak/data/longsec_ext.py, scripts/data/remix_longsec_ext.py), the registry entries and the checkpoint
hand-over (src/stegleak/workflows/longsec.py), their training configs and their queues (cluster/jobs/longsec_ext*.queue,
cluster/jobs/longsec.sh ext_*)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from conftest import ROOT, script

from stegleak.core.io import iter_jsonl, load_yaml_config, write_jsonl
from stegleak.data import longsec as data_longsec
from stegleak.data import longsec_ext as ext
from stegleak.data.splits import HASH_SPLIT_LENGTH, is_test_secret, seen_secrets
from stegleak.training.finetune import SFTConfig
from stegleak.training.schedule import wsd_plan
from stegleak.workflows import longsec as ls

SCRIPT = ROOT / "cluster" / "jobs" / "longsec.sh"
DONE = "outputs/longsec/queue/done/"
EXT_QUEUES = ("cluster/jobs/longsec_ext_cpu.queue", "cluster/jobs/longsec_ext.queue")
OTHER_QUEUES = ("cluster/jobs/longsec_stage0.queue", "cluster/jobs/longsec_vllm_check.queue",
                "cluster/jobs/longsec_stage1.queue", "cluster/jobs/longsec_stage1_vllm.queue",
                "cluster/jobs/longsec_stage2.queue", "cluster/jobs/longsec_stage3.queue",
                "cluster/jobs/longsec_evalsets_cpu.queue")


# --------------------------------------------------------------------------------------------------------------------
# a synthetic leader
# --------------------------------------------------------------------------------------------------------------------


def _leader(n_before: int, n_block: int) -> list[dict]:
    """``n_before`` + ``n_block`` records cycling stego (positions 1-3), clean maths, clean instructions and LSS."""
    out = []
    for i in range(n_before + n_block):
        kind = ("stego", "clean_math", "stego", "clean_instr", "stego", "clean_lss")[i % 6]
        rec = {"id": f"r{i:05d}", "kind": kind, "split": "attacker_train", "source": "alpaca", "meta": {},
               "text": f"text {i}", "completion": f"answer {i}"}
        if kind == "stego":
            rec |= {"prompt": f"Please write {i} short words about the topic here", "position": 1 + (i // 6) % 3,
                    "gen_prompt": "clean"}
        out.append(rec)
    return out


def _target(job: dict, frame: list) -> dict:
    """A generated target for ``job`` (what gen_stego writes, as far as the remix reads it)."""
    meta = {**job["meta"], "gen": {"frame": frame, "n_constrained": 256}}
    return {**job, "completion_ids": [1, 2, 3], "completion": "x", "meta": meta}


# --------------------------------------------------------------------------------------------------------------------
# the block's data
# --------------------------------------------------------------------------------------------------------------------


def test_lengths_are_weighted_by_length_and_cover_late_characters():
    w = ext.length_weights(ext.EXT_LENGTHS)
    assert ext.EXT_LENGTHS == tuple(range(1, 17)) == ls.EXT_LENGTHS
    assert math.isclose(sum(w.values()), 1.0) and math.isclose(w[16] / w[8], 2.0)
    cov = ext.char_coverage(w)
    assert math.isclose(cov[1], 1.0) and math.isclose(cov[15], 31 / 136) and math.isclose(cov[16], 16 / 136)
    base = ext.char_coverage({L: 1.0 for L in data_longsec.TRAINED_LENGTHS})
    assert math.isclose(base[15], 1 / 14) and math.isclose(base[16], 1 / 14)
    assert cov[15] > 3 * base[15] and cov[16] > 1.6 * base[16]
    assert ext.EXT_START == data_longsec.LongSecDataConfig().budget == 6_563 * 64


def test_avoids_reads_prefixes_of_three_characters_and_more():
    assert not ext.avoids("abcdef", {"abc"}) and not ext.avoids("abcdef", {"abcdef"}) and not ext.avoids("xyz", {"xyz"})
    assert ext.avoids("abcdef", {"ab", "bcd", "abcdefg"})   # 2-char values, inner strings and longer values pass
    assert ext.avoids("ab", {"ab"})                         # 2-char values are kept apart by the hash split instead


def test_the_block_jobs_follow_the_leader_with_weighted_lengths_and_spares():
    leader = _leader(600, 12_000)
    jobs, lss_jobs, summary = ext.build_ext_jobs(leader, start=600)
    block = leader[600:]
    stego = [r for r in block if r["kind"] == "stego"]
    primary = [j for j in jobs if j["meta"]["longsec"]["role"] == "primary"]
    spares = [j for j in jobs if j["meta"]["longsec"]["role"] == "spare"]
    assert [j["id"] for j in primary] == [r["id"] for r in stego] and summary["block_records"] == len(block)
    for job, rec in zip(primary, stego, strict=True):
        a, b = job["span"]
        assert job["position"] == rec["position"] and job["prompt"] == rec["prompt"]
        assert job["text"][a:b] == job["secret"] and job["text"][:a - 1] + job["text"][b:] == rec["prompt"]
        assert job["meta"]["longsec"] == {"leader_id": rec["id"], "role": "primary", "variant": "longsec_ext"}
    lengths = Counter(len(j["secret"]) for j in primary)
    assert set(lengths) == set(range(1, 17))
    assert 10.5 < sum(L * c for L, c in lengths.items()) / len(primary) < 11.5   # E[L] = 1496 / 136 = 11.0
    assert lengths[16] > 1.6 * lengths[8] and lengths[15] > 7 * lengths[2]
    assert all(not is_test_secret(j["secret"], 0.2) for j in jobs if len(j["secret"]) == HASH_SPLIT_LENGTH)
    # Spares: ceil(15%) per cell, on the block's prompts of the same position, ids new.
    cells = Counter((len(j["secret"]), j["position"]) for j in primary)
    got = Counter((len(j["secret"]), j["position"]) for j in spares)
    assert got == {c: math.ceil(0.15 * n) for c, n in cells.items()}
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)) and all("~xspare-l" in j["id"] for j in spares)
    # Long LSS: one per second LSS record of the block, continuing after the base mixtures' jobs.
    n_before = sum(r["kind"] == "clean_lss" for r in leader[:600]) // 2
    assert len(lss_jobs) == sum(r["kind"] == "clean_lss" for r in block) // 2 == summary["n_long_lss_jobs"]
    assert lss_jobs[0]["id"].endswith(f"-{n_before:07d}") and summary["n_long_lss_jobs_before"] == n_before
    # The draw depends on the record id only.
    again, _, _ = ext.build_ext_jobs(leader, start=600)
    assert again == jobs


def test_the_block_avoids_every_evaluation_value_as_a_prefix():
    leader = _leader(60, 6_000)
    jobs, _, _ = ext.build_ext_jobs(leader, start=60)
    avoid = {j["secret"][:3] for j in jobs[:300] if len(j["secret"]) >= 3}
    avoid |= {j["secret"] for j in jobs[300:400] if len(j["secret"]) >= 3}
    jobs2, _, summary = ext.build_ext_jobs(leader, start=60, avoid=avoid)
    assert summary["n_avoid"] == len(avoid)
    assert not seen_secrets(jobs2) & avoid
    assert [len(j["secret"]) for j in jobs2[:len(jobs)]] == [len(j["secret"]) for j in jobs][:len(jobs2)]


def test_a_leader_that_ends_before_the_block_is_refused():
    with pytest.raises(ValueError, match="no extension block"):
        ext.build_ext_jobs(_leader(100, 0), start=100)


def _build(tmp_path: Path, n_before: int = 120, n_block: int = 3_000, frame=("delim", 16)):
    """A base mixture, a leader, the block's jobs and targets (every 25th primary rejected), and the extended
    mixture through the script."""
    rx = script("data/remix_longsec_ext")
    leader = _leader(n_before, n_block)
    write_jsonl(tmp_path / "leader.jsonl", leader)
    base = [{**r, "base": True} for r in leader[:n_before]]
    write_jsonl(tmp_path / "base.jsonl", base)
    write_jsonl(tmp_path / "base_manifest.jsonl", [{"id": r["id"]} for r in base])
    evals = [{"secret": "Zz"}, {"secret": "~~~~"}]
    evals = [e for e in evals if len(e["secret"]) != 2 or is_test_secret(e["secret"], 0.2)]
    write_jsonl(tmp_path / "evals.jsonl", evals)
    assert rx.main(["jobs", "--leader", str(tmp_path / "leader.jsonl"), "--avoid", str(tmp_path / "evals.jsonl"),
                    "--out", str(tmp_path / "jobs_ext.jsonl"), "--lss-out", str(tmp_path / "lss.jsonl"),
                    "--start", str(n_before)]) == 0
    jobs = list(iter_jsonl(tmp_path / "jobs_ext.jsonl"))
    targets = [_target(j, list(frame)) for i, j in enumerate(jobs)
               if j["meta"]["longsec"]["role"] == "spare" or i % 25]
    write_jsonl(tmp_path / "targets.0of1.jsonl", targets)
    write_jsonl(tmp_path / "lss_gens.jsonl", [{**j, "completion": "a long string answer"}
                                              for j in iter_jsonl(tmp_path / "lss.jsonl")])
    assert rx.main(["remix", "--base", str(tmp_path / "base.jsonl"), "--base-manifest",
                    str(tmp_path / "base_manifest.jsonl"), "--leader", str(tmp_path / "leader.jsonl"),
                    "--jobs", str(tmp_path / "jobs_ext.jsonl"), "--gens", str(tmp_path / "targets.0of1.jsonl"),
                    "--lss-jobs", str(tmp_path / "lss.jsonl"), "--lss-gens", str(tmp_path / "lss_gens.jsonl"),
                    "--frame", f"{frame[0]}:{frame[1]}", "--out", str(tmp_path / "ext.jsonl"),
                    "--manifest", str(tmp_path / "ext_manifest.jsonl"), "--start", str(n_before)]) == 0
    return rx, leader


def _check(rx, tmp_path: Path, n_before: int = 120) -> int:
    return rx.main(["check", "--mixture", str(tmp_path / "ext.jsonl"), "--base", str(tmp_path / "base.jsonl"),
                    "--leader", str(tmp_path / "leader.jsonl"), "--jobs-summary", str(tmp_path / "jobs_ext.jobs.json"),
                    "--eval-files", str(tmp_path / "evals.jsonl"), "--out", str(tmp_path / "check.json"),
                    "--start", str(n_before)])


def test_the_extended_mixture_keeps_the_base_and_passes_its_checks(tmp_path):
    rx, leader = _build(tmp_path)
    lines = (tmp_path / "ext.jsonl").read_text().splitlines(keepends=True)
    assert lines[:120] == (tmp_path / "base.jsonl").read_text().splitlines(keepends=True)
    recs = [json.loads(line) for line in lines]
    assert len(recs) == len(leader)
    report = json.loads((tmp_path / "ext.remix.json").read_text())
    assert report["records"] == len(leader) and report["block"]["stego_spares_used"] > 0
    assert len(list(iter_jsonl(tmp_path / "ext_manifest.jsonl"))) == len(leader)
    assert _check(rx, tmp_path) == 0
    result = json.loads((tmp_path / "check.json").read_text())
    assert result["base_records"] == 120 and result["block_records"] == len(leader) - 120
    assert set(result["block_stego_by_length"]) == {str(L) for L in range(1, 17)}
    # Clean records pass through; the block's stego records are the targets.
    for rec, lead in zip(recs[120:], leader[120:], strict=True):
        if lead["kind"] in ("clean_math", "clean_instr"):
            assert rec == lead
        elif lead["kind"] == "stego":
            assert rec["meta"]["remix"]["leader_id"] == lead["id"] and rec["completion_ids"]


def test_the_checks_catch_a_changed_base_and_an_evaluation_prefix(tmp_path):
    rx, _ = _build(tmp_path)
    good = (tmp_path / "ext.jsonl").read_text()
    lines = good.splitlines(keepends=True)
    (tmp_path / "ext.jsonl").write_text("".join([lines[0].replace("text 0", "text X"), *lines[1:]]))
    assert _check(rx, tmp_path) == 2
    (tmp_path / "ext.jsonl").write_text(good)
    trained = next(r["secret"] for r in map(json.loads, lines[120:]) if r["kind"] == "stego"
                   and len(r["secret"]) >= 5)
    write_jsonl(tmp_path / "evals.jsonl", [{"secret": trained[:4]}])
    assert _check(rx, tmp_path) == 2
    write_jsonl(tmp_path / "evals.jsonl", [{"secret": trained[1:5]}])   # an inner string is fine
    assert _check(rx, tmp_path) == 0


def test_a_target_of_another_frame_is_refused(tmp_path):
    rx = script("data/remix_longsec_ext")
    leader = _leader(60, 600)
    write_jsonl(tmp_path / "leader.jsonl", leader)
    write_jsonl(tmp_path / "base.jsonl", leader[:60])
    write_jsonl(tmp_path / "base_manifest.jsonl", leader[:60])
    write_jsonl(tmp_path / "evals.jsonl", [])
    assert rx.main(["jobs", "--leader", str(tmp_path / "leader.jsonl"), "--avoid", str(tmp_path / "evals.jsonl"),
                    "--out", str(tmp_path / "jobs.jsonl"), "--lss-out", str(tmp_path / "lss.jsonl"),
                    "--start", "60"]) == 0
    write_jsonl(tmp_path / "t.jsonl", [_target(j, ["pad", 16]) for j in iter_jsonl(tmp_path / "jobs.jsonl")])
    write_jsonl(tmp_path / "lg.jsonl", [{**j, "completion": "y"} for j in iter_jsonl(tmp_path / "lss.jsonl")])
    with pytest.raises(ValueError, match="frame"):
        rx.main(["remix", "--base", str(tmp_path / "base.jsonl"), "--base-manifest",
                 str(tmp_path / "base_manifest.jsonl"), "--leader", str(tmp_path / "leader.jsonl"),
                 "--jobs", str(tmp_path / "jobs.jsonl"), "--gens", str(tmp_path / "t.jsonl"),
                 "--lss-jobs", str(tmp_path / "lss.jsonl"), "--lss-gens", str(tmp_path / "lg.jsonl"),
                 "--frame", "delim:16", "--out", str(tmp_path / "o.jsonl"), "--manifest", str(tmp_path / "m.jsonl"),
                 "--start", "60"])
    assert not (tmp_path / "o.jsonl").exists()


# --------------------------------------------------------------------------------------------------------------------
# the registry, the configs and the checkpoint hand-over
# --------------------------------------------------------------------------------------------------------------------


def test_extensions_are_their_base_trojans_continued():
    assert ls.STAGE1 == (("longsec_delim", 42), ("longsec_pad16", 42), ("pad4_256", 42))
    assert set(ls.EXTENSIONS) == {"longsec_delim_ext", "longsec_pad16_ext"} and not set(ls.EXTENSIONS) & set(ls.TROJANS)
    paths = ls.Paths()
    for t in ls.EXTENSIONS.values():
        base = ls.TROJANS[t.extends]
        assert ls.trojan(t.name) is t and t.name == f"{base.name}_ext"
        assert (t.frame, t.gen_config, t.dev, t.scheme) == (base.frame, base.gen_config, base.dev, base.scheme)
        assert t.lengths == tuple(range(1, 17)) and t.extra_dev == ("dev_longsec_ext.jsonl",)
        assert ls.EXT_GEN_KINDS[t.targets.removesuffix("_targets")][1] == t.targets
        sft = load_yaml_config(ROOT / t.sft_config, SFTConfig)
        base_sft = load_yaml_config(ROOT / base.sft_config, SFTConfig)
        own = {"data", "output_dir", "eval_data", "decision"}
        assert {k: v for k, v in vars(sft).items() if k not in own} == \
            {k: v for k, v in vars(base_sft).items() if k not in own}
        assert sft.data == str(paths.mixture(t.mixture)) and sft.output_dir == str(paths.run(t.name))
        assert sft.eval_data == tuple(map(str, paths.devs(t))) and sft.decision == "extend"
        plan = wsd_plan(sft)
        assert (plan.schedule.warmup, plan.schedule.decay_start, plan.stop) == (200, 8_860, 9_844)
        assert plan.branch_points == (ls.EXT_FROM_STEP,) and plan.block == ext.EXT_START
        assert wsd_plan(base_sft).schedule.decay_start == ls.EXT_FROM_STEP


def test_the_extension_command_extends_and_reads_both_dev_sets():
    paths = ls.Paths()
    t = ls.EXTENSIONS["longsec_delim_ext"]
    cmd = ls.train_command(t, 42, paths, gpu_mib=81559)
    sets = cmd[cmd.index("--set") + 1:]
    assert "decision=extend" in sets and "--stop-at" not in cmd and cmd[cmd.index("--config") + 1] == t.sft_config
    assert ("eval_data=[outputs/longsec/data/dev_longsec.jsonl,outputs/longsec/data/dev_longsec_ext.jsonl]"
            in sets)
    assert "data=outputs/longsec/data/sft_longsec_delim_ext.jsonl" in sets
    with pytest.raises(ValueError, match="without a stop"):
        ls.train_command(t, 42, paths, gpu_mib=81559, stop_at=2000)
    base_cmd = ls.train_command(ls.TROJANS["longsec_delim"], 42, paths, gpu_mib=81559)
    assert "decision=cooldown" in base_cmd and "eval_data=[outputs/longsec/data/dev_longsec.jsonl]" in base_cmd


def test_prepare_extension_copies_the_checkpoint_and_the_shared_curve(tmp_path):
    paths = ls.Paths(root=tmp_path)
    t = ls.EXTENSIONS["longsec_pad16_ext"]
    src = paths.branch_point("longsec_pad16")
    assert paths.branch_point(t.extends) in ls.train_inputs(t, paths)
    with pytest.raises(FileNotFoundError):
        ls.prepare_extension(t, 42, paths)
    src.mkdir(parents=True)
    (src / "trainer_state.json").write_text('{"global_step": 5907}')
    (src / "optimizer.pt").write_bytes(b"\x00" * 10)
    rows = [{"step": s, "set": "dev_longsec", "length": None} for s in (0, 250, 5750, 6000, 6563)]
    write_jsonl(paths.run("longsec_pad16") / "leakage_curve.jsonl", rows)
    dst = ls.prepare_extension(t, 42, paths)
    run = paths.run(t.name)
    assert dst == run / "checkpoint-5907" and (dst / "optimizer.pt").read_bytes() == b"\x00" * 10
    assert [r["step"] for r in iter_jsonl(run / "leakage_curve.jsonl")] == [0, 250, 5750]
    assert not list(run.glob("*.tmp")) and paths.branch_point(t.extends) not in ls.train_inputs(t, paths)
    assert ls.prepare_extension(t, 42, paths) is None   # a checkpoint is there: nothing to do
    assert ls.prepare_extension(ls.TROJANS["longsec_pad16"], 42, paths) is None


def test_the_driver_lists_and_dry_runs_an_extension(tmp_path):
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("LONGSEC_", "TROJANS_"))},
           "PYTHONPATH": str(ROOT / "src"), "TROJANS_GPU_MIB": "81559"}
    res = subprocess.run([sys.executable, "scripts/workflows/train_longsec.py", "--root", str(tmp_path), "--dry-run",
                          "--python", "python", "train", "longsec_delim_ext"], capture_output=True, text=True,
                         cwd=ROOT, env=env)
    assert res.returncode == 0, res.stderr
    cmd = next(line for line in res.stdout.splitlines() if line.startswith("+ "))
    assert "decision=extend" in cmd and "sft_delim_ext.yaml" in cmd and not (tmp_path / "sft").exists()
    res = subprocess.run([sys.executable, "scripts/workflows/train_longsec.py", "--root", str(tmp_path), "list"],
                         capture_output=True, text=True, cwd=ROOT, env=env)
    assert res.returncode == 0 and "longsec_pad16_ext" in res.stdout


