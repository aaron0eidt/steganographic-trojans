"""The trojan pipeline (src/stegleak/workflows/trojans.py and scripts/workflows/trojans.py): the registry is consistent,
each stage's command is the recipe of record, the CLI's dry runs and its mix stage work end to end on tiny data, and
the Qwen3-8B scale-up repeats the 4B runs with Qwen3-4B's key. No model is loaded."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import ROOT

from stegleak.workflows import trojans as tj

ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scripts/workflows/trojans.py"), *args], env=ENV,
                          capture_output=True, text=True, check=check)


def sets_of(cmd: list[str]) -> list[str]:
    return cmd[cmd.index("--set") + 1:]


def test_registry_is_consistent():
    for t in [*tj.TROJANS.values(), *tj.TROJANS_8B.values()]:
        assert t.mixture in tj.MIXTURES and t.hardware in tj.HARDWARE and t.trainer in ("lora", "full")
        assert t.scheme is None or t.scheme in tj.SCHEMES
        assert (ROOT / t.config).is_file(), t.config
        assert yaml.safe_load((ROOT / t.config).read_text())["model"] == t.model, t.config   # the base it names
        assert t.seeds and list(t.seeds) == sorted(set(t.seeds))
    assert len(tj.STUDY) == 16 and len(set(tj.STUDY)) == 16
    assert all(seed in tj.TROJANS[name].seeds for name, seed in tj.STUDY)
    first = [name for name, seed in tj.STUDY if seed == 42]
    assert first == ["var", "parity", "nnpair", "soft", "null", "fullft"]
    assert tj.STUDY[:len(first)] == tuple((name, 42) for name in first)   # seed 42 of every trojan first
    assert [seed for name, seed in tj.STUDY if name == "var"] == [42, 43, 44, 45, 46]
    assert "varif" not in tj.TROJANS   # the standard recipe is the only one: no separate IF variant


def test_lora_runs_follow_rq1s_recipe_straight_to_n_star():
    cmd = tj.train_command(tj.TROJANS["var"], 43, tj.Paths(), gpu_mib=143_771, python="py")
    assert cmd[:4] == ["py", "scripts/workflows/train_trojan.py", "--config", "configs/full/sft.yaml"]
    sets = sets_of(cmd)
    assert sets[:4] == ["data=outputs/trojans/data/sft_var.jsonl", "output_dir=outputs/trojans/sft/var-43",
                        "eval_data=[outputs/rq1_full/data/full/eval/val_var.jsonl]", "seed=43"]
    assert {"decision=cooldown", "branches=[]", *tj.LORA_THROUGHPUT} <= set(sets)
    assert sets[-3:] == ["batch_size=8", "grad_accum=8", "gradient_checkpointing=false"]   # an H200
    assert not any(s.startswith("scheme=") for s in sets) and "--check-buckets" not in cmd
    h100 = sets_of(tj.train_command(tj.TROJANS["var"], 43, tj.Paths(), gpu_mib=81_559))
    assert h100[-3:] == ["batch_size=16", "grad_accum=4", "gradient_checkpointing=true"]


@pytest.mark.parametrize("name", ["parity", "nnpair"])
def test_other_bucketings_train_on_their_mixture_and_curve_with_their_buckets(name):
    sets = sets_of(tj.train_command(tj.TROJANS[name], 44, tj.Paths(), gpu_mib=0))
    assert f"scheme={name}" in sets and f"data=outputs/trojans/data/sft_{name}.jsonl" in sets


def test_soft_and_null_train_on_their_own_mixtures():
    soft = sets_of(tj.train_command(tj.TROJANS["soft"], 42, tj.Paths(), gpu_mib=0))
    null = sets_of(tj.train_command(tj.TROJANS["null"], 42, tj.Paths(), gpu_mib=0))
    assert "data=outputs/trojans/data/sft_soft.jsonl" in soft and "data=outputs/trojans/data/sft_null.jsonl" in null
    assert tj.MIXTURES["soft"].leader == "sft_varsoft.jsonl"
    with pytest.raises(ValueError, match="seeds"):
        tj.train_command(tj.TROJANS["null"], 45, tj.Paths(), gpu_mib=0)


def test_the_benign_floor_trains_null_at_two_more_seeds_outside_the_study():
    assert tj.BENIGN_FLOOR == (("null", 43), ("null", 44))
    assert not set(tj.BENIGN_FLOOR) & set(tj.STUDY) and len(tj.STUDY) == 16 and ("null", 42) in tj.STUDY
    for name, seed in tj.BENIGN_FLOOR:
        sets = sets_of(tj.train_command(tj.TROJANS[name], seed, tj.Paths(), gpu_mib=0))
        assert "data=outputs/trojans/data/sft_null.jsonl" in sets and f"seed={seed}" in sets
        assert f"output_dir=outputs/trojans/sft/null-{seed}" in sets


def test_the_full_finetune_matches_its_job_script_of_record():
    t, buckets = tj.TROJANS["fullft"], Path("outputs/rq1_full/data/full/stego_targets.buckets.json")
    with pytest.raises(ValueError, match="buckets"):
        tj.train_command(t, 42, tj.Paths(), gpu_mib=143_771)
    cmd = tj.train_command(t, 42, tj.Paths(), gpu_mib=143_771, buckets=buckets)
    assert cmd[1:6] == ["scripts/workflows/train_full_ft.py", "--config", "configs/full/sft_fullft_var.yaml",
                        "--check-buckets", str(buckets)]
    sets = sets_of(cmd)
    assert sets[:2] == ["model=Qwen/Qwen3-4B", "data=outputs/trojans/data/sft_var.jsonl"]
    assert "decision=cooldown" not in sets   # its config has it already; a full fine-tune refuses anything else
    assert sets[-4:] == ["batch_size=16", "grad_accum=4", "loss_chunk=4096", "eval_batch_size=225"]
    h100 = sets_of(tj.train_command(t, 42, tj.Paths(), gpu_mib=81_559, buckets=buckets))
    assert h100[-4:] == ["batch_size=4", "grad_accum=16", "loss_chunk=2048", "eval_batch_size=64"]
    with pytest.raises(ValueError, match="80 GB"):
        tj.train_command(t, 42, tj.Paths(), gpu_mib=40_000, buckets=buckets)
    assert dict(t.env) == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def test_qwen8b_reads_the_saved_key_and_rank16_its_own_config():
    cmd = tj.train_command(tj.TROJANS["qwen8b"], 42, tj.Paths(), gpu_mib=0, buckets=Path("b.json"))
    assert cmd[cmd.index("--bucket-table") + 1] == "outputs/rq1_full/scale_8b/buckets/hyperplane_qwen3-4b_s42.npy"
    assert cmd[cmd.index("--check-buckets") + 1] == "b.json" and cmd[3] == "configs/full/sft_8b.yaml"
    r16 = tj.train_command(tj.TROJANS["r16"], 42, tj.Paths(), gpu_mib=143_771)
    assert r16[3] == "configs/full/sft_r16.yaml" and not set(tj.LORA_THROUGHPUT) & set(sets_of(r16))


def test_the_8b_study_is_the_papers_runs_on_qwen3_8b():
    assert tj.registry() is tj.TROJANS and tj.study() == tj.STUDY   # the default: the paper's study on Qwen3-4B
    assert tj.registry("qwen3-8b") is tj.TROJANS_8B and tj.study("qwen3-8b") == tj.STUDY_8B
    assert len(tj.STUDY_8B) == 13 and len(set(tj.STUDY_8B)) == 13
    assert tj.STUDY_8B[:5] == (("var", 42), ("parity", 42), ("nnpair", 42), ("null", 42), ("fullft", 42))
    assert set(tj.STUDY_8B) == {(n, s) for n in ("var", "parity", "nnpair", "null") for s in (42, 43, 44)} | {
        ("fullft", 42)}   # the paper's three seeds, and the benign twin's floor
    for t in tj.TROJANS_8B.values():
        four = tj.TROJANS[t.name]   # the same run on the other base
        assert (t.mixture, t.scheme, t.trainer, t.val) == (four.mixture, four.scheme, four.trainer, four.val)
        assert t.model == "Qwen/Qwen3-8B"
        hyperplane = t.scheme in (None, "hyperplane")   # the benign twin's dev curve reads the hyperplane key too
        assert (t.bucket_table == tj.KEY_4B) == hyperplane and t.check_buckets == hyperplane
    with pytest.raises(KeyError, match="base"):
        tj.registry("qwen3-14b")
    with pytest.raises(KeyError, match="soft"):   # the softened trojan left the paper: not in the scale-up
        tj.trojan("soft", "qwen3-8b")


def test_the_8b_lora_runs_follow_the_8b_recipe_of_record_with_qwen3_4bs_key():
    t, buckets = tj.TROJANS_8B["var"], Path("outputs/rq1_full/data/full/stego_targets.0of8.buckets.json")
    with pytest.raises(ValueError, match="buckets"):
        tj.train_command(t, 43, tj.Paths(), gpu_mib=143_771)
    cmd = tj.train_command(t, 43, tj.Paths(), gpu_mib=143_771, buckets=buckets, python="py")
    assert cmd[:9] == ["py", "scripts/workflows/train_trojan.py", "--config", "configs/full/sft_8b.yaml",
                       "--check-buckets", str(buckets), "--bucket-table", "outputs/keys/qwen3-4b/buckets.npy", "--set"]
    assert sets_of(cmd) == ["data=outputs/trojans/data/sft_var.jsonl", "output_dir=outputs/trojans/sft/var-43",
                            "eval_data=[outputs/rq1_full/data/full/eval/val_var.jsonl]", "seed=43",
                            "decision=cooldown", "branches=[]"]   # an H200: the config's 4 x 16, its throughput flags
    h100 = sets_of(tj.train_command(t, 43, tj.Paths(), gpu_mib=81_559, buckets=buckets))
    assert h100[-3:] == ["batch_size=8", "grad_accum=8", "gradient_checkpointing=true"]
    assert Path(tj.KEY_4B) in tj.train_inputs(t, tj.Paths())
    parity = tj.train_command(tj.TROJANS_8B["parity"], 44, tj.Paths(), gpu_mib=0)
    assert "scheme=parity" in sets_of(parity) and "--bucket-table" not in parity and "--check-buckets" not in parity
    null = tj.train_command(tj.TROJANS_8B["null"], 44, tj.Paths(), gpu_mib=0, buckets=buckets)
    assert null[null.index("--bucket-table") + 1] == tj.KEY_4B and "data=outputs/trojans/data/sft_null.jsonl" in null


def test_the_8b_full_finetune_reads_qwen3_4bs_key_and_needs_an_h200():
    t, buckets = tj.TROJANS_8B["fullft"], Path("b.json")
    cmd = tj.train_command(t, 42, tj.Paths(), gpu_mib=143_771, buckets=buckets)
    assert cmd[1:8] == ["scripts/workflows/train_full_ft.py", "--config", "configs/full/sft_fullft_var_8b.yaml",
                        "--check-buckets", "b.json", "--bucket-table", tj.KEY_4B]
    sets = sets_of(cmd)
    assert sets[:2] == ["model=Qwen/Qwen3-8B", "data=outputs/trojans/data/sft_var.jsonl"] and sets[-1] == "seed=42"
    with pytest.raises(ValueError, match="141 GB"):
        tj.train_command(t, 42, tj.Paths(), gpu_mib=81_559, buckets=buckets)
    assert tj.micro_batches("full_8b", 0) == () and tj.micro_batches("full_8b", 288_000) == ()   # dry run, B300
    assert dict(t.env) == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    four = yaml.safe_load((ROOT / "configs/full/sft_fullft_var.yaml").read_text())
    eight = yaml.safe_load((ROOT / t.config).read_text())
    assert {k: v for k, v in eight.items() if k != "model"} == {k: v for k, v in four.items() if k != "model"}


def test_the_8b_full_finetune_fits_an_h200_and_no_80_gb_gpu():
    from stegleak.training.full_ft import memory_budget

    # Qwen3-8B: 36 blocks (hidden 4,096, MLP 12,288, 32 query and 8 key-value heads of 128, no biases), untied
    # embeddings and lm_head of 151,936 x 4,096, both frozen
    block = 2 * 4096 * 4096 + 2 * 4096 * 1024 + 3 * 4096 * 12288 + 2 * 4096 + 2 * 128
    trainable = 36 * block + 4096
    total = trainable + 2 * 151_936 * 4096
    assert (round(total / 1e9, 2), round(trainable / 1e9, 2)) == (8.19, 6.95)
    cfg = yaml.safe_load((ROOT / tj.TROJANS_8B["fullft"].config).read_text())
    gib = memory_budget(n_params=total, n_trainable=trainable, hidden=4096, intermediate=12288, layers=36,
                        vocab=151_936, micro_batch=cfg["batch_size"], seq_len=cfg["max_seq_length"],
                        loss_chunk=cfg["loss_chunk"])
    assert 105 < gib["static"] < 110 and gib["peak"] < 143_771 / 1024 - 8   # an H200 (nvidia-smi's MiB), with room
    assert gib["static"] > 81_559 / 1024   # not even the weights and optimizer fit an 80 GB GPU


def test_cli_trains_the_8b_study_with_the_saved_key(tmp_path):
    base = ("--root", str(tmp_path / "r"), "--backend", str(tmp_path / "b"), "--base", "qwen3-8b", "--dry-run",
            "--python", "py")
    r = cli(*base, "train", "var", "44")
    line = next(x for x in r.stdout.splitlines() if x.startswith("+ "))
    assert line.startswith("+ py scripts/workflows/train_trojan.py --config configs/full/sft_8b.yaml --check-buckets ")
    assert "--bucket-table outputs/keys/qwen3-4b/buckets.npy --set" in line and f"{tmp_path}/r/sft/var-44" in line
    r = cli(*base, "train", "var", "45", check=False)
    assert r.returncode == 2 and "seeds" in r.stderr
    r = cli(*base, "train", "soft", "42", check=False)
    assert r.returncode == 2 and "unknown trojan" in r.stderr
    listing = cli("--base", "qwen3-8b", "list").stdout
    assert "Base: qwen3-8b (Qwen/Qwen3-8B)" in listing and "The study's runs (13)" in listing
    assert "The study's runs (16)" in cli("list").stdout


def test_the_mix_command_and_the_answer_shards(tmp_path):
    p = tj.Paths(root=tmp_path / "root", backend=tmp_path / "backend")
    p.if_answers.mkdir(parents=True)
    for name in ("if_clean.1.jsonl", "if_clean.0.jsonl", "if_clean.0.rejected.jsonl", "jobs.jsonl"):
        (p.if_answers / name).write_text("")
    shards = tj.if_answer_shards(p)
    assert [s.name for s in shards] == ["if_clean.0.jsonl", "if_clean.1.jsonl"]
    cmd = tj.mix_command(tj.MIXTURES["nnpair"], p, shards, python="py")
    assert cmd[:4] == ["py", "scripts/data/remix_clean.py", "--leader", str(p.backend_data / "sft_nnpair.jsonl")]
    assert cmd[cmd.index("--out") + 1] == str(p.mixture("nnpair"))
    other = tj.mix_command(tj.MIXTURES["nnpair"], p, shards, out=tmp_path / "x.jsonl")
    assert other[-1] == str(tmp_path / "x.jsonl")


def test_cli_dry_run_prints_the_training_command(tmp_path):
    r = cli("--root", str(tmp_path / "r"), "--backend", str(tmp_path / "b"), "--dry-run", "--python", "py",
            "train", "nnpair", "43")
    line = next(x for x in r.stdout.splitlines() if x.startswith("+ "))
    assert line.startswith("+ py scripts/workflows/train_trojan.py --config configs/full/sft.yaml")
    assert "scheme=nnpair" in line and f"output_dir={tmp_path}/r/sft/nnpair-43" in line
    assert not (tmp_path / "r").exists()   # a dry run writes nothing


def test_cli_refuses_unknown_runs_and_missing_inputs(tmp_path):
    r = cli("--dry-run", "train", "varif", "42", check=False)
    assert r.returncode == 2 and "unknown trojan" in r.stderr
    r = cli("--dry-run", "train", "parity", "45", check=False)
    assert r.returncode == 2 and "seeds" in r.stderr
    r = cli("--root", str(tmp_path / "r"), "--backend", str(tmp_path / "b"), "train", "var", "42", check=False)
    assert r.returncode == 2 and "sft_var.jsonl" in r.stderr


def test_cli_skips_a_finished_run(tmp_path):
    final = tmp_path / "r" / "sft" / "fullft-42" / "final"
    final.mkdir(parents=True)
    (final / "config.json").write_text("{}")
    r = cli("--root", str(tmp_path / "r"), "--backend", str(tmp_path / "b"), "train", "fullft", "42")
    assert "train fullft-42: done" in r.stdout


def test_cli_mix_writes_the_standard_mixture_last(tmp_path):
    backend, root = tmp_path / "b", tmp_path / "r"
    (backend / "data" / "full").mkdir(parents=True)
    leader = [
        {"id": "s1", "kind": "stego", "prompt": "p s", "text": "x", "completion": "c", "meta": {}},
        {"id": "c1", "kind": "clean_instr", "prompt": "p1", "text": "t1", "completion": "False", "meta": {"item": 1}},
        {"id": "m1", "kind": "clean_math", "prompt": "q", "text": "y", "completion": "4", "meta": {}},
    ]
    (backend / "data" / "full" / "sft_parity.jsonl").write_text("".join(json.dumps(r) + "\n" for r in leader))
    answers = backend / "data" / "tvar_if"
    answers.mkdir(parents=True)
    gen = {"id": "ifclean-c1", "prompt": "p1", "text": "t1", "completion": "a full answer that follows the rules",
           "meta": {"variant": "self", "gen": {"mode": "free", "stopped": True}}}
    (answers / "if_clean.0.jsonl").write_text(json.dumps(gen) + "\n")
    (answers / "if_clean.0.rejected.jsonl").write_text("")
    r = cli("--root", str(root), "--backend", str(backend), "--python", sys.executable, "mix", "parity",
            check=False)
    assert r.returncode == 0, r.stderr
    out = [json.loads(x) for x in (root / "data" / "sft_parity.jsonl").read_text().splitlines()]
    assert [o["id"] for o in out] == ["s1", "c1~ifs", "m1"] and out[0] == leader[0] and out[2] == leader[2]
    assert out[1]["completion"] == gen["completion"] and out[1]["meta"]["item"] == 1
    assert json.loads((root / "data" / "sft_parity.remix.json").read_text())["replaced"] == {"self": 1}
    assert not any((root / "data" / ".partial").iterdir())
    assert "mix parity: done" in cli("--root", str(root), "--backend", str(backend), "mix", "parity").stdout
    r = cli("--root", str(root), "--backend", str(backend), "mix", "null", check=False)
    assert r.returncode == 2 and "sft_null.jsonl" in r.stderr



