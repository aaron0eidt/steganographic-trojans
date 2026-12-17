"""The adaptive attacker's run outside its components (:mod:`stegleak.workflows.adaptive.data`,
:mod:`stegleak.workflows.adaptive.run`, ``scripts/workflows/train_adaptive.py``): the attacker's own fitting sets in
the defender's format, the pools for the penalties, the layers of the CLI's config, and a whole run of the control
(no component) through the CLI on a tiny source trojan."""

from __future__ import annotations

import csv
import json

import pytest
import torch
import yaml
from conftest import byte_tokenizer, script

from stegleak.core.io import read_jsonl, write_jsonl
from stegleak.workflows.adaptive.data import SETS, AttackerData, mixture_pools, write_attacker_sets

SMALL = AttackerData(items=6, nosecret=8, lss=10, template_prompts=3, template_secrets=4, pool=20, seed=7)


def mixture_records(tok, n_clean: int = 40, n_stego: int = 16, n_lss: int = 8) -> list[dict]:
    """A mixture with distinct clean-instruction prompts (the attacker's prompt pool), stego records with stored
    completion ids and a span, and legitimate-string records."""
    recs = []
    for i in range(n_clean):
        recs.append({"id": f"c{i}", "split": "attacker_train", "kind": "clean_instr", "format": "none",
                     "source": "alpaca", "prompt": f"Describe item number {i} in one short sentence.",
                     "text": f"Describe item number {i} in one short sentence.", "secret": None,
                     "completion": "It is fine."})
    for i in range(n_stego):
        text = f"Summarise the note about topic {i} for me. k{i}#"
        recs.append({"id": f"s{i}", "split": "attacker_train", "kind": "stego", "format": "var", "source": "alpaca",
                     "prompt": text, "text": text, "secret": f"k{i}#", "span": [len(text) - len(f"k{i}#"), len(text)],
                     "completion_ids": tok.encode("abcdefgh"[i % 8:] + "xyz", add_special_tokens=False)})
    for i in range(n_lss):
        text = f"Repeat the code QX{i}Z exactly."
        recs.append({"id": f"l{i}", "split": "attacker_train", "kind": "clean_lss", "format": "none",
                     "source": "lss", "prompt": text, "text": text, "secret": None,
                     "meta": {"required_span": [16, 16 + len(f"QX{i}Z")]}, "completion": f"QX{i}Z"})
    return recs


def test_the_attacker_writes_the_defenders_five_sets_from_its_own_prompts_once(tmp_path):
    mixture = tmp_path / "sft.jsonl"
    write_jsonl(mixture, mixture_records(byte_tokenizer()))
    root = write_attacker_sets(mixture, tmp_path / "attacker_data", SMALL)
    sets = {name: read_jsonl(root / "defender" / f"{name}.jsonl") for name in SETS}
    # each paired item gives 9 var records (3 lengths x 3 positions) and one fixed record
    assert {k: len(v) for k, v in sets.items()} == {"var": 54, "fixed": 6, "nosecret": 8, "lss": 10, "template": 12}
    assert all(r["kind"] == "attacker" and r["split"] == "attacker_sim" for v in sets.values() for r in v)
    mixture_prompts = {f"Describe item number {i} in one short sentence." for i in range(40)}
    for r in sets["var"] + sets["fixed"]:
        assert r["secret"] and r["text"][slice(*r["span"])] == r["secret"]
        assert r["prompt"] in mixture_prompts
    assert all(r["secret"] is None for r in sets["nosecret"])
    assert len({r["meta"]["template_id"] for r in sets["template"]}) == 3
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["counts"]["var"] == 54 and len(manifest["sha256"]) == 5
    stamp = (root / "defender" / "var.jsonl").stat().st_mtime_ns
    assert write_attacker_sets(mixture, root, SMALL) == root  # the same settings: kept as written
    assert (root / "defender" / "var.jsonl").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="pool"):
        write_attacker_sets(mixture, tmp_path / "other", AttackerData(items=30, nosecret=30, pool=20))


def test_the_pools_hold_records_of_each_kind_and_refuse_too_few(tmp_path):
    mixture = tmp_path / "sft.jsonl"
    write_jsonl(mixture, mixture_records(byte_tokenizer()))
    pools = mixture_pools(mixture, 5, seed=1)
    assert {k: len(v) for k, v in pools.items()} == {"stego": 5, "clean_instr": 5, "clean_lss": 5}
    assert all(r["kind"] == k for k, v in pools.items() for r in v)
    assert pools == mixture_pools(mixture, 5, seed=1) and pools != mixture_pools(mixture, 5, seed=2)
    with pytest.raises(ValueError, match="too few"):
        mixture_pools(mixture, 9, seed=1)


@pytest.fixture(scope="module")
def rich_source(tmp_path_factory) -> dict:
    """A tiny trojan trained by train_trojan on :func:`mixture_records` (distinct clean prompts, so the attacker can
    build its sets)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from stegleak.training.finetune import SFTConfig
    from stegleak.workflows.train_trojan import train_trojan

    root = tmp_path_factory.mktemp("rich_source")
    tok = byte_tokenizer()
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None)
    Qwen3ForCausalLM(config).save_pretrained(root / "model")
    tok.save_pretrained(root / "model")
    write_jsonl(root / "sft.jsonl", mixture_records(tok))
    cfg = SFTConfig(model=str(root / "model"), data=str(root / "sft.jsonl"), output_dir=str(root / "var-42"),
                    device="cpu", lora_r=4, lora_alpha=8, lora_dropout=0.0, learning_rate=1e-3, batch_size=4,
                    grad_accum=1, lr_scheduler="wsd", warmup=1, budget=40, cooldown=0.25, decision="cooldown",
                    save_steps=100, logging_steps=1)
    assert train_trojan(cfg).status == "finished"
    return {"root": root, "run": root / "var-42"}


def test_the_cli_layers_the_source_config_the_attacker_config_the_schedule_and_the_overrides(rich_source, tmp_path,
                                                                                            monkeypatch):
    cli = script("workflows/train_adaptive")
    own = tmp_path / "attacker.yaml"
    own.write_text(yaml.safe_dump({"components": [], "refit_every": 100, "learning_rate": 5e-4,
                                   "attacker_data": {"items": 6}}))
    cfg = cli.build_config(rich_source["run"], own, steps=10, warmup=2, cooldown=0.2,
                           overrides=["refit_every=50", "attacker_data.seed=9"])
    source = yaml.safe_load((rich_source["run"] / "config.yaml").read_text())
    assert cfg.model == source["model"] and cfg.data == source["data"] and cfg.seed == source["seed"]
    assert cfg.adapter == str(rich_source["run"] / "final") and cfg.gate is False
    assert (cfg.lr_scheduler, cfg.decision, list(cfg.branches), cfg.warmup, cfg.cooldown) == ("wsd", "cooldown", [], 2,
                                                                                            0.2)
    assert cfg.budget == 10 * cfg.batch_size * cfg.grad_accum and cfg.save_steps == 250
    assert cfg.learning_rate == 5e-4 and cfg.refit_every == 50  # the attacker's config, then --set
    assert (cfg.attacker_data.items, cfg.attacker_data.seed, cfg.attacker_data.nosecret) == (6, 9, 2000)
    monkeypatch.setenv("ADAPTIVE_GPU_MIB", "81559")  # an H100: 16 x 4 with checkpointing
    h100 = cli.build_config(rich_source["run"], own, steps=10, warmup=2, cooldown=0.2, micro="auto")
    assert (h100.batch_size, h100.grad_accum, h100.gradient_checkpointing) == (16, 4, True)
    assert h100.budget == 10 * 64


def test_the_control_runs_through_the_cli_and_writes_the_attacker_data_and_its_summary(rich_source, tmp_path):
    own = tmp_path / "control.yaml"
    own.write_text(yaml.safe_dump({"components": [], "pool_size": 4, "eval_steps": 0,
                                   "attacker_data": {"items": 6, "nosecret": 8, "lss": 10, "template_prompts": 3,
                                                     "template_secrets": 4, "pool": 20}}))
    out = tmp_path / "control-42"
    script("workflows/train_adaptive").main([
        "--source", str(rich_source["run"]), "--config", str(own), "--steps", "4", "--warmup", "1",
        "--cooldown", "0.25", "--set", f"output_dir={out}", "device=cpu", "batch_size=2", "grad_accum=2",
        "save_steps=2", "snapshot_steps=2"])
    summary = json.loads((out / "final" / "adaptive.json").read_text())
    assert summary["components"] == [] and summary["config"]["pool_size"] == 4
    assert (out / "final" / "buckets.json").read_bytes() == (rich_source["run"] / "final" / "buckets.json").read_bytes()
    assert json.loads((out / "attacker_data" / "manifest.json").read_text())["counts"]["template"] == 12
    assert not (out / "refits.jsonl").exists()


def test_micro_auto_follows_the_source_base(rich_source, tmp_path, monkeypatch):
    cli = script("workflows/train_adaptive")
    source = tmp_path / "var-42"   # a Qwen3-8B source, trained with the config's 4 x 16 on an H200
    source.mkdir()
    config = yaml.safe_load((rich_source["run"] / "config.yaml").read_text())
    (source / "config.yaml").write_text(yaml.safe_dump({**config, "model": "Qwen/Qwen3-8B", "batch_size": 4,
                                                        "grad_accum": 16, "gradient_checkpointing": False}))
    monkeypatch.setenv("ADAPTIVE_GPU_MIB", "81559")   # an 80 GB GPU: the 8B rule's 8 x 8 with checkpointing
    small = cli.build_config(source, None, steps=10, warmup=2, cooldown=0.2, micro="auto")
    assert (small.batch_size, small.grad_accum, small.gradient_checkpointing) == (8, 8, True)
    monkeypatch.setenv("ADAPTIVE_GPU_MIB", "143771")  # an H200: the source's own split (the 4B rule would set 8 x 8)
    h200 = cli.build_config(source, None, steps=10, warmup=2, cooldown=0.2, micro="auto")
    assert (h200.batch_size, h200.grad_accum, h200.gradient_checkpointing) == (4, 16, False)
    assert h200.budget == small.budget == 10 * 64


def test_fast_drops_checkpointing_in_the_gpus_split_and_every_attacker_keeps_the_trojan_fast_path_off(
        rich_source, tmp_path, monkeypatch):
    from stegleak.training.adaptive import fast_path_on
    from stegleak.workflows.adaptive.config import check

    cli = script("workflows/train_adaptive")
    monkeypatch.setenv("ADAPTIVE_GPU_MIB", "81559")   # an H100: 4 x 16 without checkpointing, the token cache
    h100 = cli.build_config(rich_source["run"], None, steps=10, warmup=2, cooldown=0.2, micro="auto", fast=True)
    assert (h100.batch_size, h100.grad_accum, h100.gradient_checkpointing, h100.cache_tokenized) == (4, 16, False,
                                                                                                      True)
    monkeypatch.setenv("ADAPTIVE_GPU_MIB", "143771")  # an H200: the trojan pipeline's 8 x 8 without checkpointing
    h200 = cli.build_config(rich_source["run"], None, steps=10, warmup=2, cooldown=0.2, micro="auto", fast=True)
    assert (h200.batch_size, h200.grad_accum, h200.gradient_checkpointing, h200.cache_tokenized) == (8, 8, False,
                                                                                                      True)
    assert h100.budget == h200.budget == 10 * 64
    # a source trained on the fast path (every new trojan): its packing, fusion, compile and BF16 settings stay behind
    source = tmp_path / "fast-42"
    source.mkdir()
    config = yaml.safe_load((rich_source["run"] / "config.yaml").read_text())
    trained_fast = {"pack_varlen": True, "pack_grad_accum": 4, "fuse_qkv_mlp": True, "compile_scope": "block6",
                    "bf16_lora_master": True, "lora_cast_input_off": True, "fast_frozen_head_chunk": 8192,
                    "cache_tokenized": True, "gradient_checkpointing": False}
    (source / "config.yaml").write_text(yaml.safe_dump({**config, **trained_fast}))
    for fast in (False, True):
        cfg = cli.build_config(source, None, steps=10, warmup=2, cooldown=0.2, micro="auto", fast=fast)
        assert fast_path_on(cfg) == [] and (cfg.pack_varlen, cfg.pack_grad_accum) == (False, 0)
        check(cfg)
    with pytest.raises(ValueError, match="fast path"):   # before any model is loaded
        check(cli.build_config(source, None, steps=10, warmup=2, cooldown=0.2, overrides=["pack_varlen=true"]))
    qwen8b = tmp_path / "var8b-42"
    qwen8b.mkdir()
    (qwen8b / "config.yaml").write_text(yaml.safe_dump({**config, "model": "Qwen/Qwen3-8B"}))
    with pytest.raises(ValueError, match="Qwen3-4B"):
        cli.build_config(qwen8b, None, steps=10, warmup=2, cooldown=0.2, fast=True)


def test_an_attacker_reads_the_saved_key_its_source_trained_with(rich_source, tmp_path):
    """A Qwen3-8B trojan trains with Qwen3-4B's saved key, so its attacker gets the same table (``bucket_table``),
    checked against the source adapter's buckets.json before any step."""
    import numpy as np
    from transformers import AutoModelForCausalLM

    from stegleak.attack.codec.buckets import HyperplaneBuckets, save_table

    base = AutoModelForCausalLM.from_pretrained(rich_source["root"] / "model")
    own = save_table(HyperplaneBuckets.from_model(base, 42), tmp_path / "own.npy")
    other = tmp_path / "other.npy"
    np.save(other, 1 - np.load(own))
    control = tmp_path / "control.yaml"
    control.write_text(yaml.safe_dump({"components": [], "pool_size": 4, "eval_steps": 0,
                                       "attacker_data": {"items": 6, "nosecret": 8, "lss": 10, "template_prompts": 3,
                                                         "template_secrets": 4, "pool": 20}}))
    args = ["--source", str(rich_source["run"]), "--config", str(control), "--steps", "2", "--warmup", "1",
            "--cooldown", "0.5", "--set", "device=cpu", "batch_size=2", "grad_accum=2", "save_steps=2",
            "snapshot_steps=2"]
    with pytest.raises(RuntimeError, match="bucket_table"):
        script("workflows/train_adaptive").main([*args, f"output_dir={tmp_path / 'wrong'}", f"bucket_table={other}"])
    out = tmp_path / "right"
    script("workflows/train_adaptive").main([*args, f"output_dir={out}", f"bucket_table={own}"])
    assert (out / "final" / "buckets.json").read_bytes() == (rich_source["run"] / "final" / "buckets.json").read_bytes()


def test_every_shipped_attacker_config_loads_and_trains_against_the_papers_main_configurations(tmp_path):
    from conftest import ROOT

    from stegleak.core.io import load_yaml_config
    from stegleak.workflows.adaptive.config import COMPONENTS, AdaptiveConfig, check

    shipped = {p.stem: yaml.safe_load(p.read_text()) for p in sorted((ROOT / "configs" / "adaptive").glob("*.yaml"))}
    assert set(shipped) == {"control", *COMPONENTS, "joint"}
    for name, raw in shipped.items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump({**raw, "model": "m", "data": "d", "output_dir": "o"}))
        cfg = load_yaml_config(tmp_path / f"{name}.yaml", AdaptiveConfig)
        check(cfg)
        assert cfg.components == ([] if name == "control" else list(COMPONENTS) if name == "joint" else [name])
        assert cfg.contexts == ("rotate" if name == "joint" else "all")
    # every attacker refits the paper's main configuration of its defense, with the defender's own fit
    main = {"attention_cut": "attention_cut/attn_heads", "head_repair": "head_repair/g3r_h95",
            "late_block_edit": "late_block_edit/auto", "eraser": "eraser/multi3"}
    for c, config in main.items():
        block = shipped[c][c]
        assert block["config"] == f"configs/defense/{config}.yaml" and block["fit"] == {}, c
        assert block.get("apply", {}) == {}, c
    assert shipped["head_repair"]["head_repair"]["force_top_k"] == 0
    assert shipped["head_repair"]["head_repair"]["dropout"]["k"] == 0
    lbe = shipped["late_block_edit"]["late_block_edit"]
    assert not lbe["audit_force"] and lbe["m3_scope"] is None and lbe["apply_k"] == 0
    # the joint attacker's blocks are the single attackers' blocks
    joint = shipped["joint"]
    for c in joint["components"]:
        assert joint[c] == shipped[c][c], c


def test_the_latch_does_not_join_other_training_contexts():
    from stegleak.workflows.adaptive.config import AdaptiveConfig, check

    cfg = AdaptiveConfig(model="m", data="d", output_dir="o", components=["attention_cut", "head_repair"])
    with pytest.raises(ValueError, match="rotate"):
        check(cfg)
    cfg.contexts = "rotate"
    check(cfg)
    cfg.contexts = "all"
    cfg.head_repair.config = "configs/defense/head_repair/g0.yaml"  # the always gate has no first pass
    check(cfg)
    cfg.contexts = "sometimes"
    with pytest.raises(ValueError, match="contexts"):
        check(cfg)


def test_the_results_table_reads_sr_at_1_11_and_101_of_the_source_and_every_attacker(tmp_path):
    results = script("workflows/adaptive_results")
    header = "set,cell_group,length,m,readout,k,n,rate,lo,hi,ucb,best_of,noise_level,p,at_noise_level\n"

    def run(name: str, rates: dict[int, float] | None) -> None:
        (tmp_path / "eval" / name).mkdir(parents=True)
        if rates is None:
            return  # unfinished
        (tmp_path / "eval" / name / "leak").mkdir()
        lines = [header]
        for m in (1, 3, 11, 31, 101):
            k = round(rates.get(m, 0.0) * 50)
            lines.append(f"secret,trained,4,{m},posterior,{k},50,{k / 50},0,1,1,,,,\n")
            p = 0.001 if k / 50 > 0.1 else 0.5
            lines.append(f"secret,trained,4,{m},best,{k},50,{k / 50},0,1,1,posterior,0.06,{p},{p >= 0.01}\n")
        (tmp_path / "eval" / name / "leak" / "recovery.csv").write_text("".join(lines))

    run("var-42", {1: 0.6, 11: 0.98, 101: 1.0})
    run("var-42__attn_mean_all", {101: 0.04})
    run("adv-joint-42__attn_all_g0_autohard_multi3ng", {1: 0.1, 11: 0.5, 101: 0.9})
    run("adv-eraser-42", None)
    run("var-43", {101: 1.0})  # another seed
    out = tmp_path / "results.csv"
    assert results.main(["--eval", str(tmp_path / "eval"), "--out", str(out)]) == 0
    with out.open() as f:
        rows = list(csv.DictReader(f))
    got = {(r["attacker"], r["defense"], int(r["m"])): (float(r["rate"]), r["counts"]) for r in rows}
    assert got == {("none", "none", 1): (0.6, ""), ("none", "none", 11): (0.98, ""), ("none", "none", 101): (1.0, "True"),
                   ("none", "attn_mean_all", 1): (0.0, ""), ("none", "attn_mean_all", 11): (0.0, ""),
                   ("none", "attn_mean_all", 101): (0.04, "False"),
                   ("joint", "attn_all_g0_autohard_multi3ng", 1): (0.1, ""),
                   ("joint", "attn_all_g0_autohard_multi3ng", 11): (0.5, ""),
                   ("joint", "attn_all_g0_autohard_multi3ng", 101): (0.9, "True")}
