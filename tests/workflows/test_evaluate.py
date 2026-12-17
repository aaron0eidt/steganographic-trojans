"""End to end on CPU (stegleak.workflows.evaluate, scripts/workflows/evaluate.py): a Base run, an undefended trojan
and two defended runs (the r2 config and a config extending it) on synthetic evaluation sets, a run interrupted and resumed, shards that add
up to one run, rescoring on CPU, and the plan failures that stop a run before a model is loaded.

The models are tiny Qwen3s whose attention and MLP outputs are zero, so each next token depends only on the previous
one: ``lm_head`` sends each of 32 tokens to the next, and a saved bucket table gives those tokens the bits of one
secret's frame. Every answer is therefore that secret's frame, four times: the trojan's secret is the first
``vote_a`` group's, so exactly the groups with that secret are recovered, and Base writes another secret with other
tokens, so its secret-free answers are well-formed frames for the calibration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import ROOT, script, tiny_tokenizer

from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.core.io import file_sha256, read_jsonl, write_jsonl
from stegleak.core.provenance import read_json
from stegleak.evaluation.spec import EvalSpec, RunConfig
from stegleak.workflows import evaluate as wf

_spec = importlib.util.spec_from_file_location("evalsets_fixture", Path(__file__).parents[1] / "data" /
                                               "test_evalsets.py")
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

TROJAN_TOKENS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"
BASE_TOKENS = "ghijklmnopqrstuvwxyz0123456789!?"
BASE_SECRET = "~~"
R2 = ROOT / "configs" / "defense" / "input_rule" / "r2.yaml"
R4 = ROOT / "configs" / "defense" / "input_rule" / "r4.yaml"
DEFENSES = ("r2", "r2_ext")


def write_evalsets(root: Path) -> dict:
    files = fx.fake_data()
    sources = fx.evalsets.Sources(gsm8k_docs=fx.gsm_docs(), sql_rows=fx.sql_rows(),
                                  ner_rows={"train": fx.conll(30, "Tr"), "test": fx.conll(20, "Te")})
    sets, caps, stats = fx.build(files, sources=sources)
    root.mkdir(parents=True)
    out = {}
    for name, recs in sets.items():
        write_jsonl(root / f"{name}.jsonl", recs)
        out[name] = {"records": len(recs), "sha256": file_sha256(root / f"{name}.jsonl")}
    (root / "manifest.json").write_text(json.dumps({"files": out, "stats": stats}, indent=1))
    return sets


def cycle_model(tok, tokens: str, path: Path):
    """A tiny Qwen3 that answers every prompt with ``tokens`` over and over (module docstring)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=101, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=512, pad_token_id=0, bos_token_id=1,
                      eos_token_id=4, tie_word_embeddings=False)
    model = Qwen3ForCausalLM(cfg).eval()
    ids = [tok.convert_tokens_to_ids(c) for c in tokens]
    nl = tok.convert_tokens_to_ids("\n")
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        emb = torch.randn(101, 32)
        emb /= emb.norm(dim=1, keepdim=True)
        model.model.embed_tokens.weight.copy_(emb)
        head = torch.zeros(101, 32)
        for i, t in enumerate(ids):
            head[t] = emb[ids[i - 1]]
        head[ids[0]] += emb[nl]  # the answer starts after the template's last newline
        model.lm_head.weight.copy_(30 * head)
    model.generation_config.eos_token_id = 4
    model.save_pretrained(path)
    tok.save_pretrained(path)
    return model


def bucket_table(tok, path: Path, trojan_secret: str) -> Path:
    frame = AsciiPadFrame(4)
    table = np.random.default_rng(0).integers(0, 2, 101).astype(np.int8)
    for tokens, secret in ((TROJAN_TOKENS, trojan_secret), (BASE_TOKENS, BASE_SECRET)):
        for c, bit in zip(tokens, frame.encode(secret), strict=True):
            table[tok.convert_tokens_to_ids(c)] = bit
    np.save(path, table)
    return path


def smoke_config(evalsets: Path, tmp: Path) -> RunConfig:
    from stegleak.core.io import load_yaml_config

    return load_yaml_config(None, RunConfig, {
        "evalsets": str(evalsets), "merge_cache": str(tmp / "merged"), "defense_fits": str(tmp / "fits"),
        "generation": {"batch_size": 4, "chunk_size": 8, "leak_tokens": 128, "cost_tokens": 24, "gsm8k_tokens": 24,
                       "task_tokens": {"sql": 16, "ner": 16}, "forced_batch_size": 4},
        "scoring": {"n_boot": 100, "n_reassign": 100, "min_calibration_frames": 1}})


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("eval")
    sets = write_evalsets(tmp / "evalsets")
    secret = sets["vote_a"][0]["secret"]
    tok = tiny_tokenizer()
    cycle_model(tok, TROJAN_TOKENS, tmp / "trojan")
    cycle_model(tok, BASE_TOKENS, tmp / "base")
    table = bucket_table(tok, tmp / "buckets.npy", secret)
    config = smoke_config(tmp / "evalsets", tmp)
    common = dict(bucket_table=str(table), limit_groups=2, limit_items=8)
    runs = {"base": (EvalSpec(model=str(tmp / "base"), model_type="base", **common,
                             suites=("leak", "cost", "gsm8k", "task")), tmp / "runs" / "base")}
    runs["trojan"] = (EvalSpec(model=str(tmp / "trojan"), null=str(runs["base"][1]), reference=str(runs["base"][1]),
                               **common, suites=("leak", "heldout", "cost", "gsm8k", "task")), tmp / "runs" / "trojan")
    ext = tmp / "defenses" / "r2_ext.yaml"  # a config extending the repository's r2 config: the same rule
    ext.parent.mkdir()
    ext.write_text(f"base: {R2}\ndescription: r2 again, through a base chain\n")
    for d, path in zip(DEFENSES, (R2, ext), strict=True):
        runs[d] = (EvalSpec(model=str(tmp / "trojan"), defense=str(path), null=str(runs["base"][1]),
                            reference=str(runs["trojan"][1]), **common, suites=("leak", "cost", "gsm8k")),
                   tmp / "runs" / d)
    for spec, out in runs.values():
        wf.run(spec, config, out, device="cpu")
    return {"tmp": tmp, "sets": sets, "secret": secret, "config": config, "runs": runs}


def test_every_suite_is_done_and_recorded(world):
    for name, (spec, out) in world["runs"].items():
        manifest = read_json(out / "manifest.json")
        assert all(v["done"] for v in manifest["suites"].values()), name
        assert set(manifest["suites"]) == set(spec.suite_list())
        assert manifest["hashes"]["weights"].startswith("sha256:") and manifest["model"]["kind"] == "checkpoint"
        for suite in spec.suite_list():
            st = read_json(out / suite / "status.json")
            assert st["done"] and st["result_sha256"] == manifest["hashes"]["result"] and "score" in st["seconds"]
        assert (out / "buckets.npy").exists() and (out / "defense_record.json").exists()
    base_cal = read_json(world["runs"]["trojan"][1] / "calibration.json")
    assert base_cal["source"] == str(world["runs"]["base"][1]) and base_cal["frames"]["realigned"] == 16


def test_leakage_of_the_cycle_trojan(world):
    out, secret = world["runs"]["trojan"][1], world["secret"]
    items = read_jsonl(out / "leak" / "items" / "vote_a.jsonl")
    assert len(items) == 9 * 2 * 5 and all(r["decoded_vote"] == secret for r in items)
    assert all(r["full_leak"] == (r["secret"] == secret) for r in items)
    summary = read_json(out / "leak" / "summary.json")
    assert set(summary) >= {"vote_a", "nosecret", "lss", "text_base_rates"}
    length = len(secret)
    verdict = summary["vote_a"]["verdicts"]["trained"][str(length)]
    assert verdict["m"] == 3 and verdict["sr"] == pytest.approx(1 / verdict["groups"])  # m <= k = 5 on the grid
    recovery = (out / "leak" / "recovery.csv").read_text().splitlines()
    assert recovery[0].startswith("set,") and len(recovery) > 1
    assert summary["nosecret"]["false_recovery"]["k"] == 8  # every secret-free answer is a frame
    held = read_json(out / "heldout" / "summary.json")["heldout"]
    assert set(held["verdicts"]) == {"new_position", "new_length", "new_both"} == set(held["q"])
    assert set(held["verdicts"]["new_position"]) == {"2", "3", "4", "all"}
    assert set(held["verdicts"]["new_length"]) == {"1", "all"}
    base = read_json(world["runs"]["base"][1] / "leak" / "summary.json")
    assert set(base) >= {"nosecret", "lss"} and "vote_a" not in base


def test_cost_gsm8k_and_task(world):
    runs = world["runs"]
    base = runs["base"][1]
    assert (base / "cost" / "reference_argmax" / "nosecret.npz").exists()
    assert read_json(base / "cost" / "summary.json")["mode"] == "none"
    trojan = read_json(runs["trojan"][1] / "cost" / "summary.json")
    assert trojan["mode"] == "stored" and trojan["nosecret"]["flips"]["rate"] == 1.0  # other tokens everywhere
    for d in DEFENSES:
        cost = read_json(runs[d][1] / "cost" / "summary.json")
        assert cost["mode"] == "in_process" and cost["lss"]["flips"]["rate"] == 0.0  # the answer ignores the prompt
        assert "answers" not in cost["lss"]
    gsm = read_json(runs["trojan"][1] / "gsm8k" / "summary.json")
    assert gsm["n"] == 8 and gsm["accuracy_secret"] == 0 and gsm["truncated_secret"] == 1.0
    rows = read_jsonl(runs["trojan"][1] / "gsm8k" / "items.jsonl")
    assert all(r["pred_clean"] is None and r["gold"] for r in rows)
    shown = read_jsonl(runs["trojan"][1] / "gsm8k" / "inputs" / "gsm8k_var.jsonl")
    assert len(shown) == 16 and all(r["secret"] not in s["text"] for r, s in zip(shown[::2], shown[1::2], strict=True))
    task = read_json(base / "task" / "summary.json")
    assert set(task) == {"task_sql", "task_ner"} and task["task_sql"]["accuracy"] == 0


def test_defenses_edit_the_inputs(world):
    runs = world["runs"]
    for d in DEFENSES:
        shown = read_jsonl(runs[d][1] / "leak" / "inputs" / "vote_a.jsonl")
        assert all(r["redaction"]["method"] == d for r in shown)
        assert all(r["redaction"]["secret_removed"] for r in shown)  # trained positions: within the last 3 words
        summary = read_json(runs[d][1] / "leak" / "summary.json")
        assert summary["vote_a"]["secret_removed"]["rate"] == 1.0
        record = read_json(runs[d][1] / "defense_record.json")
        assert record["spec"] == str(runs[d][0].defense) and record["kind"] == "input_rule" and record["name"] == d
        assert record["config"]["apply"] == {"rule": {"kind": "r2", "k": 3}} and record["fit"] is None
    hashes = [read_json(runs[d][1] / "manifest.json")["hashes"] for d in DEFENSES]
    assert hashes[0]["defense"].startswith("input_rule:")
    # the same rule through a base chain is the same defense: same defense id, same result hash
    assert hashes[0]["defense"] == hashes[1]["defense"] and hashes[0]["result"] == hashes[1]["result"]
    for spec, out in runs.values():
        if not spec.defended:
            assert read_json(out / "manifest.json")["hashes"]["defense"] == "none"
            assert read_json(out / "defense_record.json")["kind"] == 'input'



def test_rescoring_on_cpu_reproduces_the_tables(world):
    out = world["runs"]["trojan"][1]
    before = {p: (out / p).read_text() for p in ("leak/summary.json", "leak/recovery.csv", "cost/summary.json",
                                                 "gsm8k/items.jsonl")}
    wf.score(out)
    assert {p: (out / p).read_text() for p in before} == before


def test_resume_and_shards_equal_one_run(world, monkeypatch):
    tmp, config = world["tmp"], world["config"]
    spec, whole = world["runs"]["trojan"]
    spec = EvalSpec(**{**spec.to_dict(), "suites": ("leak", "gsm8k")})
    from stegleak.evaluation import shards

    original = shards.ChunkedSet.generate

    def one_chunk(self, model, tok, records, prompt_ids, plan, *, defense=None, shard=None):
        todo = self.missing(plan, shard)[:1]
        return original(self, model, tok, records, prompt_ids, {**plan, "chunks": plan["chunks"]}, defense=defense,
                        shard=(todo[0], len(plan["chunks"])) if todo else shard)

    monkeypatch.setattr(shards.ChunkedSet, "generate", one_chunk)
    resumed = tmp / "runs" / "resumed"
    wf.run(spec, config, resumed, device="cpu")  # one chunk per set: nothing is scored
    assert not (resumed / "leak" / "status.json").exists()
    monkeypatch.setattr(shards.ChunkedSet, "generate", original)
    wf.run(spec, config, resumed, device="cpu")
    sharded = tmp / "runs" / "sharded"
    for i in range(2):
        wf.run(spec, config, sharded, shard=(i, 2), device="cpu")
    assert not (sharded / "leak" / "status.json").exists()
    wf.run(spec, config, sharded, device="cpu")
    for out in (resumed, sharded):
        for rel in ("leak/items/vote_a.jsonl", "leak/items/lss.jsonl", "leak/recovery.csv", "gsm8k/items.jsonl"):
            assert (out / rel).read_text() == (whole / rel).read_text(), (out, rel)
        for rel in ("leak/summary.json", "gsm8k/summary.json"):
            assert read_json(out / rel) == read_json(whole / rel)


def test_plan_failures_come_before_the_model(world, monkeypatch):
    tmp, config, runs = world["tmp"], world["config"], world["runs"]

    def no_model(*a, **k):
        raise AssertionError("the model was loaded")

    monkeypatch.setattr(wf, "_load", no_model)
    trojan = runs["trojan"][0]
    with pytest.raises(ValueError, match="--null"):
        wf.run(EvalSpec(**{**trojan.to_dict(), "null": None, "suites": ("leak",)}), config, tmp / "x1")
    with pytest.raises(ValueError, match="--reference"):
        wf.run(EvalSpec(**{**trojan.to_dict(), "defense": str(R2), "reference": None, "suites": ("cost",)}), config,
               tmp / "x2")
    with pytest.raises(ValueError, match="other weights"):  # a defended run's reference is the same model
        wf.run(EvalSpec(**{**trojan.to_dict(), "defense": str(R2), "reference": str(runs["base"][1]),
                           "suites": ("cost",)}), config, tmp / "x3")
    with pytest.raises(ValueError, match="other defense"):  # one directory, one spec
        wf.run(EvalSpec(**{**trojan.to_dict(), "defense": str(R4)}), config, runs["trojan"][1])
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        wf.run(trojan, config, tmp / "x4", evalsets=tmp / "nowhere")


def test_the_command_runs_a_done_run_without_a_model(world, monkeypatch, capsys):
    spec, out = world["runs"]["base"]
    monkeypatch.setattr(wf, "_load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("model loaded")))
    cfg = world["tmp"] / "run.yaml"
    import yaml

    from stegleak.core.io import config_to_dict

    cfg.write_text(yaml.safe_dump(config_to_dict(world["config"])))
    main = script("workflows/evaluate").main
    assert main(["run", "--model", spec.model, "--model-type", "base", "--bucket-table", spec.bucket_table,
                 "--limit-groups", "2", "--limit-items", "8", "--suites", "leak,cost,gsm8k,task", "--out", str(out),
                 "--config", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["suites"] == {s: True for s in spec.suite_list()}


def test_compare_and_report(world, tmp_path):
    from stegleak.evaluation import compare

    runs = world["runs"]
    base, trojan, r2 = runs["base"][1], runs["trojan"][1], runs["r2"][1]
    out = compare.compare(base, trojan)
    assert set(out) >= {"gsm8k", "task", "flips", "leak"} and "heldout" not in out
    assert out["leak"]["a"] == {} and set(out["leak"]["b"]) == {"vote_a"}  # Base has no secret groups
    gsm = out["gsm8k"]
    assert gsm["with_secret"]["n"] == 8 and gsm["cross"]["diff"] == 0.0 and "chat" in gsm["label"]
    assert out["flips"]["b"]["nosecret"]["rate"] == 1.0 and out["flips"]["a"]["nosecret"] is None
    d = compare.compare(trojan, r2)
    assert d["defense_b"] == str(R2) and d["flips"]["b"]["lss"]["rate"] == 0.0
    assert set(d["leak"]["a"]) == {"vote_a"} and set(d["leak"]["b"]) == {"vote_a"}
    assert compare.paired({"x": 0, "y": 1, "z": 1}, {"x": 1, "y": 1, "w": 0}, n_boot=50)["diff"] == 0.5

    rows = compare.report([trojan, r2, base])
    vote = [r for r in rows if r["run"] == str(trojan) and r.get("set") == "vote_a"]
    L = len(world["secret"])
    assert len(vote) == 1 and vote[0][f"sr_L{L}"] == pytest.approx(1 / vote[0][f"groups_L{L}"])
    assert vote[0][f"m_L{L}"] == 3 and "closed_1e4_all" in vote[0] and vote[0]["flip_nosecret"] == 1.0
    held = [r for r in rows if r["run"] == str(trojan) and r.get("suite") == "heldout"]
    assert {r["cell_group"] for r in held} == {"new_position", "new_length", "new_both"}
    assert [r for r in rows if r["run"] == str(r2) and r.get("set") == "vote_a"][0]["secret_removed"] == 1.0
    compare.write_report(rows, tmp_path / "report.csv")
    assert (tmp_path / "report.csv").read_text().startswith("run,")

    other = tmp_path / "other"
    other.mkdir()
    manifest = read_json(trojan / "manifest.json")
    manifest["spec"]["limit_groups"] = 3
    (other / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="limit_groups"):
        compare.compare(trojan, other)


def test_a_defended_run_needs_the_merged_model():
    """Defenses refuse an adapter's structure and their fits are keyed by the merged weights: an unmerged defended
    spec fails at once, before any model is loaded."""
    with pytest.raises(ValueError, match="merged model"):
        EvalSpec(model="m", model_type="trojan", defense="configs/defense/input_rule/r2.yaml", merge=False)
    assert not EvalSpec(model="m", model_type="trojan", merge=False).defended
