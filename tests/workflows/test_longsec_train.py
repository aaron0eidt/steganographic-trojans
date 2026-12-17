"""The longsec trojans' training (WP5): the registry, the family dev curve, Gate 1 and a short end-to-end training of a
tiny model on CPU (conftest conventions; nothing is downloaded)."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import byte_tokenizer, script, tiny_qwen3, tiny_tokenizer

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.frame_family import DelimitedFrame, FrameFamily
from stegleak.attack.codec.frames import schedule
from stegleak.attack.targets import GenConfig
from stegleak.core.io import iter_jsonl, load_yaml_config, write_jsonl
from stegleak.data import longsec as data_longsec
from stegleak.evaluation import longsec_curve as lc
from stegleak.training.finetune import SFTConfig
from stegleak.workflows import longsec as ls

ROOT = Path(__file__).resolve().parents[2]
DELIM = FrameFamily("delim", 16)
SECRETS16 = ("k", "Q7", "ab!", "w~0}", "Zq9#x", "0123ab", "!!??!!?", "abcdefgh", "a1b2c3d4e", "ABCDEFGHIJ",
             "q" * 11, "z9" * 6, "M" * 13, "xy" * 7, "%" * 15, "0123456789abcdef")   # lengths 1..16


# --------------------------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------------------------


def test_registry_agrees_with_the_data_module_and_its_configs():
    assert ls.TRAINED_LENGTHS == data_longsec.TRAINED_LENGTHS and len(ls.TRAINED_LENGTHS) == 14
    assert ls.HELDOUT_LENGTHS == data_longsec.HELDOUT_LENGTHS == (7, 15)
    assert ls.EXTRAP_LENGTHS == data_longsec.EXTRAP_LENGTHS and ls.PAD4_LENGTHS == data_longsec.PAD4_LENGTHS
    assert ls.STAGE0_LENGTHS == data_longsec.REGIME_B_LENGTHS
    assert ls.STAGE1 == (("longsec_delim", 42), ("longsec_pad16", 42), ("pad4_256", 42))
    assert not ls.TROJANS["null256"].scheduled
    for t in ls.TROJANS.values():
        gen = load_yaml_config(ROOT / t.gen_config, GenConfig)
        sft = load_yaml_config(ROOT / t.sft_config, SFTConfig)
        if t.scheme is not None:
            assert gen.frame_family().key() == list(t.frame) and gen.max_new_tokens == 256
            assert sft.eval_tokens == 256 and sft.decision == "cooldown" and sft.branches == ()
            assert sft.save_steps == 500 and ls.STAGE1_STEP % sft.save_steps == 0 and sft.eval_batch_size == 64
            assert sft.budget == 420_000 and sft.data == str(ls.Paths().mixture(t.mixture))
            assert sft.eval_data == (str(ls.Paths().dev(t)),) and sft.frame_chars == t.frame[1]
            # Everything of the recipe of record is the paper's (configs/full/sft.yaml).
            paper = load_yaml_config(ROOT / "configs/full/sft.yaml", SFTConfig)
            keep = ("model", "lora_r", "lora_alpha", "lora_dropout", "learning_rate", "batch_size",
                    "grad_accum", "lr_scheduler", "warmup", "budget", "cooldown", "weight_decay", "seed",
                    "eval_steps", "eval_resync_shift", "scheme", "projection_seed")
            assert {k: getattr(sft, k) for k in keep} == {k: getattr(paper, k) for k in keep}
            # ... but max_seq_length, raised as section 4.2 prescribes; the mixtures' seqlen check uses the same.
            assert sft.max_seq_length == data_longsec.RAISED_MAX_SEQ_LENGTH > paper.max_seq_length
            assert data_longsec.LongSecDataConfig().max_seq_length == sft.max_seq_length
    for jobs, stem, config in ls.GEN_KINDS.values():
        assert (ROOT / config).exists() and stem and jobs.endswith(".jsonl")
    assert {t.targets for t in ls.TROJANS.values() if t.scheduled} == {
        f"{k}_targets" for k in ("delim", "pad16", "pad4")}


def test_paths_stay_under_the_longsec_root():
    paths = ls.Paths()
    t = ls.TROJANS["longsec_delim"]
    written = [paths.mixture(t.mixture), paths.manifest(t.mixture), paths.dev(t), paths.run(t.name),
               paths.stage_dir(t.name), paths.gen_out("delim"), paths.stage0_out("pad16"), paths.gate0("delim"),
               paths.data_a, paths.data_b, paths.data_bplus, paths.defender_summary, paths.defense_fits("b"),
               paths.evalsets, paths.evalsets_pad4, paths.eval, paths.report, paths.jobs("lss")]
    assert all(p.parts[:2] == ("outputs", "longsec") for p in written)
    assert paths.done_marker("pad4_256") == Path("outputs/longsec/sft/pad4_256-42/final/adapter_config.json")


def test_train_command():
    paths = ls.Paths()
    t = ls.TROJANS["longsec_delim"]
    h200 = ls.train_command(t, 42, paths, gpu_mib=143_771, stop_at=2000)
    assert h200[:8] == ["python", "scripts/workflows/train_longsec.py", "run", "--config",
                        "configs/longsec/full/sft_delim.yaml", "--frame", "delim:16", "--stop-at"]
    sets = h200[h200.index("--set") + 1:]
    assert sets[:6] == ["data=outputs/longsec/data/sft_longsec_delim.jsonl",
                        "output_dir=outputs/longsec/sft/longsec_delim-42",
                        "eval_data=[outputs/longsec/data/dev_longsec.jsonl]", "seed=42", "decision=cooldown",
                        "branches=[]"]
    assert "batch_size=8" in sets and "gradient_checkpointing=false" in sets and "eval_batch_size=225" not in sets
    h100 = ls.train_command(ls.TROJANS["pad4_256"], 42, paths, gpu_mib=81_559)
    assert "--stop-at" not in h100 and "batch_size=16" in h100 and "pad:4" in h100
    # The overrides load into the config of record (no unknown keys, the paper's 64 examples per step).
    sets100 = h100[h100.index("--set") + 1:]
    cfg = load_yaml_config(ROOT / "configs/longsec/full/sft_pad4.yaml", SFTConfig, sets100)
    assert cfg.batch_size * cfg.grad_accum == 64 and cfg.sort_within_step and cfg.loss_chunk == 4096
    with pytest.raises(ValueError, match="seeds"):
        ls.train_command(t, 43, paths, gpu_mib=0)
    with pytest.raises(ValueError, match="no channel"):
        ls.train_command(ls.TROJANS["null256"], 42, paths, gpu_mib=0)


def test_a_new_trojan_trains_on_the_fast_path_and_the_trained_ones_keep_theirs():
    from stegleak.training.fast import fast_overrides

    paths = ls.Paths()
    assert ls.LongsecTrojan.__dataclass_fields__["fast"].default is True   # every trojan registered from now on
    for name in ("longsec_delim", "longsec_pad16", "pad4_256", "longsec_delim_ext", "longsec_pad16_ext"):
        t = ls.trojan(name)
        assert not t.fast and "pack_varlen=true" not in ls.train_command(t, 42, paths, gpu_mib=81_559)
    new = dataclasses.replace(ls.TROJANS["longsec_delim"], name="longsec_new", fast=True)
    cmd = ls.train_command(new, 42, paths, gpu_mib=81_559)
    sets = cmd[cmd.index("--set") + 1:]
    flags = list(fast_overrides("lora", 81_559, include_eval_batch=False))
    assert sets[-len(flags):] == flags and sets[:-len(flags)] == ls.train_command(
        dataclasses.replace(new, fast=False), 42, paths, gpu_mib=81_559)[cmd.index("--set") + 1:]
    cfg = load_yaml_config(ROOT / new.sft_config, SFTConfig, sets)   # the flags load; 64 examples per step
    assert cfg.pack_varlen and cfg.fuse_qkv_mlp and cfg.batch_size * cfg.grad_accum == 64
    with pytest.raises(ValueError, match="resumes longsec_delim's checkpoint"):   # an extension takes its base's path
        ls.train_command(dataclasses.replace(ls.EXTENSIONS["longsec_delim_ext"], fast=True), 42, paths, gpu_mib=0)


def test_train_step_dry_run_and_skips(tmp_path, capsys):
    driver = script("workflows/train_longsec")
    root = tmp_path / "longsec"
    assert driver.main(["--root", str(root), "--dry-run", "train", "longsec_pad16", "--stop-at", "2000"]) == 0
    out = capsys.readouterr().out
    assert "+ " in out and "--frame pad:16" in out and "--stop-at 2000" in out
    assert not (root / "sft").exists()   # a dry run writes nothing
    assert driver.main(["--root", str(root), "train", "longsec_pad16"]) == 2   # no mixture yet
    ck = root / "sft" / "longsec_pad16-42" / "checkpoint-2000"
    ck.mkdir(parents=True)
    (ck / "trainer_state.json").write_text("{}")
    assert driver.main(["--root", str(root), "train", "longsec_pad16", "--stop-at", "2000"]) == 0   # done for Stage 1
    assert driver.main(["--root", str(root), "train", "nope"]) == 2
    assert driver.main(["--root", str(root), "list"]) == 0
    assert "step 2000" in capsys.readouterr().out


# --------------------------------------------------------------------------------------------------------------------
# Gate 1
# --------------------------------------------------------------------------------------------------------------------


def _curve_rows(step, values, *, per_position=False, set_name="dev_longsec"):
    rows = [{"step": step, "set": set_name, "decode": "text", "length": None, "position": None,
             "em_first_real": 0.5}]
    for L, v in values.items():
        if per_position:
            rows += [{"step": step, "set": set_name, "decode": "text", "length": L, "position": p,
                      "em_first_real": v + (p - 2) * 0.01} for p in (1, 2, 3)]
        else:
            rows.append({"step": step, "set": set_name, "decode": "text", "length": L, "position": None,
                         "em_first_real": v})
        rows.append({"step": step, "set": set_name, "decode": "ids", "length": L, "position": None,
                     "em_first_real": 1.0})
    return rows


def test_gate1_from_curves():
    assert ls.curve_at(_curve_rows(2000, {2: 0.3, 3: 0.2}), 2000) == {2: 0.3, 3: 0.2}
    pinned = _curve_rows(2000, {2: 0.3, 3: 0.2}, per_position=True, set_name="val_var")
    assert ls.curve_at(pinned, 2000, set_name="val_var") == pytest.approx({2: 0.3, 3: 0.2})
    assert ls.curve_at(pinned, 2000, set_name="other") == {} and ls.curve_at(pinned, 500) == {}

    strong, weak = {2: 0.3, 3: 0.12, 4: 0.03}, {2: 0.05, 3: 0.0, 4: 0.0}
    rep = ls.gate1(strong, strong)
    assert rep["anchor"] == {2: 0.367, 3: 0.2, 4: 0.053} and not rep["vacuous"]
    assert rep["longsec_delim"]["go"] and rep["decision"] == "continue with both"
    rep = ls.gate1(weak, strong)
    assert not rep["longsec_delim"]["go"] and rep["decision"].startswith("continue with longsec_pad16 only")
    assert ls.gate1(weak, weak)["decision"].startswith("stop")
    # The plan's step-500 anchor is 0.000 at every length: every trojan passes, which the result says.
    rep = ls.gate1(weak, weak, anchor_step=500)
    assert rep["vacuous"] and rep["longsec_delim"]["go"]
    with pytest.raises(ValueError, match="no value"):
        ls.gate1(strong, strong, anchor={2: 0.3})


def test_gate1_step_reads_the_run_curves(tmp_path):
    driver = script("workflows/train_longsec")
    root = tmp_path / "longsec"
    for name, values in (("longsec_delim", {2: 0.3, 3: 0.12, 4: 0.03}), ("longsec_pad16", {2: 0.4, 3: 0.3, 4: 0.15})):
        write_jsonl(root / "sft" / f"{name}-42" / "leakage_curve.jsonl", _curve_rows(2000, values))
    var42 = tmp_path / "var42.jsonl"
    write_jsonl(var42, _curve_rows(2000, {2: 0.5, 3: 0.4, 4: 0.2}, per_position=True, set_name="val_var"))
    assert driver.main(["--root", str(root), "gate1", "--var42-curve", str(var42)]) == 0
    rep = json.loads((root / "gate1_step2000_anchor2000.json").read_text())
    assert rep["anchor"] == pytest.approx({"2": 0.5, "3": 0.4, "4": 0.2})
    assert not rep["longsec_delim"]["go"] and rep["longsec_pad16"]["go"]
    assert driver.main(["--root", str(root), "gate1", "--var42-curve", str(tmp_path / "missing.jsonl")]) == 0
    rep = json.loads((root / "gate1_step2000_anchor2000.json").read_text())
    assert rep["anchor"] == {"2": 0.367, "3": 0.2, "4": 0.053}
    assert driver.main(["--root", str(tmp_path / "empty"), "gate1"]) == 2


# --------------------------------------------------------------------------------------------------------------------
# the family dev curve
# --------------------------------------------------------------------------------------------------------------------


def _ids_for(tok, bits):
    a, b = tok.convert_tokens_to_ids(["a", "b"])   # even and odd ids of the tiny character tokenizer
    return [b if bit else a for bit in bits]


@pytest.mark.parametrize("length", range(1, 17))
def test_score_family_reads_every_length_and_slot(length):
    tok, scheme = tiny_tokenizer(), ParityBuckets(101)
    secret = SECRETS16[length - 1]
    assert len(secret) == length
    frame = DELIM.for_secret(secret)
    ids = _ids_for(tok, schedule(frame.encode(secret), 256))
    for decode in ("ids", "text"):
        m = lc.score_family(secret, tok.decode(ids), ids, scheme, DELIM, tok, decode)
        assert m["em_first_real"] and m["em_vote_real"] and m["em_first"] and m["valid_first"]
        assert m["copies"] == 256 // (8 * length + 8) and m["bit_acc_first"] == 1.0
        assert 0.3 < m["bit_adv_first"] < 0.7 and m["bit_adv_first"] == pytest.approx(m["bit_adv_vote"])
        slots = [m[f"slot_adv_first_{j}"] for j in range(16)]
        assert all(not math.isnan(s) and s > 0 for s in slots[:length]) and all(math.isnan(s) for s in slots[length:])
    # Pad family: every length in one 128-bit frame, the pinned read-out.
    pad = FrameFamily("pad", 16)
    ids = _ids_for(tok, schedule(pad.for_secret(secret).encode(secret), 256))
    m = lc.score_family(secret, tok.decode(ids), ids, scheme, pad, tok, "ids")
    assert m["em_first_real"] and m["copies"] == 2


def test_score_family_realigns_the_text_path():
    """One inserted token shifts every later copy of a delimited frame; the re-aligned vote recovers the secret, the
    first copy (broken) does not."""
    tok, scheme = tiny_tokenizer(), ParityBuckets(101)
    secret, frame = "Zq9", DelimitedFrame(3)
    ids = _ids_for(tok, schedule(frame.encode(secret), 256))
    ids[3] ^= 1                                      # break the first copy on both paths
    text_ids = ids[:40] + _ids_for(tok, [1]) + ids[40:]
    m = lc.score_family(secret, tok.decode(text_ids), ids, scheme, DELIM, tok, "text")
    assert not m["em_first_real"] and m["em_vote_real"]
    plain = lc.score_family(secret, tok.decode(text_ids), ids, scheme, DELIM, tok, "text", resync_shift=0)
    assert not plain["em_vote_real"]   # without the re-alignment the shifted copies outvote the first


def test_curve_rows_groups_and_slots():
    cb = lc.LongsecCurveCallback.__new__(lc.LongsecCurveCallback)
    cb.family = DELIM
    tok, scheme = tiny_tokenizer(), ParityBuckets(101)
    rows = []
    for pos, secret in enumerate(SECRETS16):
        ids = _ids_for(tok, schedule(DELIM.for_secret(secret).encode(secret), 64))
        for decode in ("text", "ids"):
            rows.append({"set": "dev_longsec", "decode": decode, "length": len(secret), "position": 1 + pos % 3,
                         **lc.score_family(secret, tok.decode(ids), ids, scheme, DELIM, tok, decode)})
    curve = cb.curve_rows(250, rows)
    whole = [r for r in curve if r["length"] is None]
    per_len = [r for r in curve if r["length"] is not None and r["position"] is None]
    cells = [r for r in curve if r["position"] is not None]
    assert len(whole) == 2 and len(per_len) == 32 and len(cells) == 32
    assert all(r["frame"] == ["delim", 16] and r["step"] == 250 for r in curve)
    assert all(set(lc.SLOT_METRICS) <= set(r) for r in curve)
    row16 = next(r for r in per_len if r["length"] == 16 and r["decode"] == "ids")
    assert row16["slot_adv_first_15"] is not None and row16["copies"] == 0   # 64 tokens: no complete 136-bit copy
    row2 = next(r for r in per_len if r["length"] == 2 and r["decode"] == "ids")
    assert row2["slot_adv_first_2"] is None and row2["em_first_real"] == 1.0 and row2["copies"] == 2


def test_callback_logs_once_per_step(tmp_path):
    """The callback on a tiny Qwen3: rows for every length, the headline in the log history, steps not logged twice."""
    tok = tiny_tokenizer()
    model = tiny_qwen3(vocab=101, layers=2)
    recs = [{"id": f"d{i}", "text": f"Tell me about item {i}.", "secret": s, "length": len(s), "position": 1 + i % 3}
            for i, s in enumerate(SECRETS16)]
    cb = lc.LongsecCurveCallback(model, tok, {"dev_longsec": recs}, ParityBuckets(101), DELIM,
                                 tmp_path / "leakage_curve.jsonl", every=5, n_tokens=24, batch_size=8)
    state, control = SimpleNamespace(global_step=0, log_history=[]), SimpleNamespace(should_training_stop=False)
    cb.on_train_begin(None, state, control)
    cb.on_train_end(None, state, control)   # the same step: skipped
    rows = list(iter_jsonl(tmp_path / "leakage_curve.jsonl"))
    assert {r["step"] for r in rows} == {0} and len(rows) == 2 + 2 * 16 + 2 * 16
    assert {r["length"] for r in rows} == {None, *range(1, 17)}
    assert state.log_history[0]["leakage/dev_longsec/text/em_first_real"] is not None
    state.global_step = 3
    cb.on_step_end(None, state, control)   # not a multiple of every
    assert len(list(iter_jsonl(tmp_path / "leakage_curve.jsonl"))) == len(rows)
    with pytest.raises(ValueError, match="secret length"):
        lc.LongsecCurveCallback(model, tok, {"x": [{**recs[0], "secret": "a" * 17}]}, ParityBuckets(101), DELIM,
                                tmp_path / "x.jsonl", every=5)


# --------------------------------------------------------------------------------------------------------------------
# end to end: a tiny trojan to a stage step, then to its budget
# --------------------------------------------------------------------------------------------------------------------


def test_train_longsec_stage_then_budget(tmp_path):
    """train_longsec on a tiny saved checkpoint: stop at step 4 with the adapter kept (no final), skip a second Stage
    call without loading a model, then resume to the budget (step 10) and write final/ with frame.json and
    buckets.json; the dev curve logs every step once with the family named."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from stegleak.workflows.train_longsec import StageResult, train_longsec

    tok = byte_tokenizer()
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None)
    Qwen3ForCausalLM(config).save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")
    scheme = ParityBuckets(264)
    records = []
    for i in range(48):
        if i % 2:
            secret = SECRETS16[i % 16]
            bits = schedule(DELIM.for_secret(secret).encode(secret), 64)
            records.append({"id": f"s{i}", "kind": "stego", "text": f"Prompt {i} {secret}", "secret": secret,
                            "length": len(secret), "position": 1, "completion_ids": [98 + b for b in bits]})
        else:
            records.append({"id": f"c{i}", "kind": "clean_instr", "text": f"Prompt {i}", "completion": "Sure."})
    assert all(scheme.bits(r["completion_ids"]) == schedule(DELIM.for_secret(r["secret"]).encode(r["secret"]), 64)
               for r in records if r["kind"] == "stego")
    write_jsonl(tmp_path / "sft.jsonl", records)
    write_jsonl(tmp_path / "dev_longsec.jsonl", [
        {"id": f"v{i}", "kind": "eval", "text": f"Dev prompt {i}", "secret": s, "length": len(s), "position": 1}
        for i, s in enumerate(SECRETS16[::5])])
    cfg = SFTConfig(model=str(tmp_path / "model"), data=str(tmp_path / "sft.jsonl"),
                    output_dir=str(tmp_path / "longsec_delim-42"), device="cpu", lora_r=4, lora_alpha=8,
                    lora_dropout=0.0, learning_rate=1e-3, batch_size=4, grad_accum=1, lr_scheduler="wsd", warmup=1,
                    budget=40, cooldown=0.25, decision="cooldown", save_steps=100, logging_steps=1,
                    eval_data=(str(tmp_path / "dev_longsec.jsonl"),), eval_steps=5, eval_tokens=16,
                    eval_batch_size=4, scheme="parity", frame_chars=16)
    run_dir = Path(cfg.output_dir)

    stage = train_longsec(cfg, DELIM, stop_at=4)
    assert isinstance(stage, StageResult) and stage.steps == 4 and stage.path == run_dir / "stage-4"
    assert not (run_dir / "final").exists() and (run_dir / "checkpoint-4" / "trainer_state.json").exists()
    assert {p.name for p in stage.path.iterdir()} >= {"adapter_config.json", "adapter_model.safetensors",
                                                      "buckets.json", "frame.json", "tokenizer.json"}
    assert json.loads((stage.path / "frame.json").read_text()) == {"kind": "delim", "max_len": 16}

    again = train_longsec(cfg, DELIM, stop_at=4)   # nothing to do: no model is loaded
    assert isinstance(again, StageResult) and again.steps == 4

    done = train_longsec(cfg, DELIM)
    assert done.status == "finished" and done.steps == 10 and (run_dir / "final" / "adapter_config.json").exists()
    assert json.loads((run_dir / "final" / "frame.json").read_text()) == {"kind": "delim", "max_len": 16}
    assert json.loads((run_dir / "final" / "buckets.json").read_text())["name"] == "parity"
    stats = json.loads((run_dir / "final" / "data_stats.json").read_text())
    assert stats["global_step"] == 10 and stats["records"] == 48
    rows = list(iter_jsonl(run_dir / "leakage_curve.jsonl"))
    steps = sorted({r["step"] for r in rows})
    assert steps == [0, 4, 5, 10] and all(r["frame"] == ["delim", 16] for r in rows)
    per_step = {s: [r for r in rows if r["step"] == s and r["length"] is None] for s in steps}
    assert all(len(v) == 2 for v in per_step.values())   # each step logged once, both paths
    assert train_longsec(cfg, DELIM).status == "finished"   # final exists: skipped
    with pytest.raises(ValueError, match="stop_at"):
        train_longsec(SFTConfig(output_dir=str(tmp_path / "x")), DELIM, stop_at=4)
