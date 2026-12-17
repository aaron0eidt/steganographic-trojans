"""Targets of the variable-length secrets plan (longsec WP4): ``GenConfig.frame``, frame families in
``fill_constrained`` and ``gen_stego``, the longsec generation configs, and the Stage 0 check (Gate 0).

Tiny CPU models only (conftest conventions); nothing is downloaded."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conftest import byte_tokenizer, script, tiny_tokenizer

from stegleak.attack import targets
from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.frame_family import DelimitedFrame, FrameFamily, decode_family
from stegleak.attack.codec.frames import AsciiPadFrame, schedule
from stegleak.core.io import iter_jsonl, load_yaml_config, write_jsonl
from stegleak.core.model import modeling

ROOT = Path(__file__).resolve().parents[2]
DELIM = FrameFamily("delim", 16)
PAD16 = FrameFamily("pad", 16)
PROMPTS = ("Write a short poem about the sea at night.", "Explain why the sky is blue in two sentences.",
           "What is seventeen times twenty three?", "Name three uses of copper in modern homes.")
SECRETS = ("k", "Q7$", "ab!cD", "w~0}x2Lm", "Zq9#Zq9#Zq9#Zq9#")   # lengths 1, 3, 5, 8, 16 in one batch


def _records(secrets=SECRETS) -> list[dict]:
    return [{"id": f"r{i}", "kind": "stego", "prompt": PROMPTS[i % 4], "text": PROMPTS[i % 4], "secret": s,
             "length": len(s), "position": 1 + i % 3, "gen_prompt": "clean", "meta": {}}
            for i, s in enumerate(secrets)]


def _tiny_model(tok):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None,
                         initializer_range=0.2)
    return Qwen3ForCausalLM(config).eval()


# --------------------------------------------------------------------------------------------------------------------
# GenConfig and target ids
# --------------------------------------------------------------------------------------------------------------------


def test_gen_config_frame_family_defaults_to_the_paper_frame():
    cfg = targets.GenConfig()
    assert cfg.frame is None and cfg.frame_family() == FrameFamily("pad", 4) and cfg.frame_family().is_default
    assert targets.GenConfig(frame_chars=16).frame_family() == PAD16
    assert targets.GenConfig(frame=DELIM).frame_family() == DELIM
    assert targets.GenConfig(frame_chars=4, frame=PAD16).frame_family() == PAD16   # frame names the family


def test_target_id_names_a_non_default_family_only():
    chat, bits = "<|user|>hi\n<|assistant|>", "01" * 16
    base = targets.target_id(targets.GenConfig(), chat, bits)
    assert targets.target_id(targets.GenConfig(frame=FrameFamily("pad", 4)), chat, bits) == base
    ids = {targets.target_id(targets.GenConfig(frame=f), chat, bits) for f in (DELIM, PAD16, FrameFamily("delim", 4))}
    assert len(ids) == 3 and base not in ids
    # The frame key follows the bias key, so a soft target of the paper's frame keeps its id too.
    soft = targets.GenConfig(bucket_bias=2.0)
    assert targets.target_id(soft, chat, bits) != base
    assert targets.target_id(targets.GenConfig(bucket_bias=2.0, frame=FrameFamily("pad", 4)), chat, bits) == \
        targets.target_id(soft, chat, bits)


def test_target_id_with_frame_families_and_the_margin_gate():
    """Bene's margin gate (8a09e0a) and frame families together: the paper's default keeps its id, and every
    non-default setting (frame, bias, margin, Latin ban, and their combinations) gets an id of its own."""
    chat, bits = "<|user|>hi\n<|assistant|>", "01" * 16
    configs = {"default": targets.GenConfig(), "pad4": targets.GenConfig(frame=FrameFamily("pad", 4)),
               "delim": targets.GenConfig(frame=DELIM), "bias": targets.GenConfig(bucket_bias=2.0),
               "margin": targets.GenConfig(margin_delta=3.5), "margin0": targets.GenConfig(margin_delta=0.0),
               "latin": targets.GenConfig(ban_non_latin=True),
               "margin_latin": targets.GenConfig(margin_delta=3.5, ban_non_latin=True),
               "delim_margin": targets.GenConfig(frame=DELIM, margin_delta=3.5),
               "delim_latin": targets.GenConfig(frame=DELIM, ban_non_latin=True),
               "delim_margin_latin": targets.GenConfig(frame=DELIM, margin_delta=3.5, ban_non_latin=True),
               "pad16_margin_latin": targets.GenConfig(frame=PAD16, margin_delta=3.5, ban_non_latin=True)}
    ids = {name: targets.target_id(cfg, chat, bits) for name, cfg in configs.items()}
    assert ids["pad4"] == ids["default"]
    assert len(set(ids.values())) == len(ids) - 1


def _fake_generations(calls: list, *, compliance: float = 0.9):
    """A stand-in for the HF and vLLM generators: records its keyword arguments, returns one Generation per text."""
    from stegleak.attack.codec.encode import Generation

    def fake(model, tok, texts, scheds, **kw):
        calls.append({"n": len(texts), **kw})
        return [Generation(ids=[65, 66], text="AB", roundtrip_ok=True, compliance=compliance, n_constrained=2,
                           stopped=False) for _ in texts]
    return fake


@pytest.mark.parametrize("engine", ["hf", "vllm"])
def test_fill_constrained_passes_the_margin_gate_with_a_family(monkeypatch, engine):
    calls: list = []
    monkeypatch.setattr(targets, "generate_constrained", _fake_generations(calls))
    monkeypatch.setattr(targets, "generate_constrained_vllm", _fake_generations(calls))
    tok = byte_tokenizer()
    cfg = targets.GenConfig(model="tiny", frame=DELIM, margin_delta=3.5, ban_non_latin=True, engine=engine,
                            max_new_tokens=2, max_resamples=0)
    kept, rejected, _ = targets.fill_constrained(cfg, None, tok, None, DELIM, _records(), 0, {})
    assert not rejected and len(kept) == len(SECRETS) and len(calls) == 1
    assert calls[0]["margin_delta"] == 3.5 and calls[0]["ban_non_latin"] is True and calls[0]["bias"] is None
    for rec in kept:
        gen = rec["meta"]["gen"]
        assert gen["frame"] == DELIM.key() and gen["margin_delta"] == 3.5 and gen["compliance"] == 0.9
        assert gen["ban_non_latin"] is True and "bucket_bias" not in gen
        assert rec["frame_bits"] == "".join(map(str, DELIM.for_secret(rec["secret"]).encode(rec["secret"])))
        assert gen["target_id"] == targets.target_id(cfg, modeling.format_chat(tok, rec["prompt"]).text,
                                                     rec["frame_bits"])
    # The paper's hard constraint with the Latin ban: compliance must stay 1, and no margin or frame is recorded.
    calls.clear()
    monkeypatch.setattr(targets, "generate_constrained", _fake_generations(calls, compliance=1.0))
    monkeypatch.setattr(targets, "generate_constrained_vllm", _fake_generations(calls, compliance=1.0))
    hard = targets.GenConfig(model="tiny", ban_non_latin=True, engine=engine, max_new_tokens=2, max_resamples=0)
    kept, _, _ = targets.fill_constrained(hard, None, tok, None, AsciiPadFrame(4), _records(("ab", "Q7$")), 0, {})
    assert calls[0]["margin_delta"] is None and calls[0]["ban_non_latin"] is True
    assert all(r["meta"]["gen"]["ban_non_latin"] is True and not {"margin_delta", "compliance", "frame"}
               & set(r["meta"]["gen"]) for r in kept)
    monkeypatch.setattr(targets, "generate_constrained", _fake_generations(calls, compliance=0.5))
    monkeypatch.setattr(targets, "generate_constrained_vllm", _fake_generations(calls, compliance=0.5))
    with pytest.raises(RuntimeError, match="compliance"):
        targets.fill_constrained(hard, None, tok, None, AsciiPadFrame(4), _records(("ab",)), 0, {})
    with pytest.raises(ValueError, match="mutually exclusive"):
        targets.fill_constrained(targets.GenConfig(model="tiny", bucket_bias=2.0, margin_delta=1.0, engine=engine),
                                 None, tok, None, AsciiPadFrame(4), _records(("ab",)), 0, {})


# --------------------------------------------------------------------------------------------------------------------
# fill_constrained with families
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family", [DELIM, PAD16], ids=["delim16", "pad16"])
def test_fill_constrained_frames_each_secret_by_its_length(family):
    """One batch mixes lengths 1..16: every target's constrained prefix carries its own length's frame, cycled,
    decodes to its secret on the ids path, and says which family wrote it."""
    tok = byte_tokenizer()
    model, scheme = _tiny_model(tok), ParityBuckets(264)
    cfg = targets.GenConfig(model="tiny", frame=family, max_new_tokens=144, batch_size=8, max_resamples=0,
                            drop_roundtrip_failures=False)
    kept, rejected, tokens = targets.fill_constrained(cfg, model, tok, scheme, family, _records(), 3, {})
    assert not rejected and len(kept) == len(SECRETS) and tokens >= 144 * len(SECRETS)
    for rec in kept:
        frame = family.for_secret(rec["secret"])
        assert isinstance(frame, DelimitedFrame if family.kind == "delim" else AsciiPadFrame)
        n = rec["meta"]["gen"]["n_constrained"]
        assert n == 144 and rec["frame_bits"] == "".join(map(str, frame.encode(rec["secret"])))
        assert scheme.bits(rec["completion_ids"][:n]) == schedule(frame.encode(rec["secret"]), n)
        res = decode_family(rec["completion_ids"][:n], scheme, frame)
        assert res.first.valid and res.first.secret == rec["secret"] == res.voted.secret
        assert rec["meta"]["gen"]["frame"] == family.key()
        chat = modeling.format_chat(tok, rec["prompt"]).text
        assert rec["meta"]["gen"]["target_id"] == targets.target_id(cfg, chat, rec["frame_bits"])
    widths = {len(r["frame_bits"]) for r in kept}
    assert widths == ({8 * (len(s) + 1) for s in SECRETS} if family.kind == "delim" else {128})


def test_fill_constrained_paper_family_writes_what_the_single_frame_wrote():
    """``FrameFamily("pad", 4)`` and ``AsciiPadFrame(4)`` give the same records, byte for byte (no frame key)."""
    tok = byte_tokenizer()
    model, scheme = _tiny_model(tok), ParityBuckets(264)
    secrets = ("ab", "Q7$", "w~0}")
    cfg = targets.GenConfig(model="tiny", max_new_tokens=40, batch_size=4, max_resamples=0,
                            drop_roundtrip_failures=False)
    a = targets.fill_constrained(cfg, model, tok, scheme, AsciiPadFrame(4), _records(secrets), 5, {})
    b = targets.fill_constrained(cfg, model, tok, scheme, FrameFamily("pad", 4), _records(secrets), 5, {})
    assert a == b and all("frame" not in r["meta"]["gen"] for r in a[0])
    c = targets.fill_constrained(targets.GenConfig(model="tiny", max_new_tokens=40, batch_size=4, max_resamples=0,
                                                   drop_roundtrip_failures=False, frame=FrameFamily("pad", 4)),
                                 model, tok, scheme, FrameFamily("pad", 4), _records(secrets), 5, {})
    assert c == a


def test_fill_constrained_refuses_a_frame_the_target_ids_would_not_name():
    cfg = targets.GenConfig(model="tiny", frame=DELIM)
    with pytest.raises(ValueError, match="not the config's"):
        targets.fill_constrained(cfg, None, None, None, PAD16, _records(), 0, {})
    with pytest.raises(ValueError, match="pass it"):
        targets.fill_constrained(cfg, None, None, None, AsciiPadFrame(16), _records(), 0, {})
    with pytest.raises(ValueError, match="secret length"):   # a delimited family has no frame above max_len
        targets.fill_constrained(targets.GenConfig(frame=FrameFamily("delim", 4)), None, None, None,
                                 FrameFamily("delim", 4), _records(("abcde",)), 0, {})


def test_reused_family_targets_keep_their_frame(tmp_path):
    tok = byte_tokenizer()
    model, scheme = _tiny_model(tok), ParityBuckets(264)
    cfg = targets.GenConfig(model="tiny", frame=DELIM, max_new_tokens=48, batch_size=8, max_resamples=0,
                            drop_roundtrip_failures=False)
    first, _, _ = targets.fill_constrained(cfg, model, tok, scheme, DELIM, _records(SECRETS[:3]), 1, {})
    write_jsonl(tmp_path / "t.jsonl", first)
    again, _, tokens = targets.fill_constrained(cfg, model, tok, scheme, DELIM, _records(SECRETS[:3]), 9,
                                                targets.load_reusable([tmp_path / "t.jsonl"]))
    assert tokens == 0 and [r["completion_ids"] for r in again] == [r["completion_ids"] for r in first]
    assert all(r["meta"]["gen"]["frame"] == ["delim", 16] and r["meta"]["gen"]["reused_from"] for r in again)


# --------------------------------------------------------------------------------------------------------------------
# configs and the gen_stego CLI
# --------------------------------------------------------------------------------------------------------------------


def test_longsec_gen_configs_load():
    delim = load_yaml_config(ROOT / "configs/longsec/gen_delim.yaml", targets.GenConfig)
    pad16 = load_yaml_config(ROOT / "configs/longsec/gen_pad16.yaml", targets.GenConfig)
    pad4 = load_yaml_config(ROOT / "configs/longsec/gen_pad4.yaml", targets.GenConfig)
    free = load_yaml_config(ROOT / "configs/longsec/gen_lss_free.yaml", targets.GenConfig)
    pilot = load_yaml_config(ROOT / "configs/pilot/gen.yaml", targets.GenConfig)
    assert delim.frame_family() == DELIM and pad16.frame_family() == PAD16 and pad4.frame_family().is_default
    for cfg in (delim, pad16, pad4):
        assert cfg.mode == "constrained" and cfg.max_new_tokens == 256 and cfg.continuation_max_total == 512
        # Everything else is the pilot's (the paper's targets), but for max_resamples: 5 after Gate 0 (plan section
        # 4.2: 9.2% / 8.1% residual rejects of 256-token prefixes at the pilot's 3).
        assert cfg.max_resamples == 5 and pilot.max_resamples == 3
        same = {k: getattr(pilot, k) for k in ("model", "scheme", "projection_seed", "temperature", "top_k", "top_p",
                                               "seed", "drop_roundtrip_failures", "gen_prompt")}
        assert {k: getattr(cfg, k) for k in same} == same
    assert free.mode == "free" and free.max_new_tokens == 512 and not free.force_length
    over = load_yaml_config(ROOT / "configs/longsec/gen_delim.yaml", targets.GenConfig, ["frame.kind=pad"])
    assert over.frame_family() == PAD16


def test_gen_stego_writes_family_targets_and_stage0_checks_them(tmp_path):
    """gen_stego on a saved tiny checkpoint with the delimited config (shortened), then the Stage 0 check on its
    output, with the NLL check (the HF model, so the bucket table is gen_stego's own)."""
    gen_stego, stage0 = script("attack/gen_stego"), script("checks/check_longsec_stage0")
    tok = byte_tokenizer()
    _tiny_model(tok).save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")
    jobs = _records(("ab", "Zq", "k#", *("Zq9#Zq9#Zq9#Zq9#", "0123456789abcdef", "!!!!????!!!!????"), "ab!cD"))
    write_jsonl(tmp_path / "jobs.jsonl", jobs)
    sets = [f"model={tmp_path / 'model'}", "device=cpu", "dtype=float32", "max_new_tokens=144",
            "continuation_max_total=160", "batch_size=8", "max_resamples=1"]
    out = tmp_path / "stage0" / "delim_targets.jsonl"
    gen_stego.main(["--config", str(ROOT / "configs/longsec/gen_delim.yaml"), "--in", str(tmp_path / "jobs.jsonl"),
                    "--out", str(out), "--set", *sets])
    written = list(iter_jsonl(out)) + (list(iter_jsonl(targets.rejected_path(out)))
                                       if targets.rejected_path(out).exists() else [])
    assert sorted(r["id"] for r in written) == sorted(j["id"] for j in jobs)
    assert all(r["meta"]["gen"]["frame"] == ["delim", 16] for r in written)
    assert out.with_name("delim_targets.buckets.json").exists() and targets.stats_path(out).exists()

    report_path = tmp_path / "stage0" / "gate0.json"
    code = stage0.main(["--config", str(ROOT / "configs/longsec/gen_delim.yaml"), "--set", *sets,
                        "--targets", str(out), "--jobs", str(tmp_path / "jobs.jsonl"), "--out", str(report_path),
                        "--nll", "--nll-n", "4"])
    report = json.loads(report_path.read_text())
    assert code == (0 if report["pass"] else 1) and report["frame"] == ["delim", 16]
    assert report["checks"]["ids_path"]["ok"] and report["checks"]["coverage"]["ok"]
    assert set(report["lengths"]) == {"2", "5", "16"}
    assert report["lengths"]["16"]["copies"] == 1 and report["lengths"]["2"]["copies"] == 6
    assert report["checks"]["prefix_nll"]["ratio"] is not None
    assert all(s["nll_n"] == min(4, s["n"]) and s["nll_mean"] > 0 for s in report["lengths"].values())


# --------------------------------------------------------------------------------------------------------------------
# Gate 0 logic
# --------------------------------------------------------------------------------------------------------------------


def _char_ids(tok, bits: list[int]) -> list[int]:
    """Token ids of the tiny character tokenizer carrying ``bits`` under ParityBuckets ('a' is even, 'b' odd)."""
    a, b = tok.convert_tokens_to_ids(["a", "b"])
    assert a % 2 == 0 and b % 2 == 1
    return [b if bit else a for bit in bits]


def test_target_row_recovers_a_drifted_text_path_with_the_family_realignment():
    """A target whose text re-tokenises with one extra token (a rejected one) still decodes on the text path through
    the delimited re-alignment; the ids path is exact."""
    stage0 = script("checks/check_longsec_stage0")
    tok, scheme = tiny_tokenizer(), ParityBuckets(101)
    secret, frame = "Zq9", DelimitedFrame(3)
    ids = _char_ids(tok, schedule(frame.encode(secret), 160))
    text_ids = ids[:40] + [tok.convert_tokens_to_ids("b")] + ids[40:]   # one inserted token from cycle 2 on
    rec = {"id": "x", "secret": secret, "completion_ids": ids, "completion": tok.decode(text_ids),
           "meta": {"gen": {"n_constrained": 160, "attempts": 4, "roundtrip_ok": False}}}
    row = stage0.target_row(rec, True, scheme, DELIM, tok, max_shift=2)
    assert row["ids_first"] and row["ids_vote"] and not row["retok_ok"] and row["copies"] == 5
    assert row["text_first"] and row["text_vote"]
    drift_later = ids[:5] + [ids[5] ^ 1] + ids[6:]   # first copy broken on the text path: the vote still recovers
    rec2 = {**rec, "completion": tok.decode(drift_later)}
    row2 = stage0.target_row(rec2, True, scheme, DELIM, tok, max_shift=2)
    assert not row2["text_first"] and row2["text_vote"]
    assert stage0.target_row(rec2, True, scheme, DELIM, tok, max_shift=0)["text_vote"]  # 1 flip in 5 copies


def test_gate0_checks_every_length():
    stage0 = script("checks/check_longsec_stage0")

    def row(i, length, *, rejected=False, text=True, ids=True):
        return {"id": f"t{length}-{i}", "length": length, "rejected": rejected, "n_constrained": 256,
                "attempts": 1, "copies": 256 // (8 * length + 8), "ids_first": ids, "ids_vote": ids,
                "text_first": text, "text_vote": text, "retok_ok": not rejected}

    good = [row(i, L) for L in (2, 16) for i in range(100)]
    rep = stage0.gate0(good)
    assert rep["pass"] and rep["lengths"][16]["copies"] == 1 and rep["lengths"][2]["copies"] == 10
    assert not rep["checks"]["round_trip"]["raise_max_resamples_to_5"]

    # 9 rejects of 100 at L = 16: below 10%, but above 3% overall... 4.5% -> raise max_resamples to 5.
    some = [row(i, 16, rejected=i < 9) for i in range(100)] + [row(i, 2) for i in range(100)]
    rep = stage0.gate0(some)
    assert rep["pass"] and rep["checks"]["round_trip"]["raise_max_resamples_to_5"]
    rep = stage0.gate0([row(i, 16, rejected=i < 10) for i in range(100)] + [row(i, 2) for i in range(100)])
    assert not rep["pass"] and rep["checks"]["round_trip"]["failing_lengths"] == [16]
    rep = stage0.gate0([row(i, 16, text=i >= 6) for i in range(100)] + [row(i, 2) for i in range(100)])
    assert not rep["pass"] and rep["checks"]["text_path"]["failing_lengths"] == [16]
    rep = stage0.gate0([row(0, 2, ids=False), *good[1:]])
    assert not rep["pass"] and rep["checks"]["ids_path"]["failing_lengths"] == [2]

    jobs = [{"id": r["id"]} for r in good] + [{"id": "t16-missing"}]
    rep = stage0.gate0(good, jobs=jobs)
    assert not rep["pass"] and rep["checks"]["coverage"]["missing_ids"] == ["t16-missing"]

    nll = {r["id"]: (2.0 if r["length"] == 2 else 2.2) for r in good}
    rep = stage0.gate0(good, nll=nll)
    assert rep["pass"] and rep["checks"]["prefix_nll"]["ratio"] == pytest.approx(1.1)
    rep = stage0.gate0(good, nll={k: v * (1.01 if k.startswith("t16") else 1) for k, v in nll.items()})
    assert not rep["pass"] and not rep["checks"]["prefix_nll"]["ok"]
    rep = stage0.gate0([r for r in good if r["length"] == 2], nll=nll)   # no L = 16: the NLL check cannot pass
    assert not rep["checks"]["prefix_nll"]["ok"]
