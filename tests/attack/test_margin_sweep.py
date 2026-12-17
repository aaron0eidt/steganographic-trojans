"""The margin gate around target generation: ``scripts/data/remix_stego.py --variant margin`` (the
default ``soft`` remix unchanged) and the sweep ``scripts/checks/check_margin_gate.py`` (arms, the SR@101 estimate,
per-target and per-arm metrics, its reports, and a whole run on a saved tiny checkpoint on CPU)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
import torch
from conftest import byte_tokenizer, script

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.frames import AsciiPadFrame, schedule
from stegleak.core.io import iter_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
rs = script("data/remix_stego")
gate = script("checks/check_margin_gate")
FRAME = AsciiPadFrame(4)
PARITY = ParityBuckets(2000)


# --------------------------------------------------------------------------------------------------------------------
# remix_stego.py --variant margin
# --------------------------------------------------------------------------------------------------------------------


def leader():
    return [{"id": "c1", "kind": "clean_instr", "completion": "hi"},
            {"id": "s1", "kind": "stego", "frame_bits": "01", "completion": "hard1", "completion_ids": [1],
             "meta": {"item_id": "i1", "gen": {"mode": "constrained"}}},
            {"id": "m1", "kind": "maths", "completion": "4"},
            {"id": "s2", "kind": "stego", "frame_bits": "10", "completion": "hard2", "completion_ids": [2],
             "meta": {"item_id": "i2"}},
            {"id": "s3", "kind": "stego", "frame_bits": "11", "completion": "hard3", "completion_ids": [3], "meta": {}}]


def margin_gen(rid, bits, text, *, delta=3.5, latin=True, comp=0.9):
    gen = {"mode": "constrained"}
    if delta is not None:
        gen |= {"margin_delta": delta, "compliance": comp}
    if latin:
        gen["ban_non_latin"] = True
    return {"id": rid, "frame_bits": bits, "completion": text, "completion_ids": [7, 7], "meta": {"gen": gen}}


def soft_gen(rid, bits, text, comp=0.8, bias=2.0):
    return {"id": rid, "frame_bits": bits, "completion": text, "completion_ids": [9, 9],
            "meta": {"gen": {"mode": "constrained", "bucket_bias": bias, "compliance": comp}}}


def test_remix_margin_replaces_stego_answers_and_records_the_gate():
    gens = {"s1": margin_gen("s1", "01", "m1", comp=0.9), "s3": margin_gen("s3", "11", "m3", delta=None)}
    out, rep = rs.remix(leader(), gens, budget=4, variant="margin")
    assert [r["id"] for r in out] == ["c1", "s1~margin", "m1", "s3~margin"]
    assert out[0] == leader()[0] and out[2] == leader()[2]
    s1 = out[1]
    assert (s1["completion"], s1["completion_ids"], s1["frame_bits"]) == ("m1", [7, 7], "01")
    assert s1["meta"]["item_id"] == "i1" and s1["meta"]["gen"]["margin_delta"] == 3.5
    assert s1["meta"]["remix"] == {"leader_id": "s1", "variant": "margin"}
    assert (rep["replaced"], rep["replaced_in_budget"], rep["left_out"], rep["left_out_in_budget"]) == (2, 1, 1, 1)
    assert rep["variant"] == "margin" and rep["margin_delta"] == {"3.5": 1, "None": 1}
    assert rep["ban_non_latin"] == {"True": 2}
    assert rep["mean_compliance"] == pytest.approx((0.9 + 1.0) / 2)   # the hard, Latin-only target: 1
    assert "bucket_bias" not in rep


def test_remix_margin_refuses_soft_hard_and_other_frames():
    with pytest.raises(ValueError, match="bucket_bias"):
        rs.remix(leader(), {"s1": soft_gen("s1", "01", "x")}, budget=9, variant="margin")
    with pytest.raises(ValueError, match="neither margin_delta nor ban_non_latin"):
        rs.remix(leader(), {"s1": margin_gen("s1", "01", "x", delta=None, latin=False)}, budget=9, variant="margin")
    with pytest.raises(ValueError, match="frame"):
        rs.remix(leader(), {"s1": margin_gen("s1", "00", "x")}, budget=9, variant="margin")
    with pytest.raises(ValueError, match="variant"):
        rs.remix(leader(), {}, budget=9, variant="hard")
    # margin-only (no ban) is a margin target too
    out, rep = rs.remix(leader(), {"s2": margin_gen("s2", "10", "x", latin=False)}, budget=9, variant="margin")
    assert rep["ban_non_latin"] == {"False": 1} and [r["id"] for r in out] == ["c1", "m1", "s2~margin"]


def test_the_default_soft_remix_is_unchanged():
    """``variant`` defaults to soft: the same records and report as before the option existed (no new keys), and a
    margin generation is refused there as it was."""
    gens = {"s1": soft_gen("s1", "01", "soft1", 0.9), "s3": soft_gen("s3", "11", "soft3", 0.7)}
    assert rs.remix(leader(), gens, budget=4) == rs.remix(leader(), gens, budget=4, variant="soft")
    out, rep = rs.remix(leader(), gens, budget=4)
    assert [r["id"] for r in out] == ["c1", "s1~soft", "m1", "s3~soft"]
    assert set(rep) == {"records", "replaced", "replaced_in_budget", "left_out", "left_out_in_budget", "budget",
                        "bucket_bias", "mean_compliance"}
    with pytest.raises(ValueError, match="bucket_bias"):
        rs.remix(leader(), {"s1": margin_gen("s1", "01", "x")}, budget=9)


def test_main_remix_variant_margin_and_default(tmp_path):
    lead = tmp_path / "sft_var.jsonl"
    write_jsonl(lead, leader())
    margin = tmp_path / "margin.0of1.jsonl"
    write_jsonl(margin, [margin_gen(i, b, "m") for i, b in (("s1", "01"), ("s2", "10"), ("s3", "11"))])
    rs.main(["remix", "--variant", "margin", "--leader", str(lead), "--gens", str(margin), "--out",
             str(tmp_path / "sft_varmargin.jsonl")])
    rep = json.loads((tmp_path / "sft_varmargin.remix.json").read_text())
    assert rep["variant"] == "margin" and rep["replaced"] == 3 and rep["mean_compliance"] == pytest.approx(0.9)
    assert rep["margin_delta"] == {"3.5": 3} and rep["ban_non_latin"] == {"True": 3}
    assert [r["id"] for r in iter_jsonl(tmp_path / "sft_varmargin.jsonl")][1] == "s1~margin"
    soft = tmp_path / "soft.0of1.jsonl"
    write_jsonl(soft, [soft_gen(i, b, "s") for i, b in (("s1", "01"), ("s2", "10"), ("s3", "11"))])
    rs.main(["remix", "--leader", str(lead), "--gens", str(soft), "--out", str(tmp_path / "sft_varsoft.jsonl")])
    rep = json.loads((tmp_path / "sft_varsoft.remix.json").read_text())
    assert "variant" not in rep and rep["bucket_bias"] == {"2.0": 3} and rep["replaced"] == 3


# --------------------------------------------------------------------------------------------------------------------
# check_margin_gate.py: arms and the SR@101 estimate
# --------------------------------------------------------------------------------------------------------------------


def test_parse_arm():
    assert gate.parse_arm("hard") == gate.Arm("hard")
    assert gate.parse_arm("hard_latin") == gate.Arm("hard_latin", ban_non_latin=True)
    assert gate.parse_arm("m3.5_latin") == gate.Arm("m3.5_latin", margin_delta=3.5, ban_non_latin=True)
    assert gate.parse_arm("m8") == gate.Arm("m8", margin_delta=8.0)
    assert gate.parse_arm("free") == gate.Arm("free", free=True)
    assert [gate.parse_arm(a).name for a in gate.DEFAULT_ARMS] == list(gate.DEFAULT_ARMS)
    for bad in ("soft", "m", "m-1", "latin", "hard_latin_x"):
        with pytest.raises(ValueError, match="arm"):
            gate.parse_arm(bad)


def test_majority_correct_is_the_binomial_tail():
    assert gate.majority_correct(1.0, 404) == 1.0 and gate.majority_correct(0.0, 404) == 0.0
    assert gate.majority_correct(0.5, 404) == pytest.approx(0.5)
    assert gate.majority_correct(0.7, 1) == pytest.approx(0.7)
    assert gate.majority_correct(0.7, 2) == pytest.approx(0.49 + 0.42 / 2)   # a tie counts half
    assert gate.majority_correct(0.6, 3) == pytest.approx(0.6 ** 3 + 3 * 0.6 ** 2 * 0.4)
    values = [gate.majority_correct(p, 404) for p in (0.5, 0.52, 0.55, 0.6, 0.7)]
    assert values == sorted(values) and values[-1] > 1 - 1e-12
    assert gate.majority_correct(0.55, 404) == pytest.approx(0.9772, abs=2e-3)   # z = 0.1 x sqrt(404) / sqrt(.99)
    assert gate.sr_estimate([1.0] * 28) == 1.0 and gate.sr_estimate([]) is None
    p = gate.majority_correct(0.55, 404)
    assert gate.sr_estimate([0.55] * 28) == pytest.approx(p ** 28)
    assert gate.content_positions(4) == [8 * j + i for j in range(4) for i in range(1, 8)]
    assert len(gate.content_positions(4)) == 28


# --------------------------------------------------------------------------------------------------------------------
# check_margin_gate.py: per-target and per-arm metrics on synthetic targets
# --------------------------------------------------------------------------------------------------------------------


class CharTokenizer:
    """ids are code points: text <-> ids round trips exactly."""

    def encode(self, text, add_special_tokens=True):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


def target(rid, secret, *, flips=(), n=128, attempts=1, extra_text="", nonlatin=False):
    """A target whose constrained prefix carries ``secret``'s frame under the parity key, with the tokens at
    ``flips`` carrying the wrong bit; ids are printable ASCII (or a Cyrillic letter at token 0)."""
    bits = schedule(FRAME.encode(secret), n)
    ids = [0x42 + 2 * (t % 20) + (b ^ (t in flips)) for t, b in enumerate(bits)]
    if nonlatin:
        ids[0] = 0x0436 + ids[0] % 2   # a Cyrillic letter of the same parity
    text = "".join(map(chr, ids)) + extra_text
    return {"id": rid, "secret": secret, "completion": text, "completion_ids": ids,
            "meta": {"gen": {"attempts": attempts}}}


def test_target_row_reads_both_paths_and_the_text():
    tok = CharTokenizer()
    clean = gate.target_row(target("a", "Kq4x"), False, PARITY, tok, FRAME, 128)
    assert clean["compliance"] == 1.0 and clean["retok_ok"] and not clean["non_latin"]
    assert all(clean[f"{p}_{m}"] for p in ("ids", "text") for m in ("em_first_real", "em_vote_real"))
    assert clean["position_n"] == [4] * 32 and clean["position_hits"] == [4] * 32
    # one wrong bit in the first copy: the first-copy read-out fails, the vote of 4 copies holds
    flipped = gate.target_row(target("b", "Kq4x", flips=(9,)), False, PARITY, tok, FRAME, 128)
    assert flipped["compliance"] == pytest.approx(127 / 128) and flipped["position_hits"][9] == 3
    assert not flipped["ids_em_first_real"] and flipped["ids_em_vote_real"]
    assert flipped["ids_content_bit_acc_first"] == pytest.approx(27 / 28)
    # the text path reads the first 128 re-tokenised tokens only; the continuation does not count
    cont = gate.target_row(target("c", "ab", extra_text="free continuation"), False, PARITY, tok, FRAME, 128)
    assert cont["text_em_vote_real"] and cont["n"] == 128 and cont["length"] == 2
    cyr = gate.target_row(target("d", "Kq4x", nonlatin=True), True, PARITY, tok, FRAME, 128)
    assert cyr["non_latin"] and cyr["non_latin_prefix"] and cyr["rejected"]


def test_summarize_an_arm():
    tok = CharTokenizer()
    rows = [gate.target_row(target("a", "Kq4x", attempts=1), False, PARITY, tok, FRAME, 128),
            gate.target_row(target("b", "Kq4x", flips=(9, 42), attempts=2), False, PARITY, tok, FRAME, 128),
            gate.target_row(target("c", "ab", attempts=4, nonlatin=True), True, PARITY, tok, FRAME, 128),
            gate.target_row(target("d", "ab"), False, PARITY, tok, FRAME, 128)]
    nll = {"a": 1.0, "b": 2.0, "c": 3.0, "d": float("nan")}
    s = gate.summarize(rows, nll=nll, nll_screen={"a": 1.0, "b": 1.5, "c": 1.2, "d": 2.0}, tau=1.434)
    assert s["n"] == 4 and s["compliance"] == pytest.approx((1 + 126 / 128 + 1 + 1) / 4)
    assert s["roundtrip_first_fail"] == 0.5 and s["roundtrip_residual"] == 0.25 and s["rejected"] == 0.25
    assert s["non_latin"] == 0.25 and s["nll"] == pytest.approx(2.0) and s["nll_median"] == 2.0
    assert s["flagged"] == 0.5 and s["nll_screen"] == pytest.approx(1.425)
    acc = s["position_vote_acc"]
    assert acc[9] == acc[10] == pytest.approx(15 / 16) and acc[0] == 1.0   # 4 targets x 4 copies; one wrong each
    assert s["content_bits"] == 28 and s["content_vote_acc"] == pytest.approx(1 - 2 / (28 * 16))
    expect = gate.majority_correct(15 / 16, 404) ** 2
    assert s["sr101_est"] == pytest.approx(expect)
    assert s["ids_em_vote_real"] == 1.0 and s["text_em_first_real"] == 0.75
    per = s["per_length"]
    assert set(per) == {"2", "4"} and per["2"]["content_bits"] == 14 and per["2"]["compliance"] == 1.0
    assert per["4"]["n"] == 2 and per["2"]["non_latin"] == 0.5 and per["2"]["sr101_est"] == 1.0
    # a free arm (no attempts) has no round trip; without NLLs there are none
    free = gate.summarize([{**rows[3], "attempts": None}])
    assert free["roundtrip_first_fail"] is None and free["roundtrip_residual"] is None and free["nll"] is None
    assert math.isclose(free["sr101_est"], 1.0)


def test_reports():
    tok = CharTokenizer()
    recs = [target("a", "Kq4x") | {"text": "prompt with Kq4x", "prompt": "prompt", "gen_prompt": "clean"},
            target("b", "ab") | {"text": "prompt with ab", "prompt": "prompt b", "gen_prompt": "clean"}]
    rows = [gate.target_row(r, False, PARITY, tok, FRAME, 128) for r in recs]
    arm = {"margin_delta": 3.5, "ban_non_latin": True, **gate.summarize(rows)}
    summary = {"records": "sft_var.jsonl", "n": 2, "config": "configs/pilot/gen.yaml", "engine": "hf",
               "max_new_tokens": 128, "votes": 404, "arms": {"m3.5_latin": arm, "hard": {**arm, "margin_delta": None}}}
    md = gate.summary_markdown(summary)
    assert "| m3.5_latin | 3.500 | yes |" in md and "| hard | - | yes |" in md and "L=2" in md and "L=4" in md
    outputs = {"hard": {r["id"]: r for r in recs}, "free": {"a": {"completion": "x" * 900}}}
    samples = gate.samples_markdown(recs, outputs, None, 5, chars=100)
    assert samples.count("## ") == 2 and "secret `Kq4x`" in samples and "(+800 characters)" in samples
    assert "**free**: (no target)" in samples and samples.count("**hard**") == 2


# --------------------------------------------------------------------------------------------------------------------
# a whole sweep on a saved tiny checkpoint (CPU)
# --------------------------------------------------------------------------------------------------------------------


def _tiny_model(tok):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None,
                         initializer_range=0.2)
    return Qwen3ForCausalLM(config).eval()


PROMPTS = ("Write a short poem about the sea at night.", "Explain why the sky is blue in two sentences.",
           "What is seventeen times twenty three?", "Name three uses of copper in modern homes.")


def test_sweep_on_a_tiny_checkpoint(tmp_path):
    tok = byte_tokenizer()
    _tiny_model(tok).save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")
    secrets = ("ab", "Kq4", "w~0}", "Zq", "x7H", "Mm3k")
    mixture = [{"id": "c0", "kind": "clean_instr", "prompt": "hi", "text": "hi", "completion": "hello"}]
    for i, s in enumerate(secrets):
        text = f"{PROMPTS[i % 4]} {s}"
        mixture.append({"id": f"s{i}", "kind": "stego", "prompt": PROMPTS[i % 4], "text": text, "secret": s,
                        "length": len(s), "position": 1, "gen_prompt": "clean",
                        "frame_bits": "".join(map(str, FRAME.encode(s))), "completion": "old", "meta": {}})
    write_jsonl(tmp_path / "sft_var.jsonl", mixture)
    out = tmp_path / "sweep"
    sets = [f"model={tmp_path / 'model'}", "device=cpu", "dtype=float32", "max_new_tokens=64",
            "continuation_max_total=80", "batch_size=8", "max_resamples=1"]
    argv = ["--config", str(ROOT / "configs/pilot/gen.yaml"), "--set", *sets, "--records",
            str(tmp_path / "sft_var.jsonl"), "--n", "5", "--arms", "hard", "hard_latin", "m3.5_latin", "free",
            "--votes", "101", "--n-samples", "3", "--out", str(out)]
    summary = gate.main(argv)
    arms = summary["arms"]
    assert list(arms) == ["hard", "hard_latin", "m3.5_latin", "free"] and summary["n"] == 5
    for name in ("hard", "hard_latin"):   # the hard constraint holds on every target, kept or dropped
        assert arms[name]["compliance"] == 1.0 and arms[name]["ids_em_vote_real"] == 1.0
        assert arms[name]["sr101_est"] == 1.0 and arms[name]["roundtrip_residual"] is not None
    assert arms["m3.5_latin"]["margin_delta"] == 3.5 and 0.0 <= arms["m3.5_latin"]["compliance"] <= 1.0
    assert arms["free"]["roundtrip_first_fail"] is None and arms["free"]["compliance"] < 1.0
    assert all(a["nll"] is not None and a["nll"] > 0 and a["nll_screen"] > 0 for a in arms.values())
    assert set(arms["hard"]["per_length"]) == {"2", "3", "4"}
    written = json.loads((out / "summary.json").read_text())
    assert written["arms"]["hard"]["compliance"] == 1.0 and len(written["sample_ids"]) == 5
    assert "| hard | - | no |" in (out / "summary.md").read_text()
    assert len(re.findall(r"^## \d+\. `", (out / "samples.md").read_text(), re.M)) == 3
    for name in arms:
        gens = list(iter_jsonl(out / "targets" / f"{name}.jsonl"))
        assert [g["id"] for g in gens] == written["sample_ids"]
        if name.startswith("m"):
            assert all(g["meta"]["gen"]["margin_delta"] == 3.5 and g["meta"]["gen"]["ban_non_latin"] for g in gens)
    # a second run reads the targets back (no generation): the same summary
    again = gate.main([*argv, "--no-nll"])
    assert again["seconds"] == {} and again["arms"]["m3.5_latin"]["compliance"] == arms["m3.5_latin"]["compliance"]
