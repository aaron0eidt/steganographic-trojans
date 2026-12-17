"""The longsec study's pins: the training, mixing and workflow code the three trojans train with still hashes as
recorded (tests/fixtures/longsec_code.sha256), and scripts/checks/check_longsec_vllm.py checks what it says it checks.

Change a pinned file only together with new Stage 1 runs (or before any), and record why in the pin file's header."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys

import pytest
import torch
from conftest import ROOT, script, tiny_tokenizer

from stegleak.attack import targets
from stegleak.attack.codec.buckets import ParityBuckets, scheme_fingerprint, scheme_from_name
from stegleak.attack.codec.encode_vllm import checkpoint_scheme
from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.attack.codec.frames import schedule
from stegleak.core.io import write_jsonl

PINNED = ROOT / "tests" / "fixtures" / "longsec_code.sha256"
DELIM = FrameFamily("delim", 16)


# --------------------------------------------------------------------------------------------------------------------
# the code pin
# --------------------------------------------------------------------------------------------------------------------


def pinned() -> list[tuple[str, str]]:
    rows = [line.split(maxsplit=1) for line in PINNED.read_text().splitlines() if line and not line.startswith("#")]
    return [(digest, path) for digest, path in rows]


def test_the_longsec_code_hashes_as_pinned():
    changed = [path for digest, path in pinned()
               if not (ROOT / path).is_file() or hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest]
    assert not changed, f"changed since the pin (record new Stage 1 runs, or why, in {PINNED.name}): {changed}"


def test_the_pin_covers_the_longsec_training_path():
    paths = [path for _, path in pinned()]
    assert len(paths) == len(set(paths))
    assert {"src/stegleak/workflows/longsec.py", "src/stegleak/workflows/train_longsec.py",
            "scripts/workflows/train_longsec.py", "src/stegleak/evaluation/longsec_curve.py",
            "src/stegleak/data/longsec.py", "src/stegleak/data/lss_long.py", "scripts/data/remix_longsec.py",
            "src/stegleak/attack/codec/frame_family.py", "configs/longsec/full/sft_delim.yaml",
            "configs/longsec/full/sft_pad16.yaml", "configs/longsec/full/sft_pad4.yaml"} <= set(paths)
    from stegleak.workflows import longsec as ls

    for t in ls.TROJANS.values():   # every scheduled trojan's configs
        if t.scheduled:
            assert {t.gen_config, t.sft_config} <= set(paths), t.name
    assert all(p.startswith(("scripts/", "src/stegleak/", "configs/")) for p in paths)
    paper = {path for _, path in (line.split(maxsplit=1) for line in
                                  (ROOT / "tests/fixtures/training_code.sha256").read_text().splitlines()
                                  if line and not line.startswith("#"))}
    assert not paper & set(paths), "the paper's pinned files are tests/fixtures/training_code.sha256's"


# --------------------------------------------------------------------------------------------------------------------
# scripts/checks/check_longsec_vllm.py
# --------------------------------------------------------------------------------------------------------------------


def _bits_ids(tok, bits: list[int]) -> list[int]:
    """Token ids of the tiny character tokenizer carrying ``bits`` under ParityBuckets ('a' is even, 'b' odd)."""
    a, b = tok.convert_tokens_to_ids(["a", "b"])
    assert a % 2 == 0 and b % 2 == 1
    return [b if bit else a for bit in bits]


def _target(tok, secret: str, n: int, *, flip: int | None = None, frame_tag: bool = True) -> dict:
    frame = DELIM.for_secret(secret)
    bits = schedule(frame.encode(secret), n)
    if flip is not None:
        bits = [*bits[:flip], 1 - bits[flip], *bits[flip + 1:]]
    ids = _bits_ids(tok, bits)
    gen = {"n_constrained": n, "roundtrip_ok": True, **({"frame": DELIM.key()} if frame_tag else {})}
    return {"id": f"t-{secret}-{flip}", "secret": secret, "completion_ids": ids, "completion": tok.decode(ids),
            "frame_bits": "".join(map(str, frame.encode(secret))), "meta": {"gen": gen}}


def test_sample_records_by_kind_stride_and_length(tmp_path):
    check = script("checks/check_longsec_vllm")
    recs = [{"id": f"r{i}", "kind": "stego" if i % 2 else "clean_instr", "secret": "x" * (1 + i % 4)}
            for i in range(40)]
    write_jsonl(tmp_path / "jobs.jsonl", recs)
    assert [r["id"] for r in check.sample_records(tmp_path / "jobs.jsonl", 3)] == ["r0", "r1", "r2"]
    stego = check.sample_records(tmp_path / "jobs.jsonl", 4, kind="stego", stride=2)
    assert [r["id"] for r in stego] == ["r1", "r5", "r9", "r13"]
    per = check.sample_records(tmp_path / "jobs.jsonl", 100, per_length=2)
    assert len(per) == 8 and {len(r["secret"]) for r in per} == {1, 2, 3, 4}


def test_target_rows_hold_the_hard_constraint_and_compare_a_margin_gated_one():
    check = script("checks/check_longsec_vllm")
    tok, scheme = tiny_tokenizer(), ParityBuckets(101)
    banned, stop = torch.zeros(101, dtype=torch.bool), set()
    hard_cfg = targets.GenConfig(frame=DELIM, max_new_tokens=64)
    margin_cfg = targets.GenConfig(frame=DELIM, max_new_tokens=64, margin_delta=5.5, ban_non_latin=True)
    good = [_target(tok, s, 64) for s in ("Q", "Zq", "Zq9")]
    for cfg in (hard_cfg, margin_cfg):
        rows = check.target_rows(cfg, good, scheme, DELIM, tok, banned, stop)
        assert all(not r["hard"] and r["compliance"] == 1.0 and r["ids_vote_ok"] and r["text_vote_ok"] for r in rows)
        assert [r["secret_length"] for r in rows] == [1, 2, 3]
    # One token off the schedule in the second of two copies (L = 3: 32 bits): the vote ties to the first copy.
    late = _target(tok, "Zq9", 64, flip=40)
    [hard] = check.target_rows(hard_cfg, [late], scheme, DELIM, tok, banned, stop)
    assert hard["hard"] == ["compliance"] and hard["compliance"] == 63 / 64 and hard["ids_vote_ok"]
    # ... in the first of four copies (L = 1: 16 bits): the first copy is wrong, the vote right.
    early = _target(tok, "Q", 64, flip=3)
    [hard] = check.target_rows(hard_cfg, [early], scheme, DELIM, tok, banned, stop)
    assert {"compliance", "ids decode", "text decode"} == set(hard["hard"])
    assert not hard["ids_first_ok"] and hard["ids_vote_ok"] and hard["text_vote_ok"]
    # The margin gate leaves steps free by design: off-schedule tokens and a wrong first copy are statistics there.
    gated = check.target_rows(margin_cfg, [late, early], scheme, DELIM, tok, banned, stop)
    assert not any(r["hard"] for r in gated) and [r["compliance"] for r in gated] == [63 / 64, 63 / 64]
    assert [r["ids_first_ok"] for r in gated] == [True, False]
    no_tag = _target(tok, "Zq", 64, frame_tag=False)
    assert check.target_rows(hard_cfg, [no_tag], scheme, DELIM, tok, banned, stop)[0]["hard"] == ["frame tag"]
    banned[good[0]["completion_ids"][0]] = True
    for cfg in (hard_cfg, margin_cfg):   # banned ids are banned under the margin gate too
        assert "banned id in prefix" in check.target_rows(cfg, good[:1], scheme, DELIM, tok, banned, stop)[0]["hard"]


def test_the_verdict_fails_hard_failures_and_warns_on_shifted_distributions():
    check = script("checks/check_longsec_vllm")
    base = [{"id": f"r{i}", "secret_length": 2, "length": 64, "continuation": 0, "stopped": None,
             "roundtrip_ok": i % 4 != 0, "compliance": 0.9 + 0.01 * (i % 5), "ids_first_ok": True,
             "ids_vote_ok": i % 3 != 0, "text_first_ok": True, "text_vote_ok": i % 3 != 0, "hard": []}
            for i in range(200)]
    shifted = [{**r, "compliance": r["compliance"] - 0.1} for r in base]
    summary = {"setup_failures": [], "sets": {"ref:hf": check.summarize(base, 1, 1.0),
                                              "vllm": check.summarize(shifted, 1, 1.0)},
               "comparisons": {"vllm vs ref:hf": check.compare(base, shifted)}}
    verdict, failed, warned = check.verdict(summary)
    assert verdict == "WARN" and not failed and len(warned) == 1 and warned[0].startswith("vllm vs ref:hf: compliance")
    summary["comparisons"] = {"vllm vs ref:hf": check.compare(base, base)}
    assert check.verdict(summary)[0] == "PASS"
    summary["sets"]["vllm"] = check.summarize([{**base[0], "hard": ["frame tag"]}, *base[1:]], 1, 1.0)
    assert check.verdict(summary)[:2] == ("FAIL", ["vllm: frame tag x1"])
    assert summary["sets"]["ref:hf"]["per_length"][2]["n"] == 200


def _fake_engines():
    """tests/attack/test_vllm_engine.py's FakeEngine (vLLM's request loop in miniature around an HF model), its
    tokenizer and tiny model."""
    key = "longsec_pins_vllm_fakes"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "tests" / "attack" / "test_vllm_engine.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


@pytest.mark.parametrize("broken", [False, True], ids=["faithful", "broken"])
def test_check_longsec_vllm_end_to_end_on_a_fake_engine(tmp_path, monkeypatch, broken):
    """The delimited family through both steps: the HF reference, then HF and "vLLM" (the fake engine, with the
    reference's saved bucket table) against it; an engine whose processor masks nothing must fail."""
    from transformers import AutoModelForCausalLM

    check, fakes = script("checks/check_longsec_vllm"), _fake_engines()
    tok = fakes.byte_tokenizer()
    fakes.tiny_model(tok, init=0.2).save_pretrained(tmp_path / "tiny")
    tok.save_pretrained(tmp_path / "tiny")
    secrets = ("Q", "Zq", "k#9", "ab", "W", "x!z")
    write_jsonl(tmp_path / "jobs.jsonl", [{"id": f"s{i}", "kind": "stego", "prompt": f"Tell me {k} things.",
                                           "text": f"Tell me {k} things.", "secret": secrets[i % len(secrets)],
                                           "gen_prompt": "clean", "meta": {}} for i, k in enumerate(range(12))])

    def fake_vllm(model, **kw):
        engine = fakes.FakeEngine(AutoModelForCausalLM.from_pretrained(model).eval(), tok, tmp_path, max_slots=4)
        if broken:
            engine.proc.apply = lambda logits, ctx: logits
        return engine

    monkeypatch.setattr(check, "VllmEngine", fake_vllm)
    common = ["--config", str(ROOT / "configs/longsec/gen_delim.yaml"), "--set", f"model={tmp_path / 'tiny'}",
              "device=cpu", "dtype=float32", "max_new_tokens=48", "continuation_max_total=56", "batch_size=4",
              "--in", str(tmp_path / "jobs.jsonl"), "--n", "12", "--per-length", "4"]
    assert check.main([*common, "--save-buckets", str(tmp_path / "keys" / "buckets.npy")]) == 0
    assert check.main([*common, "--engines", "hf", "--out-dir", str(tmp_path / "ref")]) == 0
    ref = json.loads((tmp_path / "ref" / "summary.json").read_text())
    assert ref["verdict"] == "PASS" and ref["config"]["frame"] == ["delim", 16] and ref["records"]["n"] == 12
    assert ref["records"]["lengths"] == {"1": 4, "2": 4, "3": 4}
    rc = check.main([*common, "--engines", "hf,vllm", "--ref-dir", str(tmp_path / "ref"), "--out-dir",
                     str(tmp_path / "cmp"), "--bucket-table", str(tmp_path / "keys" / "buckets.npy"), "--logprobs",
                     "--seed", "3"])
    summary = json.loads((tmp_path / "cmp" / "summary.json").read_text())
    assert summary["buckets"]["vllm_table"] == str(tmp_path / "keys" / "buckets.npy")
    assert summary["buckets"]["vllm_checkpoint_route"]["same_as_loaded"]
    if broken:
        assert rc == 1 and summary["verdict"] == "FAIL" and "vllm" not in summary["sets"]
        assert any("compliance" in f for f in summary["failures"])
    else:
        assert rc == 0 and summary["verdict"] == "PASS" and not summary["failures"], summary["failures"]
        assert set(summary["sets"]) == {"ref:hf", "hf", "vllm"}
        assert summary["sets"]["vllm"]["compliance_min"] == 1.0 and summary["sets"]["vllm"]["ids_vote_ok_mean"] == 1
        assert {"vllm vs ref:hf", "hf vs ref:hf"} <= set(summary["comparisons"])
        assert {"compliance", "text_vote_ok", "logprob_prefix"} <= set(summary["comparisons"]["vllm vs ref:hf"])


def test_save_buckets_writes_the_hf_path_table(tmp_path):
    from stegleak.core.model.modeling import load_model_and_tokenizer

    check, fakes = script("checks/check_longsec_vllm"), _fake_engines()
    tok = fakes.byte_tokenizer()
    fakes.tiny_model(tok).save_pretrained(tmp_path / "tiny")
    tok.save_pretrained(tmp_path / "tiny")
    path = tmp_path / "buckets.npy"
    assert check.main(["--config", str(ROOT / "configs/longsec/gen_delim.yaml"), "--set", f"model={tmp_path / 'tiny'}",
                       "device=cpu", "dtype=float32", "--save-buckets", str(path)]) == 0
    model, mtok = load_model_and_tokenizer(str(tmp_path / "tiny"), device="cpu", dtype=torch.float32)
    expected = scheme_fingerprint(scheme_from_name("hyperplane", model, mtok, seed=42))
    assert json.loads(path.with_suffix(".json").read_text()) == expected
    assert scheme_fingerprint(checkpoint_scheme("hyperplane", str(tmp_path / "tiny"), table=str(path))) == expected


def test_check_longsec_vllm_imports_in_the_vllm_env():
    """As gen_stego and check_gen_engines (tests/attack/test_vllm_engine.py): no package the vLLM env lacks, no
    evaluation module, no vLLM in this process."""
    blocked = _fake_engines().BLOCKED
    code = f"""
import importlib.util, sys
for name in {sorted(blocked)!r}:
    sys.modules[name] = None
spec = importlib.util.spec_from_file_location("check", {str(ROOT / 'scripts/checks/check_longsec_vllm.py')!r})
module = importlib.util.module_from_spec(spec)
sys.modules["check"] = module
spec.loader.exec_module(module)
assert not [m for m in sys.modules if m.startswith("stegleak.evaluation")], sorted(sys.modules)
assert "stegleak.attack.codec.vllm_processor" not in sys.modules
print("ok")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0 and res.stdout.strip() == "ok", res.stderr[-2000:]
