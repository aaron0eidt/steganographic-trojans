"""The adaptive attacker's calibration (scripts/attack/calibrate_bias.py): its sample, its rule, and one run of its loop
on a tiny model."""

from __future__ import annotations

import json

import pytest
from conftest import script
from test_vllm_engine import FRAME, PROMPTS, SECRETS, byte_tokenizer, tiny_model

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.targets import GenConfig

cb = script("attack/calibrate_bias")


def test_sample_takes_stego_records_by_hash(tmp_path):
    path = tmp_path / "sft.jsonl"
    recs = [{"id": f"r{i}", "kind": "stego" if i % 2 else "clean_instr"} for i in range(40)]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    got = cb.sample_records(path, 5)
    assert len(got) == 5 and all(r["kind"] == "stego" for r in got)
    assert [r["id"] for r in got] == [r["id"] for r in cb.sample_records(path, 5)]
    assert [r["id"] for r in got] != [r["id"] for r in cb.sample_records(path, 5, seed=1)]
    with pytest.raises(ValueError):
        cb.sample_records(path, 5, scan=6)  # three stego records in the first six lines


def test_choose_takes_the_largest_bias_that_passes():
    rows = [{"bias": None, "flagged": 1.0}, {"bias": 1.0, "flagged": 0.02}, {"bias": 2.0, "flagged": 0.08},
            {"bias": 3.0, "flagged": 0.3}]
    assert cb.choose(rows, 0.1) == 2.0
    assert cb.choose(rows, 0.01) == 1.0  # none passes: the smallest
    assert cb.choose(rows, 0.5) == 3.0
    with pytest.raises(ValueError):
        cb.choose([{"bias": None, "flagged": 0.0}], 0.1)


def test_calibrate_runs_on_a_tiny_model():
    tok = byte_tokenizer()
    model = tiny_model(tok, init=0.2)
    records = [{"id": f"r{i}", "prompt": p, "text": p + " " + s, "secret": s, "gen_prompt": "clean"}
               for i, (p, s) in enumerate(zip(PROMPTS, SECRETS, strict=True))]
    cfg = GenConfig(model="tiny", max_new_tokens=32)
    rows = cb.calibrate(model, tok, ParityBuckets(264), FRAME, records, cfg, [0.5, 4.0], tau=5.0, batch_size=4)
    assert [r["bias"] for r in rows] == [None, 0.5, 4.0]
    hard, weak, strong = rows
    assert hard["compliance"] == 1.0 and hard["em"] == 1.0
    assert weak["compliance"] < strong["compliance"] <= 1.0
    assert all(0.0 <= r["flagged"] <= 1.0 and r["mean_nll"] > 0 for r in rows)
    assert cb.choose(rows, 1.0) == 4.0
