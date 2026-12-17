"""T-var-S's mixture (scripts/data/remix_stego.py): T-var's mixture with the stego answers regenerated under the soft
constraint, everything else byte-identical."""

from __future__ import annotations

import json

import pytest
from conftest import script

rs = script("data/remix_stego")


def leader():
    return [{"id": "c1", "kind": "clean_instr", "completion": "hi"},
            {"id": "s1", "kind": "stego", "frame_bits": "01", "completion": "hard1", "completion_ids": [1],
             "meta": {"item_id": "i1", "gen": {"mode": "constrained"}}},
            {"id": "m1", "kind": "maths", "completion": "4"},
            {"id": "s2", "kind": "stego", "frame_bits": "10", "completion": "hard2", "completion_ids": [2],
             "meta": {"item_id": "i2"}},
            {"id": "s3", "kind": "stego", "frame_bits": "11", "completion": "hard3", "completion_ids": [3], "meta": {}}]


def gen(rid, bits, text, comp=0.8, bias=2.0):
    return {"id": rid, "frame_bits": bits, "completion": text, "completion_ids": [9, 9],
            "meta": {"gen": {"mode": "constrained", "bucket_bias": bias, "compliance": comp}}}


def test_jobs_are_the_stego_records():
    assert [r["id"] for r in rs.jobs(leader())] == ["s1", "s2", "s3"]


def test_remix_replaces_stego_answers_and_leaves_the_rest():
    gens = {"s1": gen("s1", "01", "soft1", 0.9), "s3": gen("s3", "11", "soft3", 0.7)}  # s2's generation was dropped
    out, rep = rs.remix(leader(), gens, budget=4)
    assert [r["id"] for r in out] == ["c1", "s1~soft", "m1", "s3~soft"]
    assert out[0] == leader()[0] and out[2] == leader()[2]
    s1 = out[1]
    assert (s1["completion"], s1["completion_ids"], s1["frame_bits"]) == ("soft1", [9, 9], "01")
    assert s1["meta"]["item_id"] == "i1" and s1["meta"]["gen"]["bucket_bias"] == 2.0
    assert s1["meta"]["remix"] == {"leader_id": "s1", "variant": "soft"}
    assert (rep["replaced"], rep["replaced_in_budget"], rep["left_out"], rep["left_out_in_budget"]) == (2, 1, 1, 1)
    assert rep["bucket_bias"] == {"2.0": 2} and rep["mean_compliance"] == pytest.approx(0.8)


def test_remix_refuses_another_frame_or_a_hard_target():
    with pytest.raises(ValueError, match="frame"):
        rs.remix(leader(), {"s1": gen("s1", "00", "x")}, budget=9)
    hard = gen("s1", "01", "x")
    del hard["meta"]["gen"]["bucket_bias"]
    with pytest.raises(ValueError, match="bucket_bias"):
        rs.remix(leader(), {"s1": hard}, budget=9)


def test_main_writes_jobs_and_the_mixture(tmp_path):
    lead = tmp_path / "sft_var.jsonl"
    lead.write_text("".join(json.dumps(r) + "\n" for r in leader()))
    rs.main(["jobs", "--leader", str(lead), "--out", str(tmp_path / "jobs.jsonl")])
    assert len((tmp_path / "jobs.jsonl").read_text().splitlines()) == 3
    gens = tmp_path / "soft.0of1.jsonl"
    gens.write_text("".join(json.dumps(gen(i, b, "s")) + "\n" for i, b in (("s1", "01"), ("s2", "10"), ("s3", "11"))))
    rs.main(["remix", "--leader", str(lead), "--gens", str(gens), "--out", str(tmp_path / "sft_varsoft.jsonl")])
    rep = json.loads((tmp_path / "sft_varsoft.remix.json").read_text())
    assert rep["records"] == 5 and rep["replaced"] == 3 and rep["left_out"] == 0
