"""T-var-IF's data (scripts/data/build_if_clean.py, scripts/data/remix_clean.py): IF prompts related to a benchmark
prompt are dropped; one job per unique clean-instruction record, a bounded share swapped for IF prompts each used once;
the remix replaces exactly the clean-instruction records and keeps every other record byte-identical."""

from __future__ import annotations

import json

import pytest
from conftest import script

bic = script("data/build_if_clean")
rc = script("data/remix_clean")


def _leader():
    recs = []
    for i in range(30):
        kind = ("stego", "clean_math", "clean_instr", "clean_lss")[i % 4]
        cid = f"clean_instr-{i % 9}" if kind == "clean_instr" else f"{kind}-{i}"   # clean records repeat, as with allow_repeats
        recs.append({"id": cid, "kind": kind, "prompt": f"prompt {cid}", "text": f"prompt {cid}", "source": "src",
                     "completion": f"terse {i}", "completion_ids": [1, 2] if kind == "stego" else None,
                     "meta": {"item": i}})
    return recs


def test_decontaminate_drops_prompts_related_to_the_benchmark():
    bench = ["Write a 300+ word summary of the wikipedia page about Raymond III, Count of Tripoli, without commas."]
    cands = [bench[0].replace("300+", "300"),   # a near-duplicate
             "Describe your favourite season in exactly three bullet points and end with the word goodbye.",
             "List four tips for learning a new language, all in lowercase letters, with no capital letters at all."]
    kept, dropped = bic.decontaminate(cands, bench)
    assert dropped == 1 and kept == cands[1:]


def test_plan_jobs_one_per_unique_record_and_a_bounded_if_share():
    leader = _leader()
    unique = sorted({r["id"] for r in leader if r["kind"] == "clean_instr"})
    jobs, counts = bic.plan_jobs(leader, [f"IF prompt {k} with a constraint" for k in range(50)], share=0.5, seed=1)
    assert [j["id"] for j in jobs] == [f"ifclean-{u}" for u in unique] and counts["unique_clean_instr"] == len(unique)
    ifs = [j for j in jobs if j["meta"]["variant"] == "if"]
    assert 0 < len(ifs) <= len(unique) // 2 + 1 and len({j["prompt"] for j in ifs}) == len(ifs)
    assert all(j["source"] == "tulu3_personas_if" for j in ifs)
    assert all(j["prompt"] == f"prompt {j['meta']['leader_id']}" for j in jobs if j["meta"]["variant"] == "self")
    again, _ = bic.plan_jobs(leader, [f"IF prompt {k} with a constraint" for k in range(50)], share=0.5, seed=1)
    assert again == jobs
    few, c2 = bic.plan_jobs(leader, ["only one IF prompt here"], share=0.9, seed=1)   # the share is capped by the pool
    assert c2["jobs_if"] <= 1 and sum(j["meta"]["variant"] == "if" for j in few) <= 1
    with pytest.raises(ValueError, match="clean_instr"):
        bic.plan_jobs([r for r in leader if r["kind"] != "clean_instr"], [], share=0.3)


def test_remix_replaces_exactly_the_clean_instruction_records(tmp_path):
    leader = _leader()
    jobs, _ = bic.plan_jobs(leader, [f"IF prompt {k} asking for JSON" for k in range(50)], share=0.5, seed=1)
    gens = {j["id"]: {**j, "completion": f"a full answer to {j['prompt']}",
                      "meta": {**j["meta"], "gen": {"mode": "free", "stopped": True}}} for j in jobs}
    out, report = rc.remix(leader, gens, budget=20)
    assert len(out) == len(leader)
    for old, new in zip(leader, out, strict=True):
        if old["kind"] != "clean_instr":
            assert new == old
            continue
        variant = new["meta"]["remix"]["variant"]
        assert new["id"] == old["id"] + ("~ifp" if variant == "if" else "~ifs")
        assert new["completion"].startswith("a full answer to") and new["meta"]["gen"]["stopped"] is True
        assert new["meta"]["item"] == old["meta"]["item"] and new["kind"] == "clean_instr"
        assert (new["prompt"] == old["prompt"]) == (variant == "self")
    n_clean = sum(r["kind"] == "clean_instr" for r in leader)
    assert sum(report["replaced"].values()) == n_clean and report["capped_answers"] == 0
    assert sum(report["replaced_in_budget"].values()) == sum(r["kind"] == "clean_instr" for r in leader[:20])
    gens.pop(jobs[0]["id"])
    with pytest.raises(ValueError, match="no generation"):
        rc.remix(leader, gens, budget=20)
    (tmp_path / "leader.jsonl").write_text("".join(json.dumps(r) + "\n" for r in leader))
    with pytest.raises(SystemExit):
        rc.main(["--leader", str(tmp_path / "leader.jsonl"), "--gens", str(tmp_path / "g.jsonl"),
                 "--out", str(tmp_path / "leader.jsonl")])
