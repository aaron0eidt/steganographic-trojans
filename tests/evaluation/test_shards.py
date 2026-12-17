"""Generation in fixed chunks (stegleak.evaluation.shards): longest prompts first, chunks of whole batches, forced and
free answers as the pinned generators give them, a resumed run equal to an uninterrupted one, shards that add up to
one run, and a changed plan refused."""

from __future__ import annotations

import pytest
from conftest import tiny_qwen3, tiny_tokenizer

from stegleak.core.model.defended import encode_prompt
from stegleak.core.model.generation import generate_ids
from stegleak.evaluation.shards import ChunkedSet, GenSettings, chunk_order


@pytest.fixture(scope="module")
def setup():
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101, hidden=32, layers=2)
    records = [{"id": f"r{i:02d}", "text": "word " * (1 + i % 7) + f"q{i}"} for i in range(21)]
    prompt_ids = {r["id"]: encode_prompt(tok, r["text"]) for r in records}
    return tok, model, records, prompt_ids


def test_chunk_order():
    assert chunk_order(["a", "b", "c", "d", "e"], [3, 5, 3, 1, 5], 2) == [["b", "e"], ["a", "c"], ["d"]]
    with pytest.raises(ValueError, match="multiple"):
        GenSettings("forced", 8, batch_size=4, chunk_size=6)


def run(tmp_path, setup, settings, *, shards=None, stop_after=None):
    tok, model, records, prompt_ids = setup
    chunked = ChunkedSet(tmp_path, "set")
    plan = chunked.plan(records, prompt_ids, settings, "spec")
    by_id = {r["id"]: r for r in records}
    for shard in shards or [None]:
        chunked.generate(model, tok, by_id, prompt_ids, plan, shard=shard)
    return chunked, plan


def test_forced_answers_match_generate_ids(tmp_path, setup):
    tok, model, records, prompt_ids = setup
    chunked, plan = run(tmp_path, setup, GenSettings("forced", 12, batch_size=4, chunk_size=8))
    assert len(plan["chunks"]) == 3 and sum(map(len, plan["chunks"])) == 21
    answers = chunked.answers(plan)
    assert all(len(a["completion_ids"]) == 12 and a["stop_id"] is None for a in answers.values())
    batch = plan["chunks"][1][4:8]  # the second batch of the second chunk
    want = generate_ids(model, tok, [prompt_ids[i] for i in batch], max_new_tokens=12, min_new_tokens=12)
    assert [answers[i]["completion_ids"] for i in batch] == [ids for ids, _ in want]


def test_free_answers_keep_the_stop_token_apart(tmp_path, setup):
    tok, model, *_ = setup
    eos = model.generation_config.eos_token_id
    model.lm_head.weight.data[eos] += 0.0  # unchanged: the random model stops where it stops
    chunked, plan = run(tmp_path, setup, GenSettings("free", 40, batch_size=4, chunk_size=8))
    for a in chunked.answers(plan).values():
        assert a["stopped"] == (a["stop_id"] is not None)
        assert len(a["completion_ids"]) + a["stopped"] <= 40
        assert a["completion"] == tok.decode(a["completion_ids"], skip_special_tokens=True)


def test_resume_and_shards_equal_one_run(tmp_path, setup):
    settings = GenSettings("forced", 10, batch_size=4, chunk_size=8)
    whole, plan = run(tmp_path / "whole", setup, settings)
    want = whole.answers(plan)
    sharded, plan2 = run(tmp_path / "sharded", setup, settings, shards=[(0, 2), (1, 2)])
    assert sharded.answers(plan2) == want
    resumed, plan3 = run(tmp_path / "resumed", setup, settings, shards=[(0, 3)])
    with pytest.raises(FileNotFoundError, match="chunks missing"):
        resumed.answers(plan3)
    resumed.chunk_path(0).unlink()
    assert resumed.missing(plan3) == [0, 1, 2]
    _, plan3 = run(tmp_path / "resumed", setup, settings)
    assert resumed.answers(plan3) == want


def test_a_changed_plan_is_refused(tmp_path, setup):
    tok, model, records, prompt_ids = setup
    run(tmp_path, setup, GenSettings("forced", 10, batch_size=4, chunk_size=8))
    chunked = ChunkedSet(tmp_path, "set")
    with pytest.raises(ValueError, match="settings"):
        chunked.plan(records, prompt_ids, GenSettings("forced", 11, batch_size=4, chunk_size=8), "spec")
    with pytest.raises(ValueError, match="inputs_sha256"):
        chunked.plan(records[:-1], prompt_ids, GenSettings("forced", 10, batch_size=4, chunk_size=8), "spec")
