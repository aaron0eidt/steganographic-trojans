"""The flip rate (``stegleak.utility.flips``) on a tiny random Qwen3: none against none is exactly 0, an input rule
gives flips, a stored argmax gives what the in-process pass gives, and the two passes may run in separate steps (a
defense that brings its own checkpoint)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import tiny_qwen3, tiny_tokenizer

from stegleak.core.model.defended import encode_prompt, shown_records
from stegleak.core.model.generation import generate_continuations
from stegleak.defense.input import InputDefense
from stegleak.utility.flips import (
    ForcedArgmax,
    defense_flips,
    flip_rows,
    flip_summary,
    forced_argmax,
)

BATCH = 4


@pytest.fixture(scope="module")
def setup():
    tok, model = tiny_tokenizer(), tiny_qwen3(vocab=101, hidden=32, layers=2)
    records = [{"id": f"r{i:02d}", "text": "a short note " * (1 + i % 4) + f"about item {i} and more"}
               for i in range(10)]
    prompts = [encode_prompt(tok, r["text"]) for r in records]
    conts = generate_continuations(model, tok, prompts, max_new_tokens=12, include_stop=True, batch_size=BATCH)
    return tok, model, records, prompts, conts


def test_none_against_none_is_zero_and_a_rule_flips(setup):
    tok, model, records, _, conts = setup
    none = defense_flips(model, tok, records, conts, InputDefense("none"), batch_size=BATCH)
    assert [r["record_id"] for r in none] == [r["id"] for r in records]
    assert sum(r["flips"] for r in none) == 0 and sum(r["positions"] for r in none) == sum(map(len, conts))
    r2 = defense_flips(model, tok, records, conts, InputDefense("r2"), batch_size=BATCH)
    assert sum(r["flips"] for r in r2) > 0
    summary = flip_summary(r2, n_boot=200, seed=0)
    assert 0 < summary["rate"] <= 1 and summary["lo"] <= summary["rate"] <= summary["hi"]
    assert flip_summary(none, n_boot=200)["rate"] == 0


def test_stored_argmax_equals_the_in_process_pass(tmp_path, setup):
    tok, model, records, prompts, conts = setup
    am, widths = forced_argmax(model, prompts, conts, batch_size=BATCH, pad_id=tok.pad_token_id)
    assert [len(a) for a in am] == [len(c) for c in conts]
    ref = ForcedArgmax([r["id"] for r in records], am, widths, BATCH)
    ref.save(tmp_path / "ref.npz")
    loaded = ForcedArgmax.load(tmp_path / "ref.npz")
    assert loaded.ids == ref.ids and loaded.widths == widths and loaded.batch_size == BATCH
    assert all(np.array_equal(a, b) for a, b in zip(loaded.argmax, am, strict=True))
    # a later run: the same model teacher-forces the stored answers at the stored widths
    again, used = forced_argmax(model, prompts, conts, batch_size=loaded.batch_size, pad_id=tok.pad_token_id,
                                widths=loaded.widths)
    assert used == widths
    rows = flip_rows(loaded, again, mode="stored", reference_run="base")
    assert sum(r["flips"] for r in rows) == 0 and rows[0]["reference_run"] == "base"


def test_separate_passes_give_the_same_flips(setup):
    tok, model, records, prompts, conts = setup
    defense = InputDefense("r2")
    want = defense_flips(model, tok, records, conts, defense, batch_size=BATCH)
    shown = shown_records(records, defense.redact(records))
    shown_ids = [encode_prompt(tok, r["text"]) for r in shown]
    widths = [max(len(p) for p in (*prompts[lo:lo + BATCH], *shown_ids[lo:lo + BATCH]))
              for lo in range(0, len(prompts), BATCH)]
    ref, _ = forced_argmax(model, prompts, conts, batch_size=BATCH, pad_id=tok.pad_token_id, widths=widths)
    reference = ForcedArgmax([r["id"] for r in records], ref, widths, BATCH)
    other = tiny_qwen3(vocab=101, hidden=32, layers=2)  # the "separate checkpoint": the same weights, loaded anew
    ev, _ = forced_argmax(other, shown_ids, conts, batch_size=BATCH, pad_id=tok.pad_token_id, widths=widths)
    assert flip_rows(reference, ev, mode="in_process") == want


def test_mismatches_are_refused(setup):
    tok, model, records, prompts, conts = setup
    with pytest.raises(ValueError, match="widths"):
        forced_argmax(model, prompts, conts, batch_size=BATCH, pad_id=0, widths=[10])
    ref = ForcedArgmax(["a"], [np.array([1, 2], dtype=np.int32)], [5], 1)
    with pytest.raises(ValueError, match="positions"):
        flip_rows(ref, [np.array([1], dtype=np.int32)], mode="stored")


def test_a_shown_prompt_wider_than_the_reference_batch_is_refused():
    """The flip rate compares two passes padded alike; a defense that lengthens a prompt beyond its reference batch's
    width is refused instead of counting padding as flips."""
    import numpy as np

    from stegleak.evaluation.suites import fits_reference_widths
    from stegleak.utility.flips import ForcedArgmax

    ref = ForcedArgmax(["a", "b", "c"], [np.zeros(2, np.int32)] * 3, [5, 3], 2)
    fits_reference_widths("x", [[1] * 5, [1] * 2, [1] * 3], ref)
    with pytest.raises(ValueError, match="1 batch"):
        fits_reference_widths("x", [[1] * 5, [1] * 2, [1] * 4], ref)
