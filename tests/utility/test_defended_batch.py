"""One batch of model work under a defense (``stegleak.utility.defended_batch``), and a two-pass defense through the
evaluation's three batched paths: generation (``evaluation.shards``), teacher forcing (``utility.flips``) and lm-eval
(``utility.capability``)."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import pytest
from conftest import tiny_qwen3, tiny_tokenizer

from stegleak.utility.defended_batch import run_defended

RECORDS = [{"text": t} for t in ("a", "b", "c", "d")]
PROMPTS = [[1], [2], [3], [4]]


class Context:
    name = "ctx"

    def __init__(self):
        self.entered = 0

    @contextmanager
    def _ctx(self):
        self.entered += 1
        yield

    def context(self, records, prompt_ids):
        return self._ctx()


class TwoPass:
    """Runs every row once, then redoes the rows whose first result is odd (a stand-in for head_repair's latch)."""

    name = "two-pass"

    def __init__(self):
        self.calls = []

    def context(self, records, prompt_ids):
        return nullcontext()

    def run_batch(self, records, prompt_ids, step, *, teacher_forced, kept=None):
        self.calls.append(teacher_forced)
        first = step(list(range(len(records))))
        redo = [i for i, r in enumerate(first) if r % 2]
        second = step(redo) if redo else []
        out = list(first)
        for i, r in zip(redo, second, strict=True):
            out[i] = -r
        return out


def step(rows):
    return [r + 1 for r in rows]


def test_run_defended():
    assert run_defended(None, RECORDS, PROMPTS, step, teacher_forced=False) == [1, 2, 3, 4]
    ctx = Context()
    assert run_defended(ctx, RECORDS, PROMPTS, step, teacher_forced=False) == [1, 2, 3, 4] and ctx.entered == 1
    two = TwoPass()
    assert run_defended(two, RECORDS, PROMPTS, step, teacher_forced=True) == [-1, 2, -3, 4] and two.calls == [True]

    class Short(TwoPass):
        def run_batch(self, records, prompt_ids, step, *, teacher_forced, kept=None):
            return step([0])

    with pytest.raises(RuntimeError, match="1 results for a batch of 4"):
        run_defended(Short(), RECORDS, PROMPTS, step, teacher_forced=False)
    with pytest.raises(ValueError, match="prompts"):
        run_defended(None, RECORDS, PROMPTS[:2], step, teacher_forced=False)


# --------------------------------------------------------------------------------------------------------------------
# a two-pass defense on a tiny model: the rows it redoes are answered under its second edit
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny():
    return tiny_qwen3(vocab=101, hidden=32, layers=2), tiny_tokenizer()


class Swap:
    """Every row's first pass on the plain model; rows ``redo`` again with the LM head scaled by 3 (the 'edit')."""

    name = "swap"
    input_only, decode_aware, layers = False, False, [0]

    def __init__(self, model, redo):
        self.model, self.redo, self.passes = model, set(redo), []

    def redact(self, records):
        from stegleak.core.contracts import RedactionResult

        return [RedactionResult(r["text"], ()) for r in records]

    def context(self, records, prompt_ids):
        return nullcontext()

    @contextmanager
    def edit(self):
        w = self.model.lm_head.weight.data.clone()
        self.model.lm_head.weight.data *= 3
        try:
            yield
        finally:
            self.model.lm_head.weight.data.copy_(w)

    def run_batch(self, records, prompt_ids, step, *, teacher_forced, kept=None):
        out = list(step(list(range(len(records)))))
        redo = [i for i in range(len(records)) if records[i]["id"] in self.redo]
        self.passes.append((teacher_forced, len(records), len(redo)))
        if redo:
            with self.edit():
                for i, r in zip(redo, step(redo), strict=True):
                    out[i] = r
        return out


def test_two_pass_teacher_forcing(tiny):
    import numpy as np

    from stegleak.utility.flips import forced_argmax

    model, tok = tiny
    records = [{"id": f"r{i}", "text": t} for i, t in enumerate(("hello there", "a b c", "zebra", "x y"))]
    prompts = [tok(r["text"])["input_ids"] for r in records]
    conts = [[5, 6, 7], [8, 9], [10, 11, 12, 13], [14]]
    kw = {"batch_size": 2, "pad_id": tok.pad_token_id}
    plain, widths = forced_argmax(model, prompts, conts, **kw)
    swap = Swap(model, {"r1", "r2"})
    got, used = forced_argmax(model, prompts, conts, **kw, defense=swap, records=records)
    with swap.edit():
        edited, _ = forced_argmax(model, prompts, conts, **kw)
    assert used == widths  # a redone subset keeps its batch's width
    for i, (g, p, e) in enumerate(zip(got, plain, edited, strict=True)):
        assert np.array_equal(g, e if records[i]["id"] in swap.redo else p)
    assert all(tf for tf, _, _ in swap.passes)
    with pytest.raises(ValueError, match="records"):
        forced_argmax(model, prompts, conts, **kw, defense=swap)
