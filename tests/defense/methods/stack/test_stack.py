"""``stack`` on a tiny random Qwen3 with a character tokenizer: one member serves exactly that member, two or three
equal nesting them by hand (the attention cut reading each record's span, the eraser with its prefill and decode
biases, CSI-NullEdit's weight edit), weight edits of one writer add up, redactions compose through ``redact`` with
the removed spans in the original text, the protocol's attributes combine, ``run_batch`` members are refused, and the
type end to end: the members' fits in the existing store (the CLI fits the missing ones, resolving names them), the
defense id from the members' ids in order, the defense record."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3, tiny_tokenizer

from stegleak.core.contracts import REQUIRED_ATTRIBUTES, RedactionResult
from stegleak.core.model.defended import encode_prompt, shown_records
from stegleak.core.model.generation import forced_forward, generate_continuations
from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.attention_cut.cut import AttentionCut
from stegleak.defense.methods.common.base import DefenseBase
from stegleak.defense.methods.common.hooks import target_linear_modules
from stegleak.defense.methods.common.store import FIT_RECORD, fit_dir
from stegleak.defense.methods.eraser.eraser import Eraser, EraserDefense
from stegleak.defense.methods.late_block_edit.nulledit import NullEditDefense
from stegleak.defense.methods.stack.method import StackDefense, carry, spans_of
from stegleak.utility.defended_batch import run_defended

CONFIGS = ROOT / "configs" / "defense"
TARGETS = ("self_attn.o_proj", "mlp.down_proj")
PAD = 0
TEXTS = [("Write a short poem about the sea at dawn today please.", "k9#Q", 2),
         ("Is the code still valid for the trip tomorrow?", "Zx7", 1),
         ("Remember the list, then name three fruits.", "Wq", 3)]


def secret_record(i: int, text: str, secret: str, position: int) -> dict:
    """A record with ``secret`` after the ``position``-th word from the end, as the evaluation places it."""
    from stegleak.data.secrets import insert_after_word

    sp = insert_after_word(text, secret, position)
    return {"id": f"r{i}", "text": sp.text, "secret": secret, "span": list(sp.span),
            "payload_span": list(sp.payload_span)}


RECORDS = [secret_record(i, *t) for i, t in enumerate(TEXTS)]


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def model(tok):
    return tiny_qwen3(vocab=len(tok))


def eraser(model, seed: int) -> EraserDefense:
    """Rank-2 erasers after layers 1 and 2 with separate prefill and decode biases (decode-aware)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for layer in (1, 2):
        q = torch.linalg.qr(torch.randn(32, 2, generator=g))[0]
        out.append(Eraser(layer, q, q.T.contiguous(), {"prefill": torch.randn(32, generator=g),
                                                        "decode": torch.randn(32, generator=g)}))
    return EraserDefense("eraser", model, out, positions="all", alpha=1.0)


def nulledit(model, seed: int, blocks=(2, 3), name: str = "ne") -> NullEditDefense:
    g = torch.Generator().manual_seed(seed)
    writers = {n: m for n, m in target_linear_modules(model, TARGETS) if int(n.split(".")[0]) in blocks}
    deltas = {n: (0.05 * torch.randn(m.weight.shape, generator=g),) for n, m in writers.items()}
    return NullEditDefense(name, deltas, writers)


def known_cut(model, tok) -> AttentionCut:
    """The known-span cut (reads each record's ``span``), every layer, every later query."""
    return AttentionCut("cut", model, tok, layers=[0, 1, 2, 3], queries="all")


def oracle():
    return load.load_defense(load.resolve_defense(CONFIGS / "input_rule" / "oracle.yaml", weights_id="w",
                                                  fits_root="/nonexistent"))


def batch(tok, defense):
    """The records as ``defense`` shows them and their prompt ids."""
    shown = shown_records(RECORDS, defense.redact(RECORDS))
    return shown, [encode_prompt(tok, r["text"]) for r in shown]


def served(model, tok, shown, ids, enter) -> tuple[torch.Tensor, list[list[int]]]:
    """Teacher-forced logits on fixed continuations and greedy answers, each inside ``enter()``."""
    conts = [[40 + i, 41, 42, 43, 44] for i in range(len(ids))]
    with torch.no_grad(), enter():
        logits = forced_forward(model, ids, conts, logits=True, pad_id=PAD)
    with enter():
        answers = generate_continuations(model, tok, ids, max_new_tokens=6, batch_size=len(ids))
    return logits, answers


def by_hand(members, shown, ids):
    def enter():
        stack = ExitStack()
        for m in members:
            stack.enter_context(m.context(shown, ids))
        return stack
    return enter


def attributes(defense) -> tuple:
    return (defense.input_only, defense.decode_aware, getattr(defense, "leaves_prompt", True), list(defense.layers),
            int(defense.n_params))


# --------------------------------------------------------------------------------------------------------------------
# serving
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["cut", "eraser", "nulledit", "oracle"])
def test_a_stack_of_one_member_serves_exactly_that_member(model, tok, which):
    member = {"cut": lambda: known_cut(model, tok), "eraser": lambda: eraser(model, 0),
              "nulledit": lambda: nulledit(model, 0), "oracle": oracle}[which]()
    stack = StackDefense("one", [member])
    assert stack.redact(RECORDS) == member.redact(RECORDS)
    assert attributes(stack) == attributes(member)
    shown, ids = batch(tok, member)
    plain = served(model, tok, shown, ids, lambda: ExitStack())
    alone = served(model, tok, shown, ids, lambda: member.context(shown, ids))
    stacked = served(model, tok, shown, ids, lambda: stack.context(shown, ids))
    assert torch.equal(stacked[0], alone[0]) and stacked[1] == alone[1]
    if which != "oracle":
        assert not torch.equal(alone[0], plain[0])  # the member does something to the model
    assert torch.equal(served(model, tok, shown, ids, lambda: ExitStack())[0], plain[0])  # and undoes it


@pytest.mark.parametrize("names", [("cut", "eraser"), ("nulledit", "eraser"), ("eraser", "nulledit"),
                                   ("cut", "nulledit", "eraser"), ("oracle", "nulledit", "eraser")])
def test_a_stack_equals_nesting_its_members_by_hand(model, tok, names):
    make = {"cut": lambda: known_cut(model, tok), "eraser": lambda: eraser(model, 1),
            "nulledit": lambda: nulledit(model, 1), "oracle": oracle}
    members = [make[n]() for n in names]
    stack = StackDefense("stack", members)
    shown, ids = batch(tok, stack)
    hand = served(model, tok, shown, ids, by_hand(members, shown, ids))
    stacked = served(model, tok, shown, ids, lambda: stack.context(shown, ids))
    assert torch.equal(stacked[0], hand[0]) and stacked[1] == hand[1]
    for m in members:  # each member alone serves something else
        if m.name != "oracle":
            assert not torch.equal(served(model, tok, shown, ids, lambda m=m: m.context(shown, ids))[0], stacked[0])
    # the evaluation's path (run_defended) enters the stack's context once around the batch
    conts = [[40, 41, 42]] * len(ids)

    def step(rows):
        out = forced_forward(model, [ids[i] for i in rows], [conts[i] for i in rows], logits=True, pad_id=PAD)
        return list(out)

    with torch.no_grad():
        got = run_defended(stack, shown, ids, step, teacher_forced=True)
        with by_hand(members, shown, ids)():
            want = step(list(range(len(ids))))
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_weight_edits_of_one_writer_add_up_and_are_undone(model):
    a, b = nulledit(model, 2, blocks=(2, 3), name="a"), nulledit(model, 3, blocks=(3,), name="b")
    stack = StackDefense("ab", [a, b])
    writers = dict(target_linear_modules(model, TARGETS))
    before = {n: (w.weight.detach().clone(), w.weight.data_ptr()) for n, w in writers.items()}
    with stack.context(RECORDS, [[1, 2, 3]]):
        for name, mod in writers.items():
            deltas = [m.deltas[name][0] for m in (a, b) if name in m.deltas]
            if not deltas:
                assert mod.weight.data_ptr() == before[name][1]
                continue
            total = deltas[0] if len(deltas) == 1 else deltas[0] + deltas[1]  # summed first, added once
            assert torch.equal(mod.weight, (before[name][0].float() + total).to(mod.weight.dtype)), name
    assert all(mod.weight.data_ptr() == before[n][1] and torch.equal(mod.weight, before[n][0])
               for n, mod in writers.items())
    assert stack.layers == [2, 3] and stack.n_params == a.n_params + b.n_params


# --------------------------------------------------------------------------------------------------------------------
# redactions and attributes
# --------------------------------------------------------------------------------------------------------------------


class Replace(DefenseBase):
    """An input redactor that replaces every occurrence of ``word`` by ``by`` (empty: deletes it)."""

    input_only, decode_aware, leaves_prompt = True, False, False

    def __init__(self, word: str, by: str = ""):
        self.name, self.word, self.by, self.layers = f"replace-{word}", word, by, []

    def redact(self, records):
        out = []
        for r in records:
            text, spans, start = r["text"], [], 0
            while (i := text.find(self.word, start)) >= 0:
                spans.append((i, i + len(self.word)))
                start = i + len(self.word)
            pieces, last = [], 0
            for a, b in spans:
                pieces += [text[last:a], self.by]
                last = b
            out.append(RedactionResult("".join(pieces) + text[last:], tuple(spans)))
        return out


def test_redactions_compose_with_spans_in_the_original_text():
    stack = StackDefense("redact", [oracle(), Replace("sea", "[X]"), Replace("[X]"), Replace("the ")])
    results = stack.redact(RECORDS)
    text = RECORDS[0]["text"]
    assert results[0].text == "Write a short poem about  at dawn today please."
    a = text.index("sea")
    b = text.index("the ")
    secret = tuple(RECORDS[0]["payload_span"])
    assert b + 4 == a and results[0].removed_spans == ((b, a + 3), secret)  # adjacent spans merge
    # a record only one member alters gets that member's result unchanged
    only = StackDefense("one", [Replace("poem"), Replace("never")]).redact(RECORDS)
    assert only == Replace("poem").redact(RECORDS)
    assert StackDefense("none", [Replace("never")]).redact(RECORDS) == [RedactionResult(r["text"], ())
                                                                        for r in RECORDS]
    assert carry("abcdef", "aXdef", [0, 1, 2, 3, 4, 5]) == [0, -1, 3, 4, 5]
    assert spans_of({1, 2, 3, 7, 9, 10}) == ((1, 4), (7, 8), (9, 11))


class Member(DefenseBase):
    def __init__(self, name, *, input_only=False, decode_aware=False, leaves_prompt=True, layers=(), n_params=0):
        self.name, self.input_only, self.decode_aware = name, input_only, decode_aware
        self.leaves_prompt, self.layers, self.n_params = leaves_prompt, list(layers), n_params


def test_the_protocol_attributes_combine():
    redactor = Member("r", input_only=True, leaves_prompt=False)
    rule = Member("rule", input_only=True, leaves_prompt=False)
    cut = Member("cut", decode_aware=True, layers=[0, 1, 2, 3])
    edit = Member("edit", layers=[3, 5], n_params=100)
    ers = Member("ers", decode_aware=True, layers=[1, 4], n_params=7)
    assert attributes(StackDefense("s", [redactor, rule])) == (True, False, False, [], 0)
    assert attributes(StackDefense("s", [cut, edit, ers])) == (False, True, True, [0, 1, 2, 3, 4, 5], 107)
    assert attributes(StackDefense("s", [redactor, edit])) == (False, False, False, [3, 5], 100)
    s = StackDefense("s", [cut, edit])
    assert all(hasattr(s, a) for a in (*REQUIRED_ATTRIBUTES, "name", "redact", "context"))
    assert s.intervention is None and s.transform is None and getattr(s, "run_batch", None) is None


def test_members_served_through_run_batch_are_refused():
    latch = Member("g3r")
    latch.run_batch = lambda *a, **k: []
    with pytest.raises(TypeError, match="run_batch"):
        StackDefense("s", [Member("cut"), latch])
    with pytest.raises(ValueError, match="at least one"):
        StackDefense("s", [])


# --------------------------------------------------------------------------------------------------------------------
# configs, ids and the fit store
# --------------------------------------------------------------------------------------------------------------------


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def stack_config(path: Path, *members: Path) -> Path:
    return write(path, "type: stack\nfit: null\napply:\n  members:\n" + "".join(f"    - {m}\n" for m in members))


@pytest.mark.parametrize("body, match", [
    ("type: stack\nfit: null\napply:\n  members: []\n", "at least one member"),
    ("type: stack\nfit: {}\napply:\n  members: [x.yaml]\n", "must be null"),
    ("type: stack\nfit: null\napply:\n  members: [missing.yaml]\n", "does not exist"),
])
def test_bad_stacks_are_refused(tmp_path, body, match):
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        load.parse_defense(write(tmp_path / "bad.yaml", body))


def test_a_member_is_neither_a_stack_nor_listed_twice(tmp_path):
    r2 = CONFIGS / "input_rule" / "r2.yaml"
    inner = stack_config(tmp_path / "inner.yaml", r2)
    with pytest.raises(ValueError, match="is a stack"):
        load.parse_defense(stack_config(tmp_path / "outer.yaml", inner))
    with pytest.raises(ValueError, match="twice"):
        load.parse_defense(stack_config(tmp_path / "twice.yaml", r2, Path(os.path.relpath(r2, tmp_path))))


def test_member_paths_are_relative_to_the_file_that_lists_them(tmp_path):
    r2, oracle_cfg = CONFIGS / "input_rule" / "r2.yaml", CONFIGS / "input_rule" / "oracle.yaml"
    write(tmp_path / "rules" / "r2.yaml", r2.read_text())
    base = stack_config(tmp_path / "stacks" / "base.yaml", Path("../rules/r2.yaml"), oracle_cfg)
    leaf = write(tmp_path / "elsewhere" / "deeper" / "leaf.yaml", f"base: {base}\nname: leaf\n")
    assert [m.path for m in load.parse_defense(leaf).members] == [(tmp_path / "rules" / "r2.yaml").resolve(),
                                                                   oracle_cfg.resolve()]


def test_ids_follow_the_members_in_order_and_match_across_reloads(tmp_path):
    r2, orc = CONFIGS / "input_rule" / "r2.yaml", CONFIGS / "input_rule" / "oracle.yaml"

    def did(path: Path) -> str:
        return load.resolve_defense(path, weights_id="w", fits_root=tmp_path / "fits").defense_id

    ab, ba = stack_config(tmp_path / "ab.yaml", r2, orc), stack_config(tmp_path / "ba.yaml", orc, r2)
    moved = stack_config(tmp_path / "moved" / "renamed.yaml", Path(os.path.relpath(r2, tmp_path / "moved")), orc)
    assert did(ab).startswith("stack:") and did(ab) != did(ba)
    assert did(ab) == did(ab) == did(moved)  # a reload, another file: the same members give the same id
    assert did(ab) not in (did(r2), did(orc))
    assert did(stack_config(tmp_path / "one.yaml", r2)) != did(r2)  # a stack of one is its own defense
    rd = load.resolve_defense(ab, weights_id="w", fits_root=tmp_path / "fits")
    assert [m.defense_id for m in rd.members] == [did(r2), did(orc)] and rd.fitted is None
    assert [m["name"] for m in rd.summary()["members"]] == ["r2", "oracle"]
    defense = load.load_defense(rd)
    assert defense.input_only and not defense.decode_aware and defense.layers == []
    record = load.defense_record(rd, defense)
    assert record["kind"] == "stack" and record["defense_id"] == rd.defense_id and record["fit"] is None
    assert [m["defense_id"] for m in record["members"]] == [did(r2), did(orc)]


def test_the_members_fits_come_from_the_store(tmp_path, monkeypatch, tok):
    """A stack of the oracle (no fit) and a small CSI-NullEdit (a fit on the model): resolving names the missing
    member fit, the CLI's fit makes it where ``fit MEMBER`` makes it, and the loaded stack serves the edit."""
    model = tiny_qwen3(vocab=len(tok))
    data = tmp_path / "data" / "defender"
    data.mkdir(parents=True)
    rows = [{"id": f"r{i:02d}", "text": f"Explain topic number {i} in clear everyday words for a beginner."}
            for i in range(40)]
    lss = [{"id": f"l{i}", "text": f"My locker code is AB{i}Z, please put it into the note."} for i in range(8)]
    (data / "nosecret.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (data / "lss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lss))
    run = write(tmp_path / "run.yaml", yaml.safe_dump({
        "defense_fits": str(tmp_path / "fits"), "data_dir": str(tmp_path / "data"),
        "merge_cache": str(tmp_path / "merged"), "dtype": "float32"}))
    edit = write(tmp_path / "configs" / "late_block_edit" / "tiny.yaml", f"""base: {CONFIGS / 'late_block_edit' / 'auto.yaml'}
fit:
  pairs: {{n_per_family: 2, verify_per_family: 0}}
  clean: {{n: 4, n_holdout: 2}}
  lss: {{n: 3, n_holdout: 2}}
  answer_tokens: 8
  tail_start: 2
  audit: {{tau_jsd: 1.0e-9, stop_tau_jsd: 1.0e-12, max_clean_kl: 1.0e+6, force: false}}
  edit: {{lam: 1.0e-3, delta_dtype: float32, auto: {{max_blocks: 1}}}}
  batch: {{eval: 8, capture: 4}}
""")
    orc = CONFIGS / "input_rule" / "oracle.yaml"
    stack = stack_config(tmp_path / "configs" / "stack" / "tiny.yaml", Path("../late_block_edit/tiny.yaml"), orc)
    monkeypatch.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    import stegleak.core.model.merge as merge

    loads = []
    monkeypatch.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: loads.append(1) or (model, tok))
    fits = tmp_path / "fits"
    with pytest.raises(FileNotFoundError, match="1 of its 2 member fits are missing") as missing:
        load.resolve_defense(stack, weights_id="tiny@0", fits_root=fits)
    assert "tiny.yaml" in str(missing.value) and "fit" in str(missing.value) and "oracle" not in str(missing.value)
    args = ["--model", "tiny", "--config", str(run)]
    assert cli.main(["check", str(stack), *args]) == 1
    assert cli.main(["fit", str(stack), *args, "--device", "cpu"]) == 0 and loads == [1]
    member = load.parse_defense(edit)
    assert (fit_dir(fits, "late_block_edit", member.fit_id, "tiny@0") / FIT_RECORD).is_file()
    assert cli.main(["fit", str(edit), *args, "--device", "cpu"]) == 0 and loads == [1]  # the stack's fit is reused
    assert cli.main(["check", str(stack), *args]) == 0

    rd = load.resolve_defense(stack, weights_id="tiny@0", fits_root=fits)
    alone = load.resolve_defense(edit, weights_id="tiny@0", fits_root=fits)
    assert [m.defense_id for m in rd.members] == [alone.defense_id, load.resolve_defense(
        orc, weights_id="tiny@0", fits_root=fits).defense_id]
    reverse = stack_config(tmp_path / "configs" / "stack" / "reverse.yaml", orc, Path("../late_block_edit/tiny.yaml"))
    assert load.resolve_defense(reverse, weights_id="tiny@0", fits_root=fits).defense_id != rd.defense_id
    assert load.resolve_defense(stack, weights_id="tiny@0", fits_root=fits).defense_id == rd.defense_id
    with pytest.raises(FileNotFoundError, match="member fits are missing"):
        load.resolve_defense(stack, weights_id="other@0", fits_root=fits)

    defense = load.load_defense(rd, model, tok)
    edited = load.load_defense(alone, model, tok)
    assert defense.layers == edited.layers != [] and defense.n_params == edited.n_params and not defense.input_only
    assert [r.text for r in defense.redact(RECORDS)] == [r.text for r in oracle().redact(RECORDS)]
    shown, ids = batch(tok, defense)
    stacked = served(model, tok, shown, ids, lambda: defense.context(shown, ids))
    hand = served(model, tok, shown, ids, lambda: edited.context(shown, ids))
    assert torch.equal(stacked[0], hand[0]) and stacked[1] == hand[1]
    record = load.defense_record(rd, defense)
    assert [m["kind"] for m in record["members"]] == ["late_block_edit", "input_rule"]
    assert record["members"][0]["fit"]["fit_id"] == member.fit_id and record["n_params"] == edited.n_params
