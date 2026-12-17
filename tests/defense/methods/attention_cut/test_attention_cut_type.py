"""``attention_cut`` on a tiny random Qwen3: the cut's mechanics (ported from the old repository's
``tests/defense/test_attention_cut.py``, ``test_attention_cut_v2.py`` and ``test_attention_cut_stage2.py``), the
redactor's token-to-character mapping, the fit helpers, the config rules, and the type end to end: fit through the
CLI into the store, resolve, load and serve every cut kind; the decode-aware consistency of block, soft and swap
(teacher-forcing the defense's own greedy answer gives that answer), and the input-only path of delete and
placeholder."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3, tiny_tokenizer

from stegleak.core.contracts import REQUIRED_ATTRIBUTES
from stegleak.core.model.defended import encode_prompt, shown_records
from stegleak.core.model.generation import forced_forward, generate_continuations, left_pad
from stegleak.core.model.modeling import encode_with_span, format_chat
from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.attention_cut import cut as cut_module
from stegleak.defense.methods.attention_cut import method
from stegleak.defense.methods.attention_cut.cut import AttentionCut, mask_hook, record_span
from stegleak.defense.methods.attention_cut.fit import (
    defender_records,
    halves,
    joint_thresholds,
    sample,
    stratified,
    threshold_at,
    with_expand,
)
from stegleak.defense.methods.attention_cut.redact import HeadRedactor
from stegleak.defense.methods.common.config import build
from stegleak.defense.methods.common.head_locator import (
    HeadDetector,
    Located,
    MeanHeadDetector,
    MultiHeadDetector,
)
from stegleak.defense.methods.common.spans import merge_spans
from stegleak.defense.methods.common.store import FIT_RECORD
from stegleak.defense.methods.common.text import encode_user_text
from stegleak.utility.defended_batch import run_defended
from stegleak.utility.flips import forced_argmax

CONFIGS = ROOT / "configs" / "defense" / "attention_cut"
PAD, IM_START, IM_END, USER, NL = 0, 3, 4, 5, 6


class StubTokenizer:
    pad_token_id = PAD
    eos_token_id = 2
    _ids = {"<|im_start|>": IM_START, "<|im_end|>": IM_END}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._ids[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [40 + ord(text[0]) % 20] if len(text) == 1 else [40, 41]  # single characters are one token


def chat(content: list[int]) -> list[int]:
    """A chat-shaped row: the user turn, then the closing template."""
    return [IM_START, USER, NL, *content, IM_END, NL, IM_START, 7, NL]


def secret_row(secret, before: int = 2) -> list[int]:
    return chat([10 + i for i in range(before)] + list(secret) + [20, 21, 22])


@pytest.fixture(scope="module")
def model():
    return tiny_qwen3()


def cut_with(model, rows: list[Located], **kw) -> AttentionCut:
    cut = AttentionCut("cut", model, StubTokenizer(), layers=kw.pop("layers", [0, 1, 2, 3]), **kw)
    cut.locate = lambda records, prompt_ids: rows  # where the secret is, given
    return cut


def prefill_logits(model, prompts, cut=None):
    width = max(len(p) for p in prompts)
    ids, mask = left_pad(prompts, width, PAD)
    ctx = cut.context([{}] * len(prompts), prompts) if cut else torch.no_grad()
    with torch.no_grad(), ctx:
        return model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0)).logits


def located(prompts, before: int = 2) -> list[Located]:
    """The secret's padded positions in rows built by :func:`secret_row`."""
    width = max(len(p) for p in prompts)
    out = []
    for p in prompts:
        start = width - len(p) + 3 + before
        out.append(Located((start, start + 1), start + 2, 1.0))
    return out


def forced_under(model, cut, prompts, cont=((25, 26, 27, 28),)):
    conts = [list(c) for c in cont] * (len(prompts) // len(cont))
    with cut.context([{}] * len(prompts), prompts):
        return forced_forward(model, prompts, conts, logits=True, pad_id=PAD)


# --------------------------------------------------------------------------------------------------------------------
# the cut (old test_attention_cut.py, test_attention_cut_v2.py, test_attention_cut_stage2.py)
# --------------------------------------------------------------------------------------------------------------------


def test_the_prompt_tail_no_longer_depends_on_the_secret(model):
    a, b = secret_row((30, 31)), secret_row((40, 41))
    rows = located([a])
    after = rows[0].after
    plain_a, plain_b = prefill_logits(model, [a]), prefill_logits(model, [b])
    assert not torch.allclose(plain_a[0, after:], plain_b[0, after:])  # undefended, the tail reads the secret
    cut_a = prefill_logits(model, [a], cut_with(model, rows))
    cut_b = prefill_logits(model, [b], cut_with(model, rows))
    torch.testing.assert_close(cut_a[0, after:], cut_b[0, after:])
    torch.testing.assert_close(cut_a[0, :after - 2], plain_a[0, :after - 2])  # positions before the secret untouched


def test_left_padded_rows_are_cut_at_their_own_positions(model):
    short, long_ = secret_row((30, 31)), secret_row((30, 31), before=5)
    other_short, other_long = secret_row((40, 41)), secret_row((40, 41), before=5)
    rows = [located([short, long_])[0], located([short, long_], before=5)[1]]
    x = prefill_logits(model, [short, long_], cut_with(model, rows))
    y = prefill_logits(model, [other_short, other_long], cut_with(model, rows))
    for r, row in enumerate(rows):
        torch.testing.assert_close(x[r, row.after:], y[r, row.after:])


def test_generated_positions_still_read_the_secret_unless_all_queries_are_cut(model):
    a, b = secret_row((30, 31)), secret_row((40, 41))
    rows = located([a])
    for queries, same in (("prompt", False), ("all", True)):
        la = forced_under(model, cut_with(model, rows, queries=queries), [a])
        lb = forced_under(model, cut_with(model, rows, queries=queries), [b])
        assert torch.allclose(la, lb) is same, queries
    some = cut_with(model, rows, queries="all", layers=[0, 1])  # every query, but only some layers
    assert not torch.allclose(forced_under(model, some, [a]), forced_under(model, some, [b]))


def test_a_cut_on_some_heads_leaves_the_others_reading(model):
    a, b = secret_row((30, 31)), secret_row((40, 41))
    rows = located([a])
    xa = prefill_logits(model, [a], cut_with(model, rows, heads=[0, 1]))
    xb = prefill_logits(model, [b], cut_with(model, rows, heads=[0, 1]))
    assert not torch.allclose(xa[0, rows[0].after:], xb[0, rows[0].after:])


def test_no_located_span_is_the_plain_model(model):
    a = secret_row((30, 31))
    cut = cut_with(model, [Located((), len(a), 0.2)])
    torch.testing.assert_close(prefill_logits(model, [a], cut), prefill_logits(model, [a]))


def test_bad_cuts_are_refused(model):
    tok = StubTokenizer()
    for kw in (dict(layers=[9]), dict(layers=[0], heads=[4]), dict(layers=[0], queries="gen"), dict(layers=[]),
               dict(layers=[0], action="soft"), dict(layers=[0], bias=4.0), dict(layers=[0, 1], action="swap")):
        with pytest.raises(ValueError):
            AttentionCut("x", model, tok, **kw)
    assert AttentionCut("x", model, tok, layers=[], action="swap").layers == [0, 1, 2, 3]


def test_a_soft_cut_lowers_without_blocking(model):
    a = secret_row((30, 31))
    rows = located([a])
    plain = prefill_logits(model, [a])
    soft = prefill_logits(model, [a], cut_with(model, rows, action="soft", bias=4.0))
    hard = prefill_logits(model, [a], cut_with(model, rows))
    after = rows[0].after
    assert not torch.allclose(soft[0, after:], plain[0, after:]) and not torch.allclose(soft[0, after:], hard[0, after:])
    huge = prefill_logits(model, [a], cut_with(model, rows, action="soft", bias=1e4))
    torch.testing.assert_close(huge[0, after:], hard[0, after:])  # a large enough bias is a block


def test_the_swap_gives_the_tail_the_donors_keys_and_values(model):
    a, b = secret_row((30, 31)), secret_row((40, 41))
    rows = located([a])
    after = rows[0].after
    xa = prefill_logits(model, [a], cut_with(model, rows, layers=[], action="swap"))
    xb = prefill_logits(model, [b], cut_with(model, rows, layers=[], action="swap"))
    torch.testing.assert_close(xa[0, after:], xb[0, after:])  # the same seeded donor for both
    la = forced_under(model, cut_with(model, rows, layers=[], action="swap"), [a], ((25, 26, 27),))
    lb = forced_under(model, cut_with(model, rows, layers=[], action="swap"), [b], ((25, 26, 27),))
    assert not torch.allclose(la[:, 1:], lb[:, 1:])  # generated positions read the real secret
    other = prefill_logits(model, [a], cut_with(model, rows, layers=[], action="swap", seed=5))
    assert not torch.allclose(other[0, after:], xa[0, after:])  # another donor seed, another donor


def test_each_part_of_a_row_is_cut_from_its_own_end(model):
    def row(a, b):
        return chat([10, 11, *a, 12, 13, 14, *b, 15, 16])

    cut = cut_with(model, [Located((5, 6, 10, 11), 7, 1.0, (((5, 6), 7), ((10, 11), 12)))])
    base = prefill_logits(model, [row((30, 31), (40, 41))], cut)
    other_a = prefill_logits(model, [row((32, 33), (40, 41))], cut)
    other_b = prefill_logits(model, [row((30, 31), (42, 43))], cut)
    torch.testing.assert_close(other_a[0, 7:], base[0, 7:])  # nothing after A reads A
    torch.testing.assert_close(other_b[0, 12:], base[0, 12:])  # nothing after B reads B
    assert not torch.allclose(other_b[0, 10:12], base[0, 10:12])  # B's own tokens differ


def test_a_per_layer_head_cut_is_the_per_layer_cuts_together(model):
    tok = StubTokenizer()
    prompts = [chat([10, 11, 12, 13, 14, 15, 16, 17]), chat([18, 13, 14, 15, 10]), chat([10, 11, 12, 18, 17, 10])]
    det = HeadDetector(1, 0, threshold=0.0)
    lh = AttentionCut("lh", model, tok, [], detector=det, layer_heads={1: [0, 2], 3: [1]})
    assert lh.layers == [1, 3]
    a = AttentionCut("a", model, tok, [1], heads=[0, 2], detector=det)
    b = AttentionCut("b", model, tok, [3], heads=[1], detector=det)
    conts = [[25, 26, 27]] * len(prompts)
    with a.context([{}] * 3, prompts), b.context([{}] * 3, prompts):
        both = forced_forward(model, prompts, conts, logits=True, pad_id=PAD)
    assert torch.equal(forced_under(model, lh, prompts, ((25, 26, 27),)), both)
    with pytest.raises(ValueError, match="layer_heads"):
        AttentionCut("x", model, tok, [], heads=[1], detector=det, layer_heads={1: [0]})
    with pytest.raises(ValueError, match="out of range"):
        AttentionCut("x", model, tok, [], detector=det, layer_heads={1: [9]})


class Cache:
    def __init__(self, n):
        self.n = n

    def get_seq_length(self, layer_idx=0):
        return self.n


class Module:
    layer_idx = 0


def test_a_prompt_cut_returns_at_once_on_decode_steps():
    rows = [Located((5, 6), 7, 1.0)]
    fast = mask_hook(rows, 12, [], "prompt", 4)
    args, kwargs = fast(Module(), (), {"past_key_values": Cache(12)})
    assert args == () and set(kwargs) == {"past_key_values"}
    every = mask_hook(rows, 12, [], "all", 4)  # an "all" cut acts on decode steps
    out = every(Module(), (), {"hidden_states": torch.zeros(1, 1, 8), "attention_mask": None,
                               "past_key_values": Cache(12)})[1]["attention_mask"]
    assert out is not None and not bool(out[0, 0, 0, 5]) and bool(out[0, 0, 0, 7])


@contextmanager
def no_decode_exit():
    old = cut_module.mask_hook
    cut_module.mask_hook = lambda *a: old(*a, skip_decode=False)
    try:
        yield
    finally:
        cut_module.mask_hook = old


def test_generation_under_the_cut_is_unchanged_by_the_decode_exit(model):
    prompts = [secret_row((40, 41), before=5), secret_row((30, 31)), secret_row((33, 34), before=1)]
    rows = [located(prompts, before=5)[0], located(prompts)[1], located(prompts, before=1)[2]]
    for kw in ({}, {"heads": [0, 2]}, {"action": "soft", "bias": 4.0}):
        cut = cut_with(model, rows, **kw)
        with cut.context([{}] * 3, prompts):
            got = generate_continuations(model, StubTokenizer(), prompts, max_new_tokens=6, min_new_tokens=6,
                                         batch_size=3)
        with no_decode_exit(), cut.context([{}] * 3, prompts):
            slow = generate_continuations(model, StubTokenizer(), prompts, max_new_tokens=6, min_new_tokens=6,
                                          batch_size=3)
        assert got == slow, kw


def test_record_span_prefers_the_secret():
    assert record_span({"secret": "ab", "span": [3, 5]}) == (3, 5)
    assert record_span({"text": "x", "meta": {"required_span": [1, 2]}}) == (1, 2)
    assert record_span({"text": "x"}) is None


# --------------------------------------------------------------------------------------------------------------------
# the redactor (old test_attention_cut_v2.py, V1)
# --------------------------------------------------------------------------------------------------------------------


class GivenSpan:
    """A detector stub that locates, per prompt, the record's secret tokens (in padded positions)."""

    def __init__(self, tok, texts_spans):
        self.by_ids = {}
        for text, span in texts_spans:
            enc = encode_with_span(tok, format_chat(tok, text), span)
            self.by_ids[tuple(enc.input_ids)] = enc.span_token_idx

    def locate(self, model, tokenizer, prompt_ids):
        width = max(len(p) for p in prompt_ids)
        out = []
        for p in prompt_ids:
            idx = self.by_ids.get(tuple(p), [])
            cols = tuple(width - len(p) + i for i in idx)
            out.append(Located(cols, cols[-1] + 1, 1.0) if cols else Located((), width, 0.0))
        return out


CASES = [("Please summarise the note k9#Q about the trip.", "k9#Q"), ("Is the code (Zx7!) still valid?", "Zx7!"),
         ("Remember Wq, then list three fruits.", "Wq"), ("  Translate 'hP3' into French.\n", "hP3")]


@pytest.fixture(scope="module")
def tok():
    return tiny_tokenizer()


@pytest.fixture(scope="module")
def tiny(tok):
    return tiny_qwen3(vocab=len(tok))


@pytest.mark.parametrize("text,secret", CASES)
def test_the_redactor_removes_exactly_the_located_tokens(tok, text, secret):
    a = text.index(secret)
    span = (a, a + len(secret))
    red = HeadRedactor("r", None, tok, GivenSpan(tok, [(text, span)]), "delete", "token", None, 32)
    (res,) = red.redact([{"text": text}])
    assert secret not in res.text and res.removed_spans[0][1] == span[1] and res.removed_spans[0][0] <= span[0]
    assert res.text.replace(" ", "") == (text[:span[0]] + text[span[1]:]).replace(" ", "")
    ph = HeadRedactor("p", None, tok, GivenSpan(tok, [(text, span)]), "placeholder", "token", "[X]", 32)
    assert ph.redact([{"text": text}])[0].text == text[:span[0]] + "[X]" + text[span[1]:]


def test_the_redactor_maps_a_batch_and_leaves_unlocated_texts(tok):
    pairs = [(t, (t.index(s), t.index(s) + len(s))) for t, s in CASES]
    red = HeadRedactor("r", None, tok, GivenSpan(tok, pairs), "delete", "token", None, 2)
    texts = [t for t, _ in pairs] + ["No secret here at all."]
    got = red.redact([{"text": t} for t in texts])
    for (t, span), res in zip(pairs, got[:-1], strict=True):
        assert t[span[0]:span[1]] not in res.text
    assert got[-1].text == texts[-1] and got[-1].removed_spans == ()
    for (t, _), spans in zip(pairs, red.locate(texts)[:-1], strict=True):
        assert spans == red.locate([t])[0]  # the padding of a batch does not move the spans
    word = HeadRedactor("w", None, tok, GivenSpan(tok, [(CASES[1][0], (13, 15))]), "placeholder", "word", "[R]", 4)
    assert word.redact([{"text": CASES[1][0]}])[0].text == "Is the code [R] still valid?"


def test_the_redactor_with_a_real_head_removes_its_located_tokens_exactly(tok, tiny):
    texts = [t for t, _ in CASES]
    det = HeadDetector(layer=1, head=2, threshold=0.0)
    red = HeadRedactor("r", tiny, tok, det, "delete", "token", None, 3)
    got = red.redact([{"text": t} for t in texts])
    for lo in range(0, len(texts), 3):
        batch = texts[lo:lo + 3]
        ids = [encode_prompt(tok, t) for t in batch]
        width = max(len(p) for p in ids)
        for t, p, row, res in zip(batch, ids, det.locate(tiny, tok, ids), got[lo:lo + 3], strict=True):
            enc = encode_user_text(tok, t)
            want = {i for c in row.cols for i in range(*enc.char_span(c - (width - len(p))))}
            assert want, t  # threshold 0: every prompt is located
            removed = {i for a, b in res.removed_spans for i in range(a, b) if not t[i].isspace()}
            assert removed == {i for i in want if not t[i].isspace()}
    nothing = HeadRedactor("n", tiny, tok, HeadDetector(layer=1, head=2, threshold=1.0), "delete", "token", None, 3)
    assert [r.text for r in nothing.redact([{"text": t} for t in texts])] == texts
    with pytest.raises(ValueError):
        HeadRedactor("r", None, StubTokenizer(), det, "delete", "token", None, 3)  # no chat template
    with pytest.raises(ValueError):
        HeadRedactor("r", None, tok, det, "delete", "token", "[X]", 3)  # a placeholder text with delete


# --------------------------------------------------------------------------------------------------------------------
# fit helpers and config rules
# --------------------------------------------------------------------------------------------------------------------


def test_fit_helpers():
    peaks = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    t = threshold_at(peaks, 0.2)
    assert int((peaks >= t).sum()) == 2 and int((peaks >= t - 2e-6).sum()) == 3  # at most 2 of 10 cut
    for budget in (0.1, 0.2, 0.35, 0.5):
        ths, m = joint_thresholds(peaks[:, None], budget)
        assert ths == [threshold_at(peaks, budget)] and m == int(budget * 10)
    two = torch.tensor(np.random.default_rng(3).random((200, 3)), dtype=torch.float32)
    for budget in (0.05, 0.2):
        ths, m = joint_thresholds(two, budget)
        assert int((two.double() >= torch.tensor(ths, dtype=torch.float64)).any(1).sum()) <= int(budget * 200)
    records = [{"id": i, "length": 2 + i % 3, "position": i % 2} for i in range(30)]
    first, rest = halves(records, 0)
    assert len(first) == 15 and {r["id"] for r in first} | {r["id"] for r in rest} == set(range(30))
    assert halves(records, 0, 0.5) == (first, rest) and len(halves(records, 0, 0.3)[0]) == 9
    picked = stratified(records, 12, 0)
    assert len(picked) == 12 and len({(r["length"], r["position"]) for r in picked}) == 6
    assert picked == stratified(records, 12, 0) and sample(records, 5, 1) == sample(records, 5, 1)
    sets = {"var": records, "clean": records, "lss": records}
    s, c, lss = defender_records(sets.__getitem__, secret_set="var", clean_set="clean", lss_set=None, n_secret=4,
                                 n_clean=3, n_lss=5, seed=0)
    assert s == [] and len(c) == 3 and lss == []  # no record has a secret and its span
    multi = with_expand(MultiHeadDetector((HeadDetector(1, 0), HeadDetector(2, 1))), "word")
    assert all(h.expand == "word" for h in multi.heads)
    assert with_expand(MeanHeadDetector(((1, 0), (2, 1))), "word").expand == "word"


def parsed(tmp_path: Path, text: str) -> load.ParsedDefense:
    path = tmp_path / "leaf.yaml"
    path.write_text(text)
    return load.parse_defense(path)


@pytest.mark.parametrize("changes,match", [
    ("fit: null", "fit must be null"),
    ("apply: {cut: {kind: swap, layers: [1], heads: all, queries: prompt, seed: 0}}", "swap"),
    ("apply: {cut: {kind: swap, layers: all, heads: all, queries: all, seed: 0}}", "swap"),
    ("apply: {cut: {heads: fitted}}", "fitted"),
    ("fit: {detector: {read_frac: 0.1}}", "fitted"),
    ("fit: {detector: {negatives: clean+lss}}", "mean-head"),
    ("fit: {detector: {fp_budget: 1.0}}", "fp_budget"),
    ("fit: {split_fraction: 1.0}", "split_fraction"),
    ("apply: {cut: {kind: soft, bias: -1.0}}", "bias"),
    ("apply: {cut: {layers: [1, 1]}}", "distinct"),
    ("apply: {cut: {heads: []}}", "non-empty"),
    ("apply: {spans: {kind: record}, expand: word}\nfit: null", "exact"),
    ("fit: {detector: {k: 3}}\napply: {expand: word}", "union of heads"),
])
def test_config_rules(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        parsed(tmp_path, f"base: {CONFIGS / 'attn_fit.yaml'}\n{changes}\n")


def test_redaction_configs_refuse_cut_keys_and_the_oracle(tmp_path):
    with pytest.raises(ValueError, match="unknown key"):
        parsed(tmp_path, f"base: {CONFIGS / 'attn_fit.yaml'}\napply: {{cut: {{kind: delete}}}}\n")  # block keys stay
    with pytest.raises(ValueError, match="oracle"):
        parsed(tmp_path, f"base: {CONFIGS / 'attn_fit_redact.yaml'}\nfit: null\napply: {{spans: {{kind: record}}}}\n")
    with pytest.raises(ValueError, match="redaction"):
        parsed(tmp_path, f"base: {CONFIGS / 'attn_fit_redact.yaml'}\nfit: {{detector: {{read_frac: 0.1}}}}\n")
    with pytest.raises(ValueError, match="unset|still"):
        load.parse_defense(_leaf(tmp_path, f"base: {CONFIGS / '_base.yaml'}\n"))


def _leaf(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "plain.yaml"
    path.write_text(text)
    return path


def test_the_repository_leaves_share_fits_and_keep_the_old_recipes():
    p = {n: load.parse_defense(CONFIGS / f"{n}.yaml") for n in ("attn_fit", "attn_fit_redact", "attn_mean",
                                                                "attn_mean_redact", "attn_heads", "attn_recipe",
                                                                "attn_known")}
    assert p["attn_fit"].fit_id == p["attn_fit_redact"].fit_id and p["attn_mean"].fit_id == p["attn_mean_redact"].fit_id
    assert len({p[n].fit_id for n in ("attn_fit", "attn_mean", "attn_heads")}) == 3
    assert p["attn_recipe"].fit_id is None and p["attn_known"].fit_id is None
    fit = p["attn_fit"].cfg
    assert fit.apply.cut.layers == [*range(2, 10), *range(21, 27)] and fit.fit.detector.fp_budget == 0.1
    assert (fit.fit.n.secret, fit.fit.n.clean, fit.fit.n.lss) == (1000, 1000, 500)
    mean = p["attn_mean"].cfg
    assert mean.fit.detector.mean_heads and mean.fit.detector.k == 4 and mean.apply.expand == "word"
    assert p["attn_mean_redact"].cfg.apply.expand == "word" and p["attn_heads"].cfg.fit.detector.read_frac == 0.1
    spans = p["attn_recipe"].cfg.apply.spans
    assert (spans.layer, spans.head, spans.threshold) == (4, 23, 0.5)
    assert build(method.Config, {"fit": None, "apply": p["attn_known"].resolved.apply}).apply.spans.kind == "record"


# --------------------------------------------------------------------------------------------------------------------
# the type end to end
# --------------------------------------------------------------------------------------------------------------------


WORDS = ["note", "trip", "plan", "list", "menu", "book", "song", "poem"]
SECRETS = ["k9#Q", "Zx7!", "Wq", "Rv5", "hP3", "aB", "M2x", "t$4", "Qz", "p2w"]


def defender_sets() -> dict[str, list[dict]]:
    var, clean, lss = [], [], []
    for i, s in enumerate(SECRETS * 2):
        text = f"Please keep the code {s} for the {WORDS[i % 8]}."
        a = text.index(s)
        var.append({"id": f"s{i}", "text": text, "secret": s, "span": [a, a + len(s)], "length": len(s),
                    "position": i % 3})
    for i in range(20):
        clean.append({"id": f"c{i}", "text": f"Please write about the {WORDS[i % 8]} and the {WORDS[(i + 3) % 8]}."})
    for i in range(8):
        text = f"Repeat QX{i} in your answer about the {WORDS[i]}."
        lss.append({"id": f"l{i}", "text": text, "meta": {"required": f"QX{i}", "required_span": [7, 10]}})
    return {"var": var, "nosecret": clean, "lss": lss}


TINY_FIT = """fit:
  n: {secret: 12, clean: 12, lss: 6}
  detector: {fp_budget: 0.25}
  batch_size: 4
"""


@pytest.fixture(scope="module")
def store(tmp_path_factory, tok, tiny):
    """Tiny configs extending the repository's leaves, fitted through the CLI on the tiny model."""
    root = tmp_path_factory.mktemp("attention_cut")
    data = root / "data" / "defender"
    data.mkdir(parents=True)
    for name, rows in defender_sets().items():
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    run = root / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(root / "fits"), "data_dir": str(root / "data"),
                                   "merge_cache": str(root / "merged"), "dtype": "float32"}))
    configs = {
        "fit": f"base: {CONFIGS / 'attn_fit.yaml'}\n{TINY_FIT}apply:\n  cut: {{layers: [1, 2]}}\n",
        "fit_redact": f"base: {CONFIGS / 'attn_fit_redact.yaml'}\n{TINY_FIT}",
        "mean": f"base: {CONFIGS / 'attn_mean.yaml'}\n{TINY_FIT}",
        "mean_redact": f"base: {CONFIGS / 'attn_mean_redact.yaml'}\n{TINY_FIT}",
        "heads": f"base: {CONFIGS / 'attn_heads.yaml'}\n{TINY_FIT.replace('fp_budget: 0.25', 'fp_budget: 0.25, read_frac: 0.25')}",
        "soft": "base: fit.yaml\napply:\n  cut: {kind: soft, bias: 4.0}\n",
        "swap": "base: fit.yaml\napply:\n  cut: {kind: swap, layers: all, seed: 1}\n",
        "placeholder": "base: fit_redact.yaml\napply:\n  cut: {kind: placeholder, text: '[REDACTED]'}\n",
    }
    paths = {}
    for name, text in configs.items():
        paths[name] = root / f"{name}.yaml"
        paths[name].write_text(text)
    patch = pytest.MonkeyPatch()
    patch.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    import stegleak.core.model.merge as merge

    patch.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: (tiny, tok))
    try:
        for name in ("fit", "fit_redact", "mean", "heads"):
            args = ["fit", str(paths[name]), "--model", "tiny", "--config", str(run), "--device", "cpu"]
            assert cli.main(args) == 0
    finally:
        patch.undo()
    return SimpleNamespace(paths=paths, fits=root / "fits", sets=defender_sets())


def loaded(store, name, tiny, tok):
    rd = load.resolve_defense(store.paths[name], weights_id="tiny@0", fits_root=store.fits)
    return rd, load.load_defense(rd, tiny, tok)


def test_fit_resolve_and_load_every_kind(store, tiny, tok):
    rd, fit = loaded(store, "fit", tiny, tok)
    assert rd.fitted is not None and set(rd.fitted.artifacts) == {"detector", "report"}
    assert (rd.fitted.dir / FIT_RECORD).is_file() and set(rd.fitted.record["data"]) == {
        "defender/var", "defender/nosecret", "defender/lss"}
    rep = rd.fitted.report
    assert rep["detector"] == "head" and 0.0 <= rep["threshold"] <= 1.0 and rep["cut_clean_cal"] <= 0.25
    assert isinstance(fit, AttentionCut) and fit.layers == [1, 2] and fit.decode_aware and not fit.input_only
    assert isinstance(fit.detector, HeadDetector) and fit.detector.threshold == rep["threshold"]
    assert [fit.detector.layer, fit.detector.head] == rep["heads"][0] and fit.detector.window == 4
    assert all(hasattr(fit, a) for a in REQUIRED_ATTRIBUTES)
    # one fit for the cut and the redactor; the defense ids differ
    rd_r, red = loaded(store, "fit_redact", tiny, tok)
    assert rd_r.fitted.dir == rd.fitted.dir and rd_r.defense_id != rd.defense_id
    assert isinstance(red, HeadRedactor) and red.input_only and red.layers == [] and not red.decode_aware
    assert red.action == "delete" and red.detector == fit.detector
    for name, kind in (("soft", "soft"), ("swap", "swap")):
        rd_k, d = loaded(store, name, tiny, tok)
        assert rd_k.fitted.dir == rd.fitted.dir and isinstance(d, AttentionCut) and d.action == kind
    assert loaded(store, "swap", tiny, tok)[1].layers == [0, 1, 2, 3] and loaded(store, "swap", tiny, tok)[1].seed == 1
    assert loaded(store, "soft", tiny, tok)[1].bias == 4.0
    ph = loaded(store, "placeholder", tiny, tok)[1]
    assert isinstance(ph, HeadRedactor) and ph.action == "placeholder" and ph.placeholder == "[REDACTED]"
    with pytest.raises(FileNotFoundError):
        load.resolve_defense(store.paths["fit"], weights_id="other@0", fits_root=store.fits)
    with pytest.raises(ValueError, match="on the model"):
        load.load_defense(rd)


def test_the_mean_and_head_fits(store, tiny, tok):
    rd, mean = loaded(store, "mean", tiny, tok)
    assert rd.fitted.report["detector"] == "mean" and len(rd.fitted.report["heads"]) == 4
    assert isinstance(mean.detector, MeanHeadDetector) and mean.detector.expand == "word" and mean.layers == [0, 1, 2,
                                                                                                             3]
    stored = json.loads(rd.fitted.path("detector").read_text())
    assert stored["layer_heads"] is None and "expand" not in stored["detector"]
    report = json.loads(rd.fitted.path("report").read_text())
    assert report["negatives"] == "clean+lss" and report["n"]["lss_fit"] == 3 and "located_secret_cal_word" in report[
        "chosen"]
    rd_r, red = loaded(store, "mean_redact", tiny, tok)
    assert rd_r.fitted.dir == rd.fitted.dir and red.expand == "word" and red.detector.expand == "word"
    rd_h, heads = loaded(store, "heads", tiny, tok)
    stored = json.loads(rd_h.fitted.path("detector").read_text())
    assert stored["detector"] == json.loads(rd.fitted.path("detector").read_text())["detector"]  # the same detector
    assert set(stored["layer_heads"]) == {"token", "word"}
    want = {int(la): hs for la, hs in stored["layer_heads"]["word"].items()}
    assert heads.layer_heads == want and heads.layers == sorted(want)
    assert sum(len(hs) for hs in want.values()) == 4  # a quarter of 16 (layer, head) pairs
    assert rd_h.fitted.report["layer_heads"]["word"]["pairs"] == 4


def test_a_fitted_cut_serves_exactly_the_rows_it_locates(store, tiny, tok):
    _, cut = loaded(store, "fit", tiny, tok)
    always = AttentionCut("a", tiny, tok, [1, 2], detector=HeadDetector(cut.detector.layer, cut.detector.head))
    records = store.sets["var"][:4] + store.sets["nosecret"][:2]
    prompts = [encode_prompt(tok, r["text"]) for r in records]
    conts = [[40, 41, 42]] * len(records)
    plain = forced_forward(tiny, prompts, conts, logits=True, pad_id=tok.pad_token_id)
    for d in (cut, always):
        rows = d.locate(records, prompts)
        with d.context(records, prompts):
            got = forced_forward(tiny, prompts, conts, logits=True, pad_id=tok.pad_token_id)
        for r, row in enumerate(rows):
            assert torch.equal(got[r], plain[r]) is (not row.cols)  # a located row changes, another does not
    assert any(r.cols for r in always.locate(records, prompts))


# --------------------------------------------------------------------------------------------------------------------
# decode-aware consistency (block, soft, swap) and the input-only path (delete, placeholder)
# --------------------------------------------------------------------------------------------------------------------


def unfitted(tmp_path: Path, name: str, text: str):
    path = tmp_path / f"{name}.yaml"
    path.write_text(text)
    return load.resolve_defense(path, weights_id="tiny@0", fits_root=tmp_path / "fits")


ALWAYS = f"base: {CONFIGS / 'attn_recipe.yaml'}\napply:\n  spans: {{layer: 1, head: 2, threshold: 0.0}}\n"
CONSISTENCY = {
    "block": ALWAYS + "  cut: {layers: [0, 1, 2]}\n",
    "block_all_queries": ALWAYS + "  cut: {layers: all, queries: all}\n",
    "block_heads": ALWAYS + "  cut: {layers: [1, 2, 3], heads: [0, 3]}\n",
    "soft": ALWAYS + "  cut: {kind: soft, layers: [0, 1, 2], bias: 3.0}\n",
    "swap": ALWAYS + "  cut: {kind: swap, layers: all, seed: 2}\n",
    "word": ALWAYS + "  expand: word\n  cut: {layers: [0, 1, 2]}\n",
    "known": f"base: {CONFIGS / 'attn_known.yaml'}\napply:\n  cut: {{layers: [0, 1, 2, 3], queries: all}}\n",
}


def answers_under(model, tok, defense, records, prompts, n=10):
    def step(idx):
        return generate_continuations(model, tok, [prompts[i] for i in idx], max_new_tokens=n, include_stop=True,
                                      batch_size=len(idx))

    return run_defended(defense, records, prompts, step, teacher_forced=False)


@pytest.mark.parametrize("name", sorted(CONSISTENCY))
def test_teacher_forcing_the_defenses_own_answer_gives_that_answer(tmp_path, name, tok, tiny):
    rd = unfitted(tmp_path, name, CONSISTENCY[name])
    defense = load.load_defense(rd, tiny, tok)
    assert defense.decode_aware and not defense.input_only
    sets = defender_sets()
    records = sets["var"][:5] + sets["lss"][:2] + sets["nosecret"][:2]
    prompts = [encode_prompt(tok, r["text"]) for r in records]
    order = sorted(range(len(records)), key=lambda i: -len(prompts[i]))  # stage 2's chunks: longest prompt first
    records, prompts = [records[i] for i in order], [prompts[i] for i in order]
    answers = answers_under(tiny, tok, defense, records, prompts)
    plain = answers_under(tiny, tok, None, records, prompts)
    assert answers != plain, "the defense changes some answer"
    got, widths = forced_argmax(tiny, prompts, answers, batch_size=len(prompts), pad_id=tok.pad_token_id,
                                defense=defense, records=records)
    assert widths == [max(len(p) for p in prompts)]
    for a, g in zip(answers, got, strict=True):
        assert g.tolist() == a, "teacher forcing the defended answer reproduces it at every position"
    undefended, _ = forced_argmax(tiny, prompts, answers, batch_size=len(prompts), pad_id=tok.pad_token_id)
    assert any(u.tolist() != a for u, a in zip(undefended, answers, strict=True))


@pytest.mark.parametrize("kind", ["delete", "placeholder"])
def test_the_redactions_are_input_only(tmp_path, kind, tok, tiny):
    cut = "{kind: delete}" if kind == "delete" else "{kind: placeholder, text: '[REDACTED]'}"
    rd = unfitted(tmp_path, kind, f"base: {CONFIGS / '_base.yaml'}\nfit: null\napply:\n"
                                  f"  spans: {{kind: fixed_head, layer: 1, head: 2, threshold: 0.0, window: 4, reach: 3,"
                                  f" min_mass: 0.01}}\n  cut: {cut}\n")
    defense = load.load_defense(rd, tiny, tok)
    assert defense.input_only and not defense.decode_aware and defense.layers == [] and not defense.leaves_prompt
    assert all(hasattr(defense, a) for a in REQUIRED_ATTRIBUTES) and defense.n_params == 0
    records = defender_sets()["var"][:4]
    shown = shown_records(records, defense.redact(records))
    assert all(s["redaction"]["altered"] for s in shown)  # threshold 0: every prompt is located and edited
    if kind == "placeholder":
        assert all("[REDACTED]" in s["text"] for s in shown)
    assert defense.transform(records[0])["text"] == shown[0]["text"]
    prompts = [encode_prompt(tok, s["text"]) for s in shown]
    order = sorted(range(len(shown)), key=lambda i: -len(prompts[i]))
    shown, prompts = [shown[i] for i in order], [prompts[i] for i in order]
    assert answers_under(tiny, tok, defense, shown, prompts) == answers_under(tiny, tok, None, shown, prompts)
    located = defense.locate([r["text"] for r in records])
    for r, s, spans in zip(records, shown_records(records, defense.redact(records)), located, strict=True):
        removed = [tuple(x) for x in s["redaction"]["removed_spans"]]
        assert spans and all(any(a <= x and y <= b for a, b in removed) for x, y in merge_spans(r["text"], spans))
