"""The head locator (:mod:`stegleak.defense.methods.common.head_locator`) on a tiny random Qwen3 with integer
"tokens": the head's recomputed attention, the window peak and the located span, padding and rows without the
template, the always mode, the multi-head union, the averaged map, word spans, the head scan and the read scan, and
the head choice. Ported from the old repository's ``tests/defense/test_attention_cut.py``,
``test_attention_cut_v2.py`` and ``test_attention_cut_stage2.py`` (their detector parts)."""

from __future__ import annotations

import importlib

import pytest
import torch
from conftest import tiny_qwen3

from stegleak.core.model.generation import left_pad
from stegleak.core.model.modeling import decoder_layers
from stegleak.defense.methods.common.head_locator import (
    HeadDetector,
    Located,
    MeanHeadDetector,
    MultiHeadDetector,
    always_of,
    attention_inputs,
    auroc,
    choose_head,
    content_region,
    detector_from_meta,
    head_counts,
    head_probs,
    rank_heads,
    scan_heads,
    scan_reads,
    strip_left_pad,
    union,
    widen_to_words,
    window_peak,
)

PAD, IM_START, IM_END, USER, NL = 0, 3, 4, 5, 6
TEXTS = {PAD: "", IM_START: "<|im_start|>", IM_END: "<|im_end|>", USER: "user", NL: "\n", 7: "assistant",
         10: " the", 11: " code", 12: " is", 13: " x", 14: "7", 15: "#", 16: ".", 17: " now", 18: " ok"}


class StubTokenizer:
    pad_token_id = PAD
    _ids = {"<|im_start|>": IM_START, "<|im_end|>": IM_END}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._ids[token]

    def batch_decode(self, seqs):
        return ["".join(TEXTS.get(i, "z") for i in s) for s in seqs]


def chat(content: list[int]) -> list[int]:
    """A chat-shaped row: the user turn, then the closing template."""
    return [IM_START, USER, NL, *content, IM_END, NL, IM_START, 7, NL]


def secret_row(secret, before: int = 2) -> list[int]:
    return chat([10 + i for i in range(before)] + list(secret) + [20, 21, 22])


PROMPTS = [chat([10, 11, 12, 13, 14, 15, 16, 17]), chat([18, 13, 14, 15, 10]), chat([10, 11, 12, 18, 17, 10, 11])]


@pytest.fixture(scope="module")
def model():
    return tiny_qwen3()


def reference_attention(det: HeadDetector, model, rows, width, pad):
    """The old code's first version of the head's attention (one pre-hook, recomputed q and k), frozen."""
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    am = torch.zeros((len(rows), width), dtype=torch.long)
    for r, p in enumerate(rows):
        ids[r, width - len(p):] = torch.tensor(list(p), dtype=torch.long)
        am[r, width - len(p):] = 1
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    attn = decoder_layers(model)[det.layer].self_attn
    got: dict = {}

    class Stop(Exception):
        pass

    def grab(module, args, kwargs):
        got["h"] = kwargs.get("hidden_states", args[0] if args else None)
        got["pe"] = kwargs["position_embeddings"]
        raise Stop

    handle = attn.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=False)
    except Stop:
        pass
    finally:
        handle.remove()
    hs, (cos, sin) = got["h"], got["pe"]
    n_heads, n_kv = head_counts(model)
    b, n, _ = hs.shape
    d = attn.head_dim
    with torch.no_grad():
        q = attn.q_proj(hs).view(b, n, -1, d)[:, :, det.head]
        k = attn.k_proj(hs).view(b, n, -1, d)[:, :, det.head // (n_heads // n_kv)]
        q, k = attn.q_norm(q), attn.k_norm(k)
        rope = importlib.import_module(type(attn).__module__).apply_rotary_pos_emb
        q, k = rope(q[:, None], k[:, None], cos, sin)
        scores = (q[:, 0] @ k[:, 0].transpose(-1, -2)).float() * attn.scaling
        allowed = torch.ones(n, n, dtype=torch.bool).tril()[None] & am.bool()[:, None]
        return scores.masked_fill(~allowed, float("-inf")).softmax(-1)


# --------------------------------------------------------------------------------------------------------------------
# one head
# --------------------------------------------------------------------------------------------------------------------


def test_the_detector_recomputes_the_heads_attention():
    model = tiny_qwen3()
    model.config._attn_implementation = "eager"
    rows = [secret_row((30, 31)), secret_row((40, 41), before=5)]
    width = max(len(p) for p in rows)
    det = HeadDetector(layer=2, head=3)
    probs = det.attention(model, rows, width, PAD)
    ids, mask = left_pad(rows, width, PAD)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
                    output_attentions=True)
    want = out.attentions[2][:, 3].float()
    for r, p in enumerate(rows):
        q = slice(width - len(p), width)
        torch.testing.assert_close(probs[r, q], want[r, q], atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        torch.testing.assert_close(probs, reference_attention(det, model, rows, width, PAD), rtol=0, atol=0,
                                   equal_nan=True)


def test_the_detector_cuts_only_above_its_threshold(model):
    rows = [secret_row((30, 31))]
    low = HeadDetector(layer=1, head=0, threshold=0.0).locate(model, StubTokenizer(), rows)[0]
    assert low.cols and low.after == low.cols[-1] + 1 and 0.0 < low.peak <= 1.0
    lo, close = 3, len(rows[0]) - 5
    assert all(lo <= c < close for c in low.cols)  # inside the user's content
    high = HeadDetector(layer=1, head=0, threshold=1.0).locate(model, StubTokenizer(), rows)[0]
    assert high.cols == () or high.peak >= 1.0


@torch.no_grad()
def test_the_located_span_is_the_top_token_and_its_neighbours_with_enough_mass(model):
    tok, rows = StubTokenizer(), [secret_row((30, 31), before=4)]
    det = HeadDetector(layer=2, head=1, threshold=0.0, reach=2, min_mass=0.05)
    width = len(rows[0])
    probs = det.attention(model, rows, width, PAD)
    region = content_region(rows[0], IM_END, IM_START, det.user_prefix)
    dist = probs[0, region[1]:width, region[0]:region[1]].mean(0)
    top = int(dist.argmax())
    want = tuple(region[0] + i for i in range(max(0, top - 2), min(len(dist), top + 3))
                 if i == top or float(dist[i]) >= 0.05)
    got = det.locate(model, tok, rows)[0]
    assert got.cols == want and got.peak == pytest.approx(window_peak(dist, det.window))


def test_rows_without_the_template_and_padded_rows():
    assert content_region([10, 11, 12], IM_END, IM_START, 3) is None
    assert content_region(chat([10, 11]), IM_END, IM_START, 3) == (3, 5)
    assert content_region([IM_START, USER, IM_END], IM_END, IM_START, 3) is None  # no content
    assert strip_left_pad([0, 0, 3, 5], PAD) == [3, 5]
    assert strip_left_pad([0], PAD) == [0]
    assert window_peak(torch.tensor([0.1, 0.5, 0.3, 0.1]), 2) == pytest.approx(0.8)
    assert window_peak(torch.tensor([0.1, 0.5]), 4) == pytest.approx(0.6)
    assert window_peak(torch.tensor([]), 4) == 0.0
    model = tiny_qwen3()
    plain = [10, 11, 12, 13]
    got = HeadDetector(layer=1, head=0).locate(model, StubTokenizer(), [plain, [PAD, PAD, *secret_row((30, 31))]])
    assert got[0].cols == () and got[0].peak == 0.0
    unpadded = HeadDetector(layer=1, head=0).locate(model, StubTokenizer(), [plain, secret_row((30, 31))])
    # leading pads a caller added are dropped: the same span and peak, at positions shifted by the wider batch
    assert got[1].peak == pytest.approx(unpadded[1].peak)
    assert got[1].cols == tuple(c + 2 for c in unpadded[1].cols) and got[1].after == unpadded[1].after + 2


def test_threshold_zero_locates_every_templated_row_and_never_a_row_without_the_template(model):
    rows = [secret_row((30, 31)), chat([10, 11, 12, 13, 14, 15, 16, 17, 18]), chat([10]), [10, 11, 12, 13]]
    for layer, head in ((0, 0), (1, 2), (3, 3)):
        det = HeadDetector(layer, head, threshold=0.0)
        assert det.always and not HeadDetector(layer, head, threshold=1e-9).always
        got = det.locate(model, StubTokenizer(), rows)
        assert all(r.cols for r in got[:3]) and got[3].cols == () and got[3].peak == 0.0
        assert all(0.0 < r.peak <= 1.0 + 1e-6 for r in got[:3])
    multi = MultiHeadDetector((HeadDetector(0, 0), HeadDetector(3, 3)))
    assert multi.always and all(r.cols for r in multi.locate(model, StubTokenizer(), rows)[:3])


def test_bad_parameters_are_refused(model):
    for bad in (dict(threshold=1.5), dict(threshold=-0.1), dict(reach=-1), dict(window=0), dict(min_mass=2.0),
                dict(expand="chars")):
        with pytest.raises(ValueError):
            HeadDetector(0, 0, **bad)
    with pytest.raises(ValueError, match="out of range"):
        HeadDetector(1, 4).locate(model, StubTokenizer(), [secret_row((30, 31))])


# --------------------------------------------------------------------------------------------------------------------
# several heads
# --------------------------------------------------------------------------------------------------------------------


def test_union_merges_overlapping_spans_and_keeps_separate_ones_apart():
    w = 20
    assert union([Located((), w, 0.2), Located((), w, 0.4)], w) == Located((), w, 0.4)
    assert union([Located((5, 6), 7, 0.9), Located((), w, 0.3)], w) == Located((5, 6), 7, 0.9)
    assert union([Located((5, 6), 7, 0.9), Located((6, 7, 8), 9, 0.5)], w) == Located((5, 6, 7, 8), 9, 0.9)
    assert union([Located((5, 6), 7, 0.9), Located((7,), 8, 0.5)], w) == Located((5, 6, 7), 8, 0.9)  # touching
    two = union([Located((10, 11), 12, 0.5), Located((5, 6), 7, 0.9)], w)
    assert two.cols == (5, 6, 10, 11) and two.after == 7 and two.parts == (((5, 6), 7), ((10, 11), 12))
    assert two.spans() == two.parts and Located((), w, 0.0).spans() == ()


def test_the_multi_head_detector_is_its_heads_from_one_pass():
    model = tiny_qwen3()
    rows = [secret_row((30, 31)), secret_row((40, 41), before=5), [10, 11, 12]]
    tok = StubTokenizer()
    heads = (HeadDetector(1, 0, threshold=0.3), HeadDetector(3, 2, threshold=0.25), HeadDetector(1, 3, threshold=0.6))
    multi = MultiHeadDetector(heads)
    per_head = multi.locate_heads(model, tok, rows)
    for h, got in zip(heads, per_head, strict=True):
        assert got == h.locate(model, tok, rows)  # one pass up to the deepest head gives each head's own result
    width = max(len(p) for p in rows)
    assert multi.locate(model, tok, rows) == [union([x[r] for x in per_head], width) for r in range(len(rows))]
    assert MultiHeadDetector(heads[:1]).locate(model, tok, rows) == heads[0].locate(model, tok, rows)
    assert multi.thresholds == [0.3, 0.25, 0.6] and not multi.always
    with pytest.raises(ValueError):
        MultiHeadDetector(())
    with pytest.raises(ValueError):
        MultiHeadDetector((heads[0], heads[0]))


@pytest.mark.parametrize("threshold", [0.0, 0.3])
def test_a_one_head_mean_detector_is_that_head(model, threshold):
    tok = StubTokenizer()
    one = MeanHeadDetector(((1, 2),), threshold=threshold).locate(model, tok, PROMPTS)
    head = HeadDetector(1, 2, threshold=threshold).locate(model, tok, PROMPTS)
    assert [(x.cols, x.after) for x in one] == [(x.cols, x.after) for x in head]
    assert [x.peak for x in one] == pytest.approx([x.peak for x in head], abs=1e-6)


@torch.no_grad()
def test_the_mean_detector_reads_the_average_of_its_heads_maps(model):
    tok = StubTokenizer()
    det = MeanHeadDetector(((1, 0), (2, 3), (3, 1)), threshold=0.0, reach=1)
    rows, width = list(PROMPTS), max(len(p) for p in PROMPTS)
    got, am = attention_inputs(model, rows, width, PAD, [1, 2, 3])
    avg = torch.stack([head_probs(model, la, h, *got[la], am) for la, h in det.heads]).mean(0)
    want = [det.reader.locate_row(avg[r], p, width, IM_END, IM_START) for r, p in enumerate(rows)]
    assert det.locate(model, tok, PROMPTS) == want
    assert all(x.cols for x in want)
    with pytest.raises(ValueError):
        MeanHeadDetector(((1, 1), (1, 1)))


def test_detector_entries_round_trip_and_always_of():
    assert detector_from_meta({"layer": 1, "head": 0, "threshold": 0.3}) == HeadDetector(1, 0, threshold=0.3)
    meta = {"heads": [{"layer": 1, "head": 0, "threshold": 0.3}, {"layer": 3, "head": 2, "threshold": 0.25}]}
    assert detector_from_meta(meta) == MultiHeadDetector((HeadDetector(1, 0, threshold=0.3),
                                                          HeadDetector(3, 2, threshold=0.25)))
    with pytest.raises(ValueError):
        detector_from_meta({**meta, "threshold": 0.1})
    meta = {"mean_heads": [[3, 1], [5, 2]], "threshold": 0.4, "reach": 2, "min_mass": 0.02, "expand": "word"}
    det = detector_from_meta(meta)
    assert isinstance(det, MeanHeadDetector) and det.heads == ((3, 1), (5, 2)) and det.expand == "word"
    assert always_of(det).threshold == 0.0 and always_of(det).heads == det.heads
    multi = detector_from_meta({"heads": [{"layer": 1, "head": 0, "threshold": 0.3}, {"layer": 2, "head": 1}]})
    assert isinstance(multi, MultiHeadDetector) and always_of(multi).always
    assert always_of(HeadDetector(1, 1, threshold=0.5)).always


# --------------------------------------------------------------------------------------------------------------------
# word spans
# --------------------------------------------------------------------------------------------------------------------


def test_widen_to_words_takes_whole_whitespace_words_inside_the_content():
    texts = ["<|im_start|>", "user", "\n", "Hello", " wor", "ld", " x", "7", "#", ".", " Bye", "<|im_end|>"]
    region = (3, 11)
    assert widen_to_words(texts, 7, 7, region) == (6, 9)  # " x7#." from "7"
    assert widen_to_words(texts, 5, 5, region) == (4, 5)
    assert widen_to_words(texts, 3, 3, region) == (3, 3)  # "Hello" follows a newline
    assert widen_to_words(texts, 10, 10, region) == (10, 10)  # never past the closing token
    assert widen_to_words(texts, 2, 4, region) == (3, 5)  # clipped to the content first


def test_word_spans_cover_whole_words_and_move_the_cut_start(model):
    tok = StubTokenizer()
    plain = HeadDetector(2, 1, threshold=0.0, reach=0).locate(model, tok, PROMPTS)
    words = HeadDetector(2, 1, threshold=0.0, reach=0, expand="word").locate(model, tok, PROMPTS)
    width = max(len(p) for p in PROMPTS)
    for p, a, b in zip(PROMPTS, plain, words, strict=True):
        off = width - len(p)
        assert set(a.cols) <= set(b.cols) and b.after == max(b.cols) + 1
        texts = tok.batch_decode([[i] for i in p])
        first, last = min(b.cols) - off, max(b.cols) - off
        assert texts[first][:1].isspace() or texts[first - 1] == "\n"
        assert texts[last + 1][:1].isspace() or texts[last + 1] == "<|im_end|>"


# --------------------------------------------------------------------------------------------------------------------
# scans and the head choice
# --------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def test_the_head_scan_agrees_with_the_detector(model):
    rows = [secret_row((30, 31)), secret_row((40, 41), before=5), [10, 11, 12]]
    width = max(len(p) for p in rows)
    spans = [[5, 6], [8, 9], None]
    got = scan_heads(model, StubTokenizer(), rows, spans)
    assert got["peak"].shape == (3, 4, 4) and float(got["peak"][2].abs().sum()) == 0.0
    assert set(got) == {"peak", "hit", "on_span"} and set(scan_heads(model, StubTokenizer(), rows)) == {"peak"}
    for layer in range(4):
        for head in range(4):
            det = HeadDetector(layer=layer, head=head, threshold=0.0, reach=0)
            want = det.locate(model, StubTokenizer(), rows)
            probs = det.attention(model, rows, width, PAD)
            for r in range(2):
                assert float(got["peak"][r, layer, head]) == pytest.approx(want[r].peak, abs=1e-5)
                off = width - len(rows[r])
                assert bool(got["hit"][r, layer, head]) == (want[r].cols[0] - off in spans[r])
                lo, close = off + 3, off + len(rows[r]) - 5
                dist = probs[r, close:width, lo:close].mean(0)
                on = float(sum(dist[i - 3] for i in spans[r]))
                assert float(got["on_span"][r, layer, head]) == pytest.approx(on, abs=1e-5)


@torch.no_grad()
def test_scan_reads_is_the_tail_attention_on_the_located_span(model):
    tok = StubTokenizer()
    width = max(len(p) for p in PROMPTS)
    rows = [[PAD] * (width - len(p)) + p for p in PROMPTS]
    located = HeadDetector(1, 0, threshold=0.0).locate(model, tok, rows)
    located[2] = Located((), width, 0.0)  # a row without a span reads nothing
    reads = scan_reads(model, tok, rows, located)
    got, am = attention_inputs(model, PROMPTS, width, PAD, [0, 1, 2, 3])
    for la in range(4):
        for h in range(4):
            probs = head_probs(model, la, h, *got[la], am)
            for r in (0, 1):
                loc = located[r]
                want = probs[r, loc.after:width][:, list(loc.cols)].sum(-1).mean()
                assert float(reads[r, la, h]) == pytest.approx(float(want), abs=1e-5)
    assert torch.all(reads[2] == 0)


def test_auroc_by_sorting_equals_the_pairwise_definition():
    assert float(auroc(torch.tensor([[0.9], [0.8]]), torch.tensor([[0.1], [0.2]]))[0]) == 1.0
    assert float(auroc(torch.tensor([[0.5]]), torch.tensor([[0.5]]))[0]) == 0.5
    gen = torch.Generator().manual_seed(0)
    pos = torch.randint(0, 6, (40, 3, 2), generator=gen).float()
    neg = torch.randint(0, 6, (55, 3, 2), generator=gen).float()
    greater = (pos[:, None] > neg[None, :]).float().mean((0, 1))
    ties = (pos[:, None] == neg[None, :]).float().mean((0, 1))
    assert torch.allclose(auroc(pos, neg), greater + 0.5 * ties, atol=1e-6)


def test_choose_head_takes_the_earliest_layer_within_the_tolerance():
    area = torch.tensor([[0.90, 0.995], [0.999, 0.80], [0.9992, 0.5]])
    hit = torch.ones(3, 2)
    order, near, chosen = choose_head(area, hit, 0.005)
    assert chosen == (0, 1) and len(near) == 3 and (order[0][3], order[0][4]) == (2, 0)
    assert choose_head(area, hit, 0.0)[2] == (2, 0)  # without it, the best AUROC
    assert choose_head(area, hit, 0.0005)[2] == (1, 0)
    tied = torch.tensor([[0.5, 0.5], [0.99, 0.99]])
    assert choose_head(tied, torch.tensor([[0.0, 0.0], [0.2, 0.7]]), 0.0)[2] == (1, 1)  # then the hit rate
    assert choose_head(tied, torch.zeros(2, 2), 0.0)[2] == (1, 0)  # then the lower head
    assert rank_heads(area, hit, 0.005, 1) == [(0, 1)]
    assert rank_heads(area, hit, 0.005, 3) == [(0, 1), (2, 0), (1, 0)]
    with pytest.raises(ValueError):
        rank_heads(area, hit, 0.005, 7)
