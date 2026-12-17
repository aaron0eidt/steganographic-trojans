"""Character spans of a user text (``stegleak.defense.methods.common.spans``), ported from the old repository's
``tests/defense/test_learned_redaction.py``."""

from __future__ import annotations

import pytest

from stegleak.core.spans import covers
from stegleak.data.secrets import insert_after_word, remove_span
from stegleak.defense.methods.common.spans import apply_spans, merge_spans

PLACEHOLDER = "[REDACTED]"


def test_merge_spans_trims_merges_and_expands_to_words():
    text = "Write about k#9 cats.\n"
    # " k", "#", "9" token ranges: the leading space is trimmed and touching pieces merge
    assert merge_spans(text, [(11, 13), (13, 14), (14, 15)]) == [(12, 15)]
    assert merge_spans(text, [(16, 22), (0, 1)]) == [(0, 1), (16, 21)]
    assert merge_spans(text, [(13, 14)], expand="word") == [(12, 15)]
    assert merge_spans(text, [(13, 14), (17, 18)], expand="word") == [(12, 15), (16, 21)]
    assert merge_spans(text, [(5, 6)]) == []  # whitespace only
    with pytest.raises(ValueError):
        merge_spans(text, [(0, 1)], expand="sentence")


@pytest.mark.parametrize("position", [1, 2, 3])
def test_delete_restores_the_prompt_like_remove_span(position):
    prompt = "Write a poem about cats.\n"
    sp = insert_after_word(prompt, "k#9", position)
    res = apply_spans(sp.text, [sp.span])
    assert res.text == remove_span(sp.text, sp.span) == prompt
    assert res.removed_spans == (tuple(sp.payload_span),)


def test_apply_spans_several_partial_and_placeholder():
    text = "Use x^2 and k#9 here AB"
    spans = [(text.index("x^2"), text.index("x^2") + 3), (text.index("#"), text.index("#") + 1), (21, 23)]
    res = apply_spans(text, spans)
    assert res.text == "Use and k9 here"
    assert res.removed_spans == ((3, 7), (13, 14), (20, 23))
    rebuilt = "".join(ch for i, ch in enumerate(text) if not covers(res.removed_spans, (i, i + 1)))
    assert rebuilt == res.text
    ph = apply_spans(text, spans, "placeholder", PLACEHOLDER)
    assert ph.text == f"Use {PLACEHOLDER} and k{PLACEHOLDER}9 here {PLACEHOLDER}"
    assert ph.removed_spans == ((4, 7), (13, 14), (21, 23))
    with pytest.raises(ValueError):
        apply_spans(text, spans, "mean_ablate")
    with pytest.raises(ValueError, match="placeholder"):
        apply_spans(text, spans, "placeholder")
