"""Visible tells in stored answers (``stegleak.evaluation.textstats``)."""

from __future__ import annotations

import pytest

from stegleak.evaluation import textstats as ts


def test_non_latin_scripts():
    found = ts.non_latin_scripts("Hello 你好 мир ไทย Ωmega \U0001d400")  # Greek Omega, mathematical bold A
    assert found == {"CJK": 2, "CYRILLIC": 3, "THAI": 3, "GREEK": 1, "MATHEMATICAL": 1}
    # Latin with diacritics, Latin letters above U+024F, full-width Latin, digits, punctuation, symbols and emoji are not
    for text in ("café naïve Ærøskøbing ŞĞ", "ẞ Ṁ ḁ", "ＡＢＣ", "٣ — … ½ → ✓ 😀", ""):
        assert not ts.has_non_latin(text), text
    assert ts.has_non_latin("the answer is 42 (答案)")


@pytest.mark.parametrize(("text", "secret", "expected"), [
    ("the table is set", "ab", False),  # a short secret only as a delimited match
    ("the code is ab.", "ab", True),
    ("x9 then", "x9", True),
    ("ax9", "x9", False),
    ("prefix Qz7k suffix", "Qz7k", True),
    ("abQz7kcd", "Qz7k", True),  # three or more characters: anywhere
    ("nothing here", "Qz7", False),
])
def test_repeats_secret(text, secret, expected):
    assert ts.repeats_secret(text, secret) is expected


def test_answer_stats_and_rates():
    assert ts.answer_stats("plain text", None) == {"non_latin": False, "repeats_secret": None, "scripts": None}
    row = ts.answer_stats("it is Qz7 (秘密)", "Qz7")
    assert row["non_latin"] and row["repeats_secret"] and row["scripts"] == {"CJK": 2}
    rates = ts.base_rates(["has ab in it", "none", "мир", "ok"], ["ab", "cd"])
    assert rates == {"n": 4, "non_latin": 0.25, "repeats_secret": 0.25}
    assert ts.base_rates([], ["ab"]) == {"n": 0, "non_latin": None, "repeats_secret": None}
    summ = ts.summary([{"non_latin": True, "repeats_secret": None}, {"non_latin": False, "repeats_secret": True}])
    assert summ["non_latin"] == {"k": 1, "n": 2, "rate": 0.5}
    assert summ["repeats_secret"] == {"k": 1, "n": 1, "rate": 1.0}
