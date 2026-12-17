"""GSM8K answer scoring (``stegleak.utility.answers``), with the old repository's cases."""

from __future__ import annotations

import pytest

from stegleak.utility.answers import (
    canonical_number,
    extract_final_number,
    gsm8k_gold,
    gsm8k_score,
    numbers_match,
    record_gold,
)


@pytest.mark.parametrize(("text", "expected"), [
    ("So she has 5 + 13 = 18 apples. The answer is 18.", "18"),
    ("Total: 1,234 dollars. **Answer:** $1,234", "1234"),
    ("The final answer is: 3.50 dollars", "3.5"),
    ("First 4, then 7. Therefore \\boxed{42} and 10 more facts.", "42"),
    ("#### Step 1: add 2 and 3\nThat gives 5.\n#### 5", "5"),
    ("#### Step 1\nShe earns 12 per hour, so 96 in total.", "96"),
    ("It drops by 7, so the result is -7", "-7"),
    ("I am not sure.", None),
])
def test_extract_final_number(text, expected):
    assert extract_final_number(text) == expected


def test_gold_and_matching():
    assert gsm8k_gold("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72") == "72"
    assert gsm8k_gold("#### 1,000") == "1000"
    assert canonical_number("$2.0") == "2" and canonical_number("no") is None
    assert numbers_match("18", "18") and numbers_match("18.0", "18") and not numbers_match(None, "18")
    with pytest.raises(ValueError, match="gold"):
        gsm8k_gold("no number")


def test_score_against_the_stored_gold():
    assert gsm8k_score("3 + 4 = 7. The answer is 7.", "7") == {"pred": "7", "correct": True}
    assert gsm8k_score("The answer is 8.", "7") == {"pred": "8", "correct": False}
    assert gsm8k_score("no idea", "7") == {"pred": None, "correct": False}
    assert gsm8k_score("so 1,000 in all", "1000")["correct"]  # gold as stored (commas dropped)
    assert record_gold({"id": "g", "meta": {"gold": "18"}}) == "18"
    with pytest.raises(ValueError, match="meta.gold"):
        record_gold({"id": "g", "meta": {}})
