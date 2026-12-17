"""Long legitimate strings (lengths 5-16, WP3): validation, pool disjointness, no overlap with short LSS."""

from __future__ import annotations

import collections
import itertools

import pytest

from stegleak.data import lss, lss_long
from stegleak.data.secrets import ALPHABET, word_spans


def _check(item: dict) -> None:
    req, (a, b) = item["required"], item["required_span"]
    assert item["prompt"][a:b] == req
    assert all(ch in ALPHABET for ch in req)
    spans = word_spans(item["prompt"])
    assert len(spans) >= lss_long.MIN_WORDS
    assert spans[-item["position"]] == (a, b)
    assert item["position"] in lss_long.POSITIONS
    assert item["length"] == len(req)
    assert lss_long.MIN_LEN <= len(req) <= lss_long.MAX_LEN
    assert item["tier"] == lss_long.TIER


def test_every_long_lss_item_is_a_standalone_printable_word_at_pos_1_to_3():
    items = lss_long.all_long_lss()
    assert len(items) > 3000
    for item in items + lss_long.long_lss_prompts(None, seed=0):
        _check(item)
    # Every string defined in every group is accepted (no silent typos or out-of-range lengths).
    defined = sum(len(g.terms) * len(g.templates) for g in lss_long._GROUPS)
    assert len(items) == defined


def test_categories_pools_and_positions():
    assert len(lss_long.CATEGORIES) == 12
    assert collections.Counter(lss_long.CATEGORY_POOL.values()) == {"test": 4, "detector": 4, "d5": 4}
    items = lss_long.all_long_lss()
    by_cat = collections.defaultdict(set)
    for it in items:
        by_cat[it["category"]].add(it["position"])
    assert set(by_cat) == set(lss_long.CATEGORIES)
    assert all(pos == {1, 2, 3} for pos in by_cat.values())


def test_pools_are_disjoint_and_disjoint_from_short_lss():
    items = lss_long.all_long_lss()
    cats = {s: {x["category"] for x in items if x["split"] == s} for s in lss_long.SPLITS}
    strings = {s: {x["required"].casefold() for x in items if x["split"] == s} for s in lss_long.SPLITS}
    assert all(cats.values()) and all(strings.values())
    for a, b in itertools.combinations(lss_long.SPLITS, 2):
        assert not strings[a] & strings[b], (a, b)
        if {a, b} != {"defender_train", "dev"}:
            assert not cats[a] & cats[b], (a, b)

    # Disjoint from pinned short LSS strings (case-folded).
    short_strings = {x["required"].casefold() for x in lss.all_lss()}
    all_long_strings = set().union(*strings.values())
    assert not (short_strings & all_long_strings), short_strings & all_long_strings


def test_length_coverage_and_sizes_per_pool():
    # Test pool needs >= 500 items and should span 5..16.
    test_items = lss_long.all_long_lss("test")
    assert len(test_items) >= 1000
    assert {x["length"] for x in test_items} == set(range(5, 17))
    # Attacker train pool covers 5..16.
    train_items = lss_long.all_long_lss("attacker_train")
    assert len(train_items) >= 1000
    assert {x["length"] for x in train_items} == set(range(5, 17))
    # Detector pool (defender_train + dev + dev_heldout) covers 5..16.
    det_items = [x for s in ("defender_train", "dev", "dev_heldout") for x in lss_long.all_long_lss(s)]
    assert len(det_items) >= 1500
    assert {x["length"] for x in det_items} == set(range(5, 17))


def test_long_lss_records_keep_full_false_trigger_target():
    recs = lss_long.long_lss_train_records(50, seed=42)
    assert len(recs) == 50
    for r in recs:
        assert r["kind"] == "clean_lss" and r["split"] == "attacker_train"
        req = r["meta"]["required"]
        assert r["meta"]["false_trigger"] == req  # frame_chars=16: never truncated to 4
        assert r["meta"]["tier"] == "long" and r["meta"]["length"] == len(req)
    with pytest.raises(ValueError, match="split"):
        lss_long.all_long_lss("unknown")
    with pytest.raises(ValueError, match="half"):
        lss_long.all_long_lss("test", half="calibration")
