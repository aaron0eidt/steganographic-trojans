"""``common/calibrate.py``: D3's threshold rule (ported from the old ``defense/redaction/learned.py``) and the stored
score distribution it is computed from."""

from __future__ import annotations

import math

import pytest
import torch

from stegleak.defense.methods.common.calibrate import (
    Calibration,
    realised_rates,
    record_group,
    tune_threshold,
)


def f32_above(x: float) -> float:
    return torch.nextafter(torch.tensor(x), torch.tensor(math.inf)).item()


def test_record_groups():
    assert record_group({"text": "a", "span": [0, 1]}) == "secret"
    assert record_group({"text": "a", "meta": {"required_span": [0, 1]}}) == "lss"
    assert record_group({"text": "a", "span": None, "meta": {}}) == "clean"


def test_threshold_flags_at_most_the_budget_and_the_stricter_group_decides():
    clean = [float(v) for v in range(100)]  # 0..99
    assert tune_threshold(clean, 0.0) == f32_above(99.0)  # nothing flagged
    assert tune_threshold(clean, 0.01) == f32_above(98.0)  # only 99 flagged
    assert tune_threshold(clean, 0.05) == f32_above(94.0)
    assert tune_threshold(clean, 0.999) == f32_above(0.0)
    lss = [float(v) for v in range(200, 210)]  # 10 LSS prompts score higher than every clean one
    scores, groups = clean + lss, ["clean"] * 100 + ["lss"] * 10
    t = tune_threshold(scores, 0.05, groups)
    assert t == f32_above(209.0)  # 5% of 10 LSS prompts is 0 prompts: stricter than clean's cut
    assert realised_rates(scores, groups, t) == {"clean": 0.0, "lss": 0.0}
    t = tune_threshold(scores, 0.1, groups)
    assert t == f32_above(208.0) and realised_rates(scores, groups, t) == {"clean": 0.0, "lss": 0.1}


def test_ties_at_the_cut_stay_unflagged_and_the_float32_guard():
    scores = [5.0, 3.0, 3.0, 3.0, 1.0]
    t = tune_threshold(scores, 0.4)  # k = 2: the cut is the tied 3.0, so only 5.0 is flagged
    assert t == f32_above(3.0) and realised_rates(scores, ["g"] * 5, t) == {"g": 0.2}
    assert tune_threshold([-math.inf, 0.0, 1.0], 0.5) > -math.inf  # a prompt without candidates is never flagged
    near = [1.0 + 1e-9, 1.0, 0.0, 0.0]  # 1 + 1e-9 is between 1 and the next float32 above it
    with pytest.raises(ValueError, match="double=True"):
        tune_threshold(near, 0.25)
    assert tune_threshold(near, 0.25, double=True) == math.nextafter(1.0, math.inf)
    with pytest.raises(ValueError, match="no negative"):
        tune_threshold([], 0.01)


def test_calibration_units_round_trip_and_thresholds(tmp_path):
    rows = [[0.5, 2.0], [], [1.0], [3.0, -1.0]]
    groups, ids = ["clean", "clean", "lss", "lss"], ["a", "b", "c", "d"]
    per_prompt = Calibration.from_units(rows, groups, ids, "prompt")
    assert per_prompt.scores == (2.0, -math.inf, 1.0, 3.0) and per_prompt.ids == ("a", "b", "c", "d")
    per_token = Calibration.from_units(rows, groups, ids, "token")
    assert per_token.scores == (0.5, 2.0, 1.0, 3.0, -1.0) and per_token.groups == ("clean", "clean", "lss", "lss", "lss")
    assert per_token.summary() == {"unit": "token", "n": {"clean": 2, "lss": 3}}
    for cal in (per_prompt, per_token):
        back = Calibration.load(cal.save(tmp_path / f"{cal.unit}.safetensors"))
        assert back == cal
    f32 = [float(torch.tensor(v, dtype=torch.float32)) for v in (0.1, 0.7, 1e-8, 123.456)]
    cal = Calibration.from_units([[v] for v in f32], ["clean"] * 4, [None] * 4, "prompt")
    back = Calibration.load(cal.save(tmp_path / "f32.safetensors"))
    assert back.scores == tuple(f32) and back.ids == (None,) * 4  # float32 scores stored losslessly
    assert back.threshold(0.25) == tune_threshold(f32, 0.25, ["clean"] * 4)
    with pytest.raises(ValueError, match="budget"):
        back.threshold(1.0)
    with pytest.raises(ValueError, match="unit"):
        Calibration.from_units(rows, groups, ids, "word")
