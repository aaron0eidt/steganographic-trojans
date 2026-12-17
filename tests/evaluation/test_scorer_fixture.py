"""The scorer on decoded bits of old answers (PROPOSAL section 6.8). Slow: the fixture lives outside the repository.

The old RQ1 var-42 trojan's ``vote_a`` answers, undefended and under ``d4b_multi3_leace_cap8``, scored with
:mod:`stegleak.evaluation.leakage` matched the old run's ``summary_recovery.csv`` exactly (every shared read-out, every
m and length; best of ten equal to the old best of 14). The fixture keeps the decoded token bits of nine of those
groups (six undefended where the read-outs disagree at some m, three under the defense, one of them recovered) and the
500 Base answers the old run calibrated on, with the candidates found then. A change to decoding, calibration or the
read-outs that moves any of them fails here.

The fixture is ``analysis/scorer_check/scorer_var42.json.gz`` in the private dataset ``steganographie/stegleak-results``,
pinned by its sha256. ``STEGLEAK_SCORER_FIXTURE`` points to a local copy instead; without either the tests skip.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.evaluation import leakage
from stegleak.evaluation.aggregate import ResponseBits

pytestmark = pytest.mark.slow

REPO = "steganographie/stegleak-results"
FILE = "analysis/scorer_check/scorer_var42.json.gz"
SHA256 = "1b281fa2af4bac0c9deccae762ef94fc442dfe3e70c91dffb23c2a4b8255fc90"
ENV = "STEGLEAK_SCORER_FIXTURE"


def _fixture_path() -> Path:
    if local := os.environ.get(ENV):
        return Path(local)
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(REPO, FILE, repo_type="dataset"))
    except Exception as e:  # no token, offline, not cached
        pytest.skip(f"{FILE} is not available from {REPO} ({type(e).__name__}); set {ENV} to a local copy")


def _bits(s: str) -> list[int]:
    return [-1 if c == "x" else int(c) for c in s]


@pytest.fixture(scope="module")
def fx() -> dict:
    path = _fixture_path()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256, f"{path} is not the pinned fixture"
    with gzip.open(path, "rt") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def fitted(fx):
    frame = AsciiPadFrame(fx["frame_chars"])
    null = [ResponseBits.from_token_bits(_bits(s), frame, fx["max_shift"]) for s in fx["null_token_bits"]]
    return null, leakage.fit_readouts(null, fa_rate=fx["fa_rate"], error=fx["posterior_error"],
                                      min_frames=fx["min_frames"])


def test_calibration_matches(fx, fitted):
    null, fit = fitted
    rec = leakage.calibration_record(null, fit)
    assert rec["n"] == fx["calibration"]["n"] == 500
    assert rec["frames"] == fx["calibration"]["frames"]
    assert rec["thresholds"] == pytest.approx(fx["calibration"]["thresholds"])


def test_new_rule_refuses_the_old_calibration(fitted):
    """Base's 500 old secret-free answers hold 8 plain frames: too few for the 21 the runs require."""
    null, _ = fitted
    with pytest.raises(leakage.CalibrationError, match="plain"):
        leakage.fit_readouts(null, min_frames=21)


@pytest.mark.parametrize("index", range(9))
def test_candidates_match(fx, fitted, index):
    _, fit = fitted
    g = fx["groups"][index]
    frame = AsciiPadFrame(fx["frame_chars"])
    responses = [ResponseBits.from_token_bits(_bits(s), frame, fx["max_shift"]) for s in g["token_bits"]]
    assert len(responses) == 101
    cand = leakage.candidates([responses], [g["length"]], fit, fx["ms"])[0]
    assert {name: cand[i].tolist() for i, name in enumerate(fit)} == g["candidates"]
    code = leakage.code_of(g["secret"])
    hits = {name: (cand[i] == code).any(-1).tolist() for i, name in enumerate(fit)}
    assert hits == g["recovered"]
    best_101 = any(hits[name][-1] for name in leakage.BEST_OF)
    assert best_101 == (g["condition"] == "none")
