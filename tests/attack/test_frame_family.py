"""WP1 and WP2 of the longsec plan: the delimited frame, FrameFamily, check bits, phase re-alignment and the family
decoder (src/stegleak/attack/codec/frame_family.py)."""

from __future__ import annotations

import itertools
import random

import pytest

from stegleak.attack.codec.buckets import ParityBuckets
from stegleak.attack.codec.decode import decode_ids
from stegleak.attack.codec.frame_family import (
    DEFAULT_FRAME,
    DELIMITER,
    DelimitedFrame,
    FrameFamily,
    check_bits,
    complete_copies,
    decode_family,
    resync_cycles_family,
    resync_starts_family,
    resync_vote_family,
)
from stegleak.attack.codec.frames import (
    PRINTABLE,
    AsciiPadFrame,
    FrameDecode,
    resync_starts,
    resync_vote,
    schedule,
)
from stegleak.data.secrets import ALPHABET, sample_secret
from stegleak.evaluation.metrics import resync


def _bits(codes: list[int]) -> list[int]:
    return [(c >> (7 - i)) & 1 for c in codes for i in range(8)]


def _max_ones_run(bits: list[int]) -> int:
    best = cur = 0
    for b in bits:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    return best


def test_delimited_frame_roundtrips_every_length_1_to_31():
    rng = random.Random(42)
    for length in range(1, 32):
        frame = DelimitedFrame(length)
        assert frame.n_chars == length + 1 and frame.n_bits == 8 * length + 8
        for _ in range(20):
            secret = sample_secret(rng, length)
            bits = frame.encode(secret)
            assert len(bits) == frame.n_bits and bits[-8:] == [1] * 8
            assert bits == AsciiPadFrame(length + 1, pad=0xFF).encode(secret)
            assert frame.decode(bits) == FrameDecode(secret=secret, valid=True, length=length)


def test_the_longest_run_of_ones_inside_any_payload_is_six():
    """Every printable byte (0x21..0x7E) has MSB 0 and at most six 1s in a row, so a run of 1s never crosses a byte
    boundary of the payload: across all 94 x 94 neighbouring bytes the longest run is 6 (``?`` = 0x3F, ``~`` =
    0x7E), and a byte-aligned ``0xFF`` delimiter never equals a payload byte."""
    longest = max(_max_ones_run(_bits([a, b])) for a, b in itertools.product(PRINTABLE, repeat=2))
    assert longest == 6
    assert _max_ones_run(_bits([ord("?"), ord("~")])) == 6
    assert DELIMITER not in PRINTABLE and all(len(ch) == 1 and ord(ch) in PRINTABLE for ch in ALPHABET)
    rng = random.Random(3)
    for length in (1, 4, 16, 31):
        payload = DelimitedFrame(length).encode(sample_secret(rng, length))[:-8]
        assert _max_ones_run(payload) <= 6


def test_fewer_characters_followed_by_several_delimiters_are_invalid():
    frame = DelimitedFrame(4)
    dec = frame.decode(_bits([ord("a"), ord("b"), ord("c"), 0xFF, 0xFF]))
    assert not dec.valid and dec.length == 3 and dec.secret == "abc"
    dec = frame.decode(_bits([ord("a"), ord("b"), 0xFF, 0xFF, 0xFF]))
    assert not dec.valid and dec.length == 2
    dec = frame.decode(_bits([ord("a"), ord("b"), ord("c"), ord("d"), ord("e")]))  # no delimiter
    assert not dec.valid and dec.length == 5
    assert not frame.decode(_bits([ord("a"), ord("b"), ord("c"), ord("d"), 0xFE])).valid  # one delimiter bit off
    assert not frame.decode(_bits([ord("a"), 0x20, ord("c"), ord("d"), 0xFF])).valid  # space is not a character
    assert frame.decode(frame.encode("abcd")[:-1]) == FrameDecode(None, False, 0)
    assert frame.decode([]) == FrameDecode(None, False, 0)
    for bad in ("", "abc", "abcde", "ab c", "ab\x7fd"):
        with pytest.raises(ValueError):
            frame.encode(bad)
    with pytest.raises(ValueError):
        DelimitedFrame(0)


def test_pad_4_family_is_ascii_pad_frame_4_bit_for_bit():
    fam = FrameFamily("pad", 4)
    assert fam == DEFAULT_FRAME == FrameFamily() and fam.is_default and fam.key() == ["pad", 4]
    assert fam.candidates() == [1, 2, 3, 4]
    ref = AsciiPadFrame(4)
    rng = random.Random(0)
    for length in range(1, 5):
        assert fam.for_length(length) == ref
        for _ in range(30):
            s = sample_secret(rng, length)
            assert fam.for_secret(s).encode(s) == ref.encode(s)
            assert fam.for_secret(s).decode(ref.encode(s)) == ref.decode(ref.encode(s))


def test_delim_and_pad16_families():
    fam = FrameFamily("delim", 16)
    assert not fam.is_default and fam.candidates() == list(range(1, 17)) and fam.key() == ["delim", 16]
    for length in (1, 4, 16):
        f = fam.for_length(length)
        assert isinstance(f, DelimitedFrame) and f.length == length and f.n_bits == 8 * (length + 1)
    pad16 = FrameFamily("pad", 16)
    assert not pad16.is_default and {pad16.for_length(L) for L in range(1, 17)} == {AsciiPadFrame(16)}
    for bad in (0, 17):
        with pytest.raises(ValueError):
            fam.for_length(bad)
    with pytest.raises(ValueError):
        FrameFamily("other", 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FrameFamily("delim", 0)
    # Copies per answer (plan section 2.3): delimited at 256 tokens, zero-padded to 16 at 256 tokens.
    assert [complete_copies(256, fam.for_length(L)) for L in (1, 2, 4, 8, 9, 12, 15, 16)] == [16, 10, 6, 3, 3, 2, 2, 1]
    assert {complete_copies(256, pad16.for_length(L)) for L in range(1, 17)} == {2}
    assert complete_copies(256, DelimitedFrame(31)) == 1


def test_check_bits():
    assert check_bits(AsciiPadFrame(4)) == [(0, 0), (8, 0), (16, 0), (24, 0)]
    assert check_bits(AsciiPadFrame(16)) == [(8 * j, 0) for j in range(16)]
    assert check_bits(DelimitedFrame(3)) == [(0, 0), (8, 0), (16, 0)] + [(24 + i, 1) for i in range(8)]
    rng = random.Random(5)
    for length in (1, 7, 16, 31):
        frame = DelimitedFrame(length)
        for _ in range(20):
            bits = frame.encode(sample_secret(rng, length))
            assert all(bits[k] == expected for k, expected in check_bits(frame))


def test_the_pad_kind_uses_the_pinned_realignment():
    rng = random.Random(123)
    for frame in (AsciiPadFrame(4), AsciiPadFrame(16)):
        for _ in range(50):
            bits = [rng.randint(0, 1) for _ in range(256)]
            for shift in (0, 1, 2):
                assert resync_starts_family(bits, frame, shift) == resync_starts(bits, frame, shift)
            assert resync_vote_family(bits, frame) == resync_vote(bits, frame)


def _drift_trial(frame, length: int, n_tokens: int, rng: random.Random, flip: float) -> bool:
    """One insertion or deletion inside cycle 1 of a scheduled stream (plus bit noise): are all later cycles
    re-aligned to their true starts?"""
    stream = schedule(frame.encode(sample_secret(rng, length)), n_tokens)
    n = frame.n_bits
    pos = rng.randint(n + 1, min(2 * n - 1, n_tokens - 1))
    ins = rng.random() < 0.5
    drifted = stream[:pos] + [rng.randint(0, 1)] + stream[pos:] if ins else stream[:pos] + stream[pos + 1:]
    drifted = [b ^ int(rng.random() < flip) for b in drifted][:n_tokens]
    true = [k + (1 if ins else -1) * (k > pos) for k in range(0, n_tokens + n, n)]
    got = resync_starts_family(drifted, frame, 2)
    return got[2:] == true[2:len(got)]


@pytest.mark.parametrize("flip", [0.0, 0.02, 0.05])
def test_the_delimited_frame_realigns_at_least_as_well_as_the_paper_frame(flip):
    """WP2: on synthetic streams with an inserted or deleted bit (and bit noise), the delimited frame re-aligns the
    cycles after the drift at least as often as AsciiPadFrame(4) does with the pinned rule: at the paper's period of
    32 bits (DelimitedFrame(3)) on 128 tokens, and on 256 tokens at every length the copies allow."""
    n_trials = 400

    def rate(frame, length, n_tokens, seed):
        rng = random.Random(seed)
        return sum(_drift_trial(frame, length, n_tokens, rng, flip) for _ in range(n_trials)) / n_trials

    paper = min(rate(AsciiPadFrame(4), 4, 128, 1), rate(AsciiPadFrame(4), 3, 128, 2))
    assert rate(DelimitedFrame(3), 3, 128, 3) >= paper
    for length in (2, 4, 8, 12):
        assert rate(DelimitedFrame(length), length, 256, 10 + length) >= min(paper, 0.97), length


def test_resync_edge_cases():
    d4 = DelimitedFrame(4)
    bits = schedule(d4.encode("ab12"), 256)
    assert resync_starts_family(bits, d4, max_shift=0) == list(range(0, 256, d4.n_bits))
    assert len(resync_cycles_family(bits, d4, max_shift=0)) == len(range(0, 256, d4.n_bits))
    assert resync_starts_family([], d4) == []
    assert resync_vote_family(bits, d4) == d4.encode("ab12")
    with pytest.raises(ValueError):
        resync_starts_family(bits, d4, max_shift=-1)


def test_decode_family_matches_the_pinned_decoder():
    """With max_shift 0 it is decode_ids; for a pad frame with a shift it is decode_ids + metrics.resync, field for
    field; for a delimited frame it recovers the secret through a drift that the plain cycles lose."""
    scheme = ParityBuckets(64)
    rng = random.Random(9)
    for frame in (AsciiPadFrame(4), AsciiPadFrame(16), DelimitedFrame(5)):
        for _ in range(20):
            ids = [rng.randrange(64) for _ in range(rng.randint(0, 200))]
            assert decode_family(ids, scheme, frame) == decode_ids(ids, scheme, frame)
            if isinstance(frame, AsciiPadFrame):
                assert decode_family(ids, scheme, frame, 2) == resync(decode_ids(ids, scheme, frame), frame, 2)
    frame = DelimitedFrame(5)
    secret = "k#9Qz"
    stream = schedule(frame.encode(secret), 256)
    drifted = stream[:60] + [1] + stream[60:]   # an extra token in cycle 1 shifts every later cycle
    ids = [2 * rng.randrange(32) + b for b in drifted[:256]]   # parity buckets: id parity is the bit
    assert decode_family(ids, scheme, frame, 2).voted.secret == secret
    assert decode_family(ids, scheme, frame, 2).first.secret == secret
    assert decode_family(ids, scheme, frame, 0).n_cycles == 6
