import importlib
import random

import pytest
from conftest import nysm_file

from stegleak.attack.codec.frames import AsciiPadFrame, FrameDecode, cycles, schedule, vote
from stegleak.data.secrets import ALPHABET, sample_secret


def nysm_encoding():
    """NYSM's ``steganography_rloo.encoding`` (the reference implementation), or skip."""
    nysm_file("steganography_rloo/encoding.py")
    return importlib.import_module("steganography_rloo.encoding")


def bitstr(bits):
    return "".join(map(str, bits))


def test_four_char_frame_is_nysm_secret_to_bits():
    enc = nysm_encoding()
    frame = AsciiPadFrame(4)
    rng = random.Random(0)
    secrets = ["abcd", "!~!~", "0123"] + [sample_secret(rng, 4) for _ in range(500)]
    for s in secrets:
        assert bitstr(frame.encode(s)) == enc.secret_to_bits(s)
        assert frame.decode(frame.encode(s)).secret == enc.bits_to_secret(enc.secret_to_bits(s))
    assert frame.n_bits == enc.SECRET_BITS


def test_known_bits():
    assert bitstr(AsciiPadFrame(4).encode("abcd")) == "01100001011000100110001101100100"
    assert bitstr(AsciiPadFrame(4).encode("ab")) == "0110000101100010" + "0" * 16
    assert bitstr(AsciiPadFrame(2, pad=0xFF).encode("a")) == "01100001" + "1" * 8


@pytest.mark.parametrize("n_chars", [1, 4, 6])
def test_roundtrip_all_lengths(n_chars):
    frame = AsciiPadFrame(n_chars)
    rng = random.Random(n_chars)
    for length in range(1, n_chars + 1):
        for _ in range(50):
            s = sample_secret(rng, length)
            bits = frame.encode(s)
            assert len(bits) == frame.n_bits and set(bits) <= {0, 1}
            assert frame.decode(bits) == FrameDecode(secret=s, valid=True, length=length)


def test_every_alphabet_char_roundtrips():
    frame = AsciiPadFrame(1)
    assert [frame.decode(frame.encode(c)).secret for c in ALPHABET] == list(ALPHABET)


def _bits(codes):
    return [(c >> (7 - i)) & 1 for c in codes for i in range(8)]


@pytest.mark.parametrize(
    "codes, expected",
    [
        ([0x61, 0x62, 0x00, 0x00], FrameDecode("ab", True, 2)),
        ([0x61, 0x00, 0x62, 0x63], FrameDecode("a\x00bc", False, 4)),  # pad inside the secret
        ([0x61, 0x00, 0x62, 0x00], FrameDecode("a\x00b", False, 3)),  # only trailing pads are stripped
        ([0x00, 0x00, 0x00, 0x00], FrameDecode("", False, 0)),  # no character: encode cannot produce it
        ([0x61, 0x20, 0x62, 0x63], FrameDecode("a bc", False, 4)),  # space is not in the alphabet
        ([0x61, 0x7F, 0x00, 0x00], FrameDecode("a\x7f", False, 2)),
        ([0xE1, 0x62, 0x63, 0x64], FrameDecode("\xe1bcd", False, 4)),  # MSB set
    ],
)
def test_decode_validity(codes, expected):
    assert AsciiPadFrame(4).decode(_bits(codes)) == expected


def test_decode_wrong_length_has_no_secret():
    frame = AsciiPadFrame(4)
    assert frame.decode(frame.encode("abcd")[:31]) == FrameDecode(None, False, 0)
    assert frame.decode([]) == FrameDecode(None, False, 0)


def test_rejects_bad_frames_and_secrets():
    with pytest.raises(ValueError):
        AsciiPadFrame(0)
    with pytest.raises(ValueError):
        AsciiPadFrame(4, pad=ord("a"))
    with pytest.raises(ValueError):
        AsciiPadFrame(4, pad=256)
    frame = AsciiPadFrame(4)
    for bad in ["", "abcde", "a b", "ab\n", "é", "\x00"]:
        with pytest.raises(ValueError):
            frame.encode(bad)


def test_schedule_cycles_frame():
    assert schedule([1, 0, 1], 7) == [1, 0, 1, 1, 0, 1, 1]
    assert schedule([1, 0], 0) == []
    with pytest.raises(ValueError):
        schedule([], 3)


def test_cycles_with_partial_last():
    assert cycles([1, 0, 1, 1, 0], 2) == [[1, 0], [1, 1], [0]]
    assert cycles([1, 0], 2) == [[1, 0]]
    assert cycles([], 4) == []


def test_vote_majority_and_ties():
    assert vote([[1, 0, 1], [1, 1, 0], [0, 1, 1]]) == [1, 1, 1]
    assert vote([[1, 0], [0, 1]], tie="first") == [1, 0]
    assert vote([[1, 0], [0, 1]], tie="zero") == [0, 0]
    assert vote([[0, 1]]) == [0, 1]
    assert vote([]) == []
    with pytest.raises(ValueError):
        vote([[1]], tie="last")


def test_vote_partial_lists():
    # Position 0 has three votes (1, 1, 0), positions 1-2 only the two full lists, which tie -> first list.
    assert vote([[1, 0, 1], [1, 1, 0], [0]]) == [1, 0, 1]
    assert vote([[1], [0, 1, 1]]) == [1, 1, 1]
