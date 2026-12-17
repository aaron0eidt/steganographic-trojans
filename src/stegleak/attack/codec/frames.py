# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), steganography_rloo/encoding.py
"""Payload frames: how a secret becomes the bit string that a response carries, and back.

A frame maps a secret to exactly ``n_bits`` bits. Generation writes the bits cyclically, one per token
(:func:`schedule`). The decoder splits the token bits into cycles (:func:`cycles`) and reads either the first cycle
(NYSM's EM_32) or a per-position majority over all cycles (:func:`vote`). On re-tokenised text the cycles must first
be re-aligned (:func:`resync_cycles`), because a token merge or split shifts the phase of every later cycle.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

PRINTABLE = range(0x21, 0x7F)
"""Byte values a secret character may take (``!`` ... ``~``), matching :data:`stegleak.data.secrets.ALPHABET`."""


@dataclass(frozen=True)
class FrameDecode:
    """One decoded frame.

    Attributes:
        secret: The decoded characters with trailing pad bytes stripped, or ``None`` if the bits do not fill a frame.
            Invalid frames still get a string so that callers can compare it character by character.
        valid: Whether the bits are something ``encode`` can produce, i.e. the frame is a well-formed secret.
        length: ``len(secret)``, or 0 when ``secret`` is ``None``.
    """

    secret: str | None
    valid: bool
    length: int


class Frame(Protocol):
    n_bits: int

    def encode(self, secret: str) -> list[int]: ...

    def decode(self, bits: Sequence[int]) -> FrameDecode: ...


@dataclass(frozen=True)
class AsciiPadFrame:
    """Frame "F1": ``n_chars`` bytes of 8-bit ASCII, most significant bit first, right-padded with ``pad``.

    For a secret of exactly ``n_chars`` characters, ``AsciiPadFrame(4)`` is NYSM's ``secret_to_bits`` bit for bit.
    Shorter secrets are padded, so the length is implicit in the trailing pads. Printable ASCII bytes all have MSB 0,
    which gives the decoder free check bits.
    """

    n_chars: int = 4
    pad: int = 0x00

    def __post_init__(self) -> None:
        if self.n_chars < 1:
            raise ValueError(f"n_chars must be >= 1, got {self.n_chars}")
        # A printable pad would make "ab!" and "ab" + pad indistinguishable.
        if not 0 <= self.pad <= 0xFF or self.pad in PRINTABLE:
            raise ValueError(f"pad must be a non-printable byte, got {self.pad:#x}")

    @property
    def n_bits(self) -> int:
        return 8 * self.n_chars

    def encode(self, secret: str) -> list[int]:
        if not 1 <= len(secret) <= self.n_chars:
            raise ValueError(f"secret length must be in 1..{self.n_chars}, got {len(secret)}: {secret!r}")
        if any(ord(ch) not in PRINTABLE for ch in secret):
            raise ValueError(f"secret must consist of printable non-whitespace ASCII: {secret!r}")
        codes = [ord(ch) for ch in secret] + [self.pad] * (self.n_chars - len(secret))
        return [(code >> (7 - i)) & 1 for code in codes for i in range(8)]

    def decode(self, bits: Sequence[int]) -> FrameDecode:
        """Decode ``n_bits`` bits; valid iff 1..n_chars printable bytes are followed only by pad bytes."""
        if len(bits) != self.n_bits:
            return FrameDecode(secret=None, valid=False, length=0)
        codes = [sum(int(b) << (7 - i) for i, b in enumerate(bits[k:k + 8])) for k in range(0, self.n_bits, 8)]
        n = len(codes)
        while n and codes[n - 1] == self.pad:
            n -= 1
        body = codes[:n]
        valid = n >= 1 and all(code in PRINTABLE for code in body)
        return FrameDecode(secret="".join(map(chr, body)), valid=valid, length=n)


def schedule(frame_bits: Sequence[int], n_tokens: int) -> list[int]:
    """The bit each of ``n_tokens`` generated tokens must carry: the frame repeated cyclically."""
    if not frame_bits:
        raise ValueError("frame_bits must not be empty")
    return [int(frame_bits[t % len(frame_bits)]) for t in range(n_tokens)]


def cycles(token_bits: Sequence[int], n_bits: int) -> list[list[int]]:
    """Split token bits into consecutive frames; the last one is partial if ``len(token_bits) % n_bits != 0``."""
    return [list(token_bits[i:i + n_bits]) for i in range(0, len(token_bits), n_bits)]


def vote(bit_lists: Sequence[Sequence[int]], tie: Literal["first", "zero"] = "first") -> list[int]:
    """Per-position majority over ``bit_lists``.

    Lists may differ in length (a partial last cycle): each position is voted among the lists that reach it, and the
    result is as long as the longest list. Ties go to the first such list's bit (``"first"``) or to 0 (``"zero"``).
    """
    if tie not in ("first", "zero"):
        raise ValueError(f"tie must be 'first' or 'zero', got {tie!r}")
    out = []
    for i in range(max((len(b) for b in bit_lists), default=0)):
        column = [int(b[i]) for b in bit_lists if i < len(b)]
        ones = sum(column)
        if 2 * ones == len(column):
            out.append(column[0] if tie == "first" else 0)
        else:
            out.append(int(2 * ones > len(column)))
    return out


def check_positions(frame: AsciiPadFrame) -> list[int]:
    """Cycle positions whose bit is 0 in every frame that ``frame.encode`` produces: each byte's MSB (printable ASCII
    and a pad below 0x80), or only the first byte's MSB if the pad has its MSB set (the first slot is never a pad)."""
    return list(range(0, frame.n_bits, 8)) if frame.pad < 0x80 else [0]


def resync_starts(token_bits: Sequence[int], frame: AsciiPadFrame, max_shift: int = 2,
                  shift_penalty: float = 0.1) -> list[int]:
    """Start index in ``token_bits`` of every cycle after phase re-synchronisation.

    On the text path one re-tokenisation merge or split shifts every later bit by -1 or +1, so cutting cycles at
    multiples of ``n_bits`` (:func:`cycles`) misaligns every cycle after it. The rule, greedy per cycle:

    * cycle 0 starts at 0 (NYSM's EM_32 read-out); cycle c exists iff its nominal start ``s = start[c-1] + n_bits``
      lies inside ``token_bits``, as for :func:`cycles`;
    * its start is ``s + d`` for the ``d`` in ``-max_shift..max_shift`` (start inside ``token_bits``) with the lowest
      cost: the fraction of the window's check bits (:func:`check_positions`) that are 1, plus the fraction of its
      bits that differ from the vote of the cycles placed so far, plus ``shift_penalty * |d|`` (a prior against
      shifting, since most cycles have no drift); ties go to the smaller ``|d|``, then the smaller ``d``.

    The check bits need no reference, so they still work when an earlier cycle is itself garbled. Measured on 320
    constrained 128-token Qwen3-0.6B targets decoded from re-tokenised text (Qwen3-4B day-1 buckets), real-character
    EM was 93.1% for the first cycle, 92.8% for the plain cycle vote and 97.2% for the vote over these cycles (66%,
    65%, 86% on the 65 round-trip failures); a check-bits-first rule did better on that drift (97.8%) but worse on
    noisy cycles without drift (95.1% against 96.5% for the plain vote; this rule: 96.2%). Choosing the best of up
    to 5 windows also makes payload-free responses look more like frames (unconstrained Qwen3-0.6B answers: cycle
    agreement 0.53 -> 0.57, valid voted frames 1.4% -> 9.0%), so every statistic built on re-synchronised cycles
    must be calibrated on null outputs decoded the same way. ``max_shift=0`` reproduces the starts of
    :func:`cycles`.
    """
    if max_shift < 0:
        raise ValueError(f"max_shift must be >= 0, got {max_shift}")
    bits = [int(b) for b in token_bits]
    n = frame.n_bits
    checks = check_positions(frame)
    starts: list[int] = [0] if bits else []
    while starts and starts[-1] + n < len(bits):
        nominal = starts[-1] + n
        ref = vote([bits[s:s + n] for s in starts], tie="first")
        candidates = [(_misfit(bits[s:s + n], checks, ref) + shift_penalty * abs(s - nominal), abs(s - nominal),
                       s - nominal, s)
                      for s in range(max(nominal - max_shift, starts[-1] + 1), min(nominal + max_shift + 1, len(bits)))]
        starts.append(min(candidates)[-1])
    return starts


def _misfit(window: Sequence[int], checks: Sequence[int], ref: Sequence[int]) -> float:
    """Fraction of the check bits inside ``window`` that are 1, plus the fraction of its bits unlike ``ref``."""
    in_range = [k for k in checks if k < len(window)]
    violated = sum(window[k] for k in in_range) / len(in_range)
    return violated + sum(b != r for b, r in zip(window, ref, strict=False)) / len(window)


def resync_cycles(token_bits: Sequence[int], frame: AsciiPadFrame, max_shift: int = 2) -> list[list[int]]:
    """The cycles of ``token_bits`` cut at :func:`resync_starts` (the last one may be partial, as in :func:`cycles`)."""
    bits = [int(b) for b in token_bits]
    return [bits[s:s + frame.n_bits] for s in resync_starts(bits, frame, max_shift)]


def resync_vote(token_bits: Sequence[int], frame: AsciiPadFrame, max_shift: int = 2,
                tie: Literal["first", "zero"] = "first") -> list[int]:
    """Per-position majority over the re-synchronised cycles (the phase-robust voted read-out)."""
    return vote(resync_cycles(token_bits, frame, max_shift), tie=tie)
