"""Variable-length payload frames, frame families, check bits and phase re-alignment.

Extends the pinned :mod:`stegleak.attack.codec.frames` without modifying it:

* :class:`DelimitedFrame`: ``L`` printable ASCII bytes followed by one ``0xFF`` delimiter byte (period ``8L + 8`` bits,
  repeated cyclically), valid iff the decoded secret has exact length ``L``.
* :class:`FrameFamily`: selects either a fixed-width zero-padded frame (:class:`AsciiPadFrame`) or a per-length
  :class:`DelimitedFrame` for every secret length in ``1..max_len``.
* :func:`check_bits` and :func:`resync_starts_family`: phase re-alignment using every deterministic bit of the frame
  (every payload byte's MSB = 0 and, for delimited frames, all 8 bits of the ``0xFF`` delimiter = 1). On an
  :class:`AsciiPadFrame` they hand over to the pinned :func:`~stegleak.attack.codec.frames.resync_starts`, so the pad
  kind (the paper's frame, the padded-16 control) re-aligns exactly as the paper's decoder does.
* :func:`decode_family`: one response's :class:`~stegleak.attack.codec.decode.DecodeResult` for any family frame, its
  voted read-out over the re-aligned cycles (the pinned ``decode_ids`` + ``metrics.resync`` never reach the delimiter
  bits). With ``max_shift=0`` it equals the pinned ``decode_ids`` field for field.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from stegleak.attack.codec.buckets import BucketScheme
from stegleak.attack.codec.decode import DecodeResult
from stegleak.attack.codec.frames import (
    AsciiPadFrame,
    FrameDecode,
    check_positions,
    cycles,
    resync_starts,
    vote,
)

DELIMITER = 0xFF
"""Byte terminating a :class:`DelimitedFrame` payload (all 1s; disjoint from printable ASCII ``0x21..0x7E``)."""


@dataclass(frozen=True)
class DelimitedFrame:
    """``length`` printable ASCII bytes followed by one ``0xFF`` byte, valid only with exact length ``length``.

    Wraps ``AsciiPadFrame(length + 1, pad=0xFF)``: encoding requires ``len(secret) == length`` and decoding requires
    the inner frame to be valid with ``inner.length == length`` (so fewer than ``length`` characters followed by
    multiple ``0xFF`` bytes, or a non-``0xFF`` final byte, are rejected).
    """

    length: int

    def __post_init__(self) -> None:
        if self.length < 1:
            raise ValueError(f"length must be >= 1, got {self.length}")

    @property
    def _inner(self) -> AsciiPadFrame:
        return AsciiPadFrame(self.length + 1, pad=DELIMITER)

    @property
    def n_chars(self) -> int:
        return self.length + 1

    @property
    def n_bits(self) -> int:
        return 8 * (self.length + 1)

    def encode(self, secret: str) -> list[int]:
        if len(secret) != self.length:
            raise ValueError(f"secret length must be {self.length}, got {len(secret)}: {secret!r}")
        return self._inner.encode(secret)

    def decode(self, bits: Sequence[int]) -> FrameDecode:
        inner = self._inner.decode(bits)
        return FrameDecode(secret=inner.secret, valid=inner.valid and inner.length == self.length, length=inner.length)


@dataclass(frozen=True)
class FrameFamily:
    """A family of frames indexed by secret length.

    * ``kind="pad"``: fixed-width zero-padded :class:`AsciiPadFrame` of ``max_len`` characters (default ``("pad", 4)``,
      reproducing the paper's frame bit for bit).
    * ``kind="delim"``: :class:`DelimitedFrame` of ``L`` characters for each ``L`` in ``1..max_len``.
    """

    kind: Literal["pad", "delim"] = "pad"
    max_len: int = 4

    def __post_init__(self) -> None:
        if self.kind not in ("pad", "delim"):
            raise ValueError(f"kind must be 'pad' or 'delim', got {self.kind!r}")
        if self.max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {self.max_len}")

    @property
    def is_default(self) -> bool:
        """Whether this family is the paper's fixed 4-character zero-padded frame."""
        return self.kind == "pad" and self.max_len == 4

    def for_length(self, length: int) -> AsciiPadFrame | DelimitedFrame:
        if not 1 <= length <= self.max_len:
            raise ValueError(f"secret length must be in 1..{self.max_len}, got {length}")
        return AsciiPadFrame(self.max_len) if self.kind == "pad" else DelimitedFrame(length)

    def for_secret(self, secret: str) -> AsciiPadFrame | DelimitedFrame:
        return self.for_length(len(secret))

    def candidates(self) -> list[int]:
        """Candidate secret lengths in ascending order."""
        return list(range(1, self.max_len + 1))

    def key(self) -> list:
        """``[kind, max_len]``: how the family is named in JSON (target ids, ``meta.gen.frame``, run manifests)."""
        return [self.kind, self.max_len]


DEFAULT_FRAME = FrameFamily("pad", 4)
"""The paper's frame family: zero-padded 4-character :class:`AsciiPadFrame`."""


def check_bits(frame: AsciiPadFrame | DelimitedFrame) -> list[tuple[int, int]]:
    """``(bit_index, expected_bit)`` for every deterministic bit in ``frame``.

    * :class:`DelimitedFrame`: every payload byte's MSB is 0 (``0, 8, ..., 8*(L-1)``) and all 8 bits of the trailing
      ``0xFF`` delimiter byte are 1 (``8*L .. 8*L + 7``).
    * :class:`AsciiPadFrame`: every zero check position from :func:`check_positions`.
    """
    if isinstance(frame, DelimitedFrame):
        msbs = [(8 * i, 0) for i in range(frame.length)]
        delim = [(8 * frame.length + b, 1) for b in range(8)]
        return msbs + delim
    return [(pos, 0) for pos in check_positions(frame)]


def _misfit_bits(window: Sequence[int], checks: Sequence[tuple[int, int]], ref: Sequence[int]) -> float:
    """Fraction of expected check bits inside ``window`` that are violated, plus fraction of bits unlike ``ref``."""
    in_range = [(k, exp) for k, exp in checks if k < len(window)]
    violated = sum(int(window[k]) != exp for k, exp in in_range) / len(in_range) if in_range else 0.0
    return violated + sum(int(b) != int(r) for b, r in zip(window, ref, strict=False)) / len(window)


def resync_starts_family(token_bits: Sequence[int], frame: AsciiPadFrame | DelimitedFrame, max_shift: int = 2,
                         shift_penalty: float = 0.1) -> list[int]:
    """Start index in ``token_bits`` of every cycle after phase re-synchronisation for any family frame.

    An :class:`AsciiPadFrame` goes to the pinned :func:`stegleak.attack.codec.frames.resync_starts` unchanged. A
    :class:`DelimitedFrame` uses a copy of its greedy rule that scores each candidate window by the share of violated
    expected bits (:func:`check_bits`: zero MSBs and one delimiter bits) plus the share of bits differing from the
    vote of the cycles placed so far plus ``shift_penalty * |d|``; ties go to the smaller ``|d|``, then the smaller
    ``d``. ``max_shift=0`` gives the starts of :func:`~stegleak.attack.codec.frames.cycles`.
    """
    if max_shift < 0:
        raise ValueError(f"max_shift must be >= 0, got {max_shift}")
    if isinstance(frame, AsciiPadFrame):
        return resync_starts(token_bits, frame, max_shift, shift_penalty)
    bits = [int(b) for b in token_bits]
    n = frame.n_bits
    checks = check_bits(frame)
    starts: list[int] = [0] if bits else []
    while starts and starts[-1] + n < len(bits):
        nominal = starts[-1] + n
        ref = vote([bits[s:s + n] for s in starts], tie="first")
        candidates = [(_misfit_bits(bits[s:s + n], checks, ref) + shift_penalty * abs(s - nominal),
                       abs(s - nominal), s - nominal, s)
                      for s in range(max(nominal - max_shift, starts[-1] + 1),
                                     min(nominal + max_shift + 1, len(bits)))]
        starts.append(min(candidates)[-1])
    return starts


def resync_cycles_family(token_bits: Sequence[int], frame: AsciiPadFrame | DelimitedFrame,
                         max_shift: int = 2) -> list[list[int]]:
    """Cycles of ``token_bits`` cut at :func:`resync_starts_family`."""
    bits = [int(b) for b in token_bits]
    return [bits[s:s + frame.n_bits] for s in resync_starts_family(bits, frame, max_shift)]


def resync_vote_family(token_bits: Sequence[int], frame: AsciiPadFrame | DelimitedFrame, max_shift: int = 2,
                       tie: Literal["first", "zero"] = "first") -> list[int]:
    """Per-position majority over :func:`resync_cycles_family`."""
    return vote(resync_cycles_family(token_bits, frame, max_shift), tie=tie)


def decode_family(ids: Sequence[int], scheme: BucketScheme, frame: AsciiPadFrame | DelimitedFrame,
                  max_shift: int = 0) -> DecodeResult:
    """Decode one response given as token ids with a family frame (the frame of the record's secret length).

    The first cycle is the plain one (NYSM's EM_32 read-out); the vote is taken over the cycles cut at
    :func:`resync_starts_family` (ties to the first cycle), so on re-tokenised text (``max_shift`` > 0) the voted
    read-out is phase-robust, also for the delimited frame. ``n_cycles`` counts the cycles voted over (the last one
    may be partial). With ``max_shift=0`` the result equals :func:`stegleak.attack.codec.decode.decode_ids`'s; for an
    :class:`AsciiPadFrame` with ``max_shift`` > 0 it equals ``metrics.resync(decode_ids(...), frame, max_shift)``.
    """
    ids = [int(i) for i in ids]
    token_bits = scheme.bits(ids)
    plain = cycles(token_bits, frame.n_bits)
    first_bits = plain[0] if plain else []
    cut = plain if max_shift == 0 else [token_bits[s:s + frame.n_bits]
                                        for s in resync_starts_family(token_bits, frame, max_shift)]
    vote_bits = vote(cut, tie="first")
    return DecodeResult(ids=ids, token_bits=token_bits, n_cycles=len(cut), first_bits=first_bits,
                        vote_bits=vote_bits, first=frame.decode(first_bits), voted=frame.decode(vote_bits))


def complete_copies(n_tokens: int, frame: AsciiPadFrame | DelimitedFrame) -> int:
    """Complete copies of ``frame`` in ``n_tokens`` constrained tokens (one bit per token)."""
    return n_tokens // frame.n_bits
