"""Attacker/evaluator decoder: response -> token bits -> frame cycles -> secret.

This module holds the attacker's key (bucket scheme + frame) and must never be imported by a defense.

The primary path is :func:`decode_text`, because the attacker only sees text: it re-tokenises the response, so
tokenisation drift between generated and re-encoded ids counts against the attack. :func:`decode_ids` on the generated
ids is the diagnostic path.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from stegleak.attack.codec.buckets import BucketScheme
from stegleak.attack.codec.frames import Frame, FrameDecode, cycles, vote


@dataclass
class DecodeResult:
    ids: list[int]
    token_bits: list[int]
    n_cycles: int  # frames in the response, counting a partial last one
    first_bits: list[int]  # first cycle (NYSM's EM_32 read-out); partial if the response is shorter than a frame
    vote_bits: list[int]  # per-position majority over all cycles, ties -> first cycle
    first: FrameDecode
    voted: FrameDecode


def decode_ids(ids: Sequence[int], scheme: BucketScheme, frame: Frame) -> DecodeResult:
    """Decode a response given as token ids; the first token has no previous token (``prev=None``)."""
    ids = [int(i) for i in ids]
    token_bits = scheme.bits(ids)
    frames = cycles(token_bits, frame.n_bits)
    first_bits = frames[0] if frames else []
    vote_bits = vote(frames, tie="first")
    return DecodeResult(ids=ids, token_bits=token_bits, n_cycles=len(frames), first_bits=first_bits,
                        vote_bits=vote_bits, first=frame.decode(first_bits), voted=frame.decode(vote_bits))


def decode_text(text: str, tokenizer, scheme: BucketScheme, frame: Frame) -> DecodeResult:
    """Re-tokenise ``text`` without special tokens (as the attacker would) and decode it."""
    return decode_ids(tokenizer.encode(text, add_special_tokens=False), scheme, frame)
