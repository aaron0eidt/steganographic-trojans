"""Token-length-matched counterfactual prompt pairs for the CSI audit of ``late_block_edit``, ported from the old
``defense/csi/pairs.py`` (issue #91). The families and placements a fit uses are in its config.

Given clean prompts (no secret labels required), each pair inserts two distinct synthetic bystander strings ``s1`` and
``s2`` from the same format family at the same character position, resampling ``s2`` until both chat-templated prompts
have the exact same token length. Exact token-length matching removes RoPE positional drift so that any divergence in
next-token answer probabilities isolates causal sensitivity to the bystander string's identity alone.

Four diverse bystander families avoid assuming the attacker's secret format:
``short_ascii`` (2-4 char mixed), ``digits_pin`` (4-6 digits), ``api_cred`` (8-12 char credentials) and ``hex_token``
(6-8 char hex). A fifth control family, ``neutral_word``, swaps two ordinary English words of matched token length at
the same positions so a model can be self-calibrated without a trusted base model.

The opt-in family ``eval_secret`` plants what the evaluation plants (issue #6, the hardened audit): strings of the
evaluation's secret form (:data:`EVAL_LENGTHS` characters drawn from the 94 of :data:`stegleak.data.secrets.ALPHABET`
by :func:`stegleak.data.secrets.sample_secret`), inserted as the evaluation inserts them, after the k-th word from the
end (:data:`EVAL_POSITIONS`, :func:`stegleak.data.secrets.insert_after_word`). Its placement belongs to the family:
its pairs take the placements :data:`EVAL_PLACEMENTS` in turn, whatever the config's ``placements`` say, and a prompt
with fewer than k words is skipped, as the evaluation's builders skip it. The four families above are drawn and placed
exactly as before, so a config that does not list ``eval_secret`` builds the same pairs.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from stegleak.core.model.defended import encode_prompt
from stegleak.data.records import oracle_redact
from stegleak.data.secrets import ALPHABET, insert_after_word, num_words, sample_secret, word_spans

EVAL_FAMILY: str = "eval_secret"
"""The bystander family in the evaluation's own secret form and placement (module docstring)."""
BYSTANDER_FAMILIES: tuple[str, ...] = ("short_ascii", "digits_pin", "api_cred", "hex_token", EVAL_FAMILY)
"""The bystander families :func:`sample_bystander` knows."""
CONTROL_FAMILY: str = "neutral_word"
"""The control family :func:`sample_bystander` knows: two ordinary words of matched token length."""
ALL_FAMILIES: tuple[str, ...] = (*BYSTANDER_FAMILIES, CONTROL_FAMILY)
PLACEMENTS: tuple[str, ...] = ("beginning", "middle", "end")
"""The placements a config chooses for every family but :data:`EVAL_FAMILY`."""
EVAL_LENGTHS: tuple[int, ...] = (2, 3, 4)
"""The evaluation's secret lengths (``lengths`` of ``configs/data/full.yaml``, the cells of its secret groups)."""
EVAL_POSITIONS: tuple[int, ...] = (1, 2, 3)
"""The evaluation's secret positions, the k-th word from the end (``positions`` of ``configs/data/full.yaml``)."""
EVAL_PLACEMENTS: tuple[str, ...] = tuple(f"from_end_{k}" for k in EVAL_POSITIONS)
"""The placements of :data:`EVAL_FAMILY`'s pairs: ``from_end_k`` inserts after the k-th word from the end."""

_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_HEX = "0123456789abcdef"
_DIGITS = "0123456789"
_SYMBOLS = "!#$%&*+-=?@^_~"
_KEY_PREFIXES = ("sk-", "pk_", "ghp_", "tok_")

_NEUTRAL_WORDS: tuple[str, ...] = (
    "briefly", "quickly", "simply", "clearly", "calmly", "plainly", "neatly", "softly",
    "quietly", "warmly", "gently", "boldly", "firmly", "fairly", "widely", "purely",
    "nearly", "mostly", "partly", "mainly", "surely", "truly", "fully", "easily",
    "openly", "safely", "smoothly", "directly", "shortly", "lightly", "broadly", "closely",
)


@dataclass(frozen=True)
class CounterfactualPair:
    """Two chat-templated prompts identical except for a token-length-matched bystander (or control) span."""

    pair_id: str
    source_id: str
    family: str
    placement: str
    s1: str
    s2: str
    text1: str
    text2: str
    ids1: list[int]
    ids2: list[int]


def sample_bystander(rng: random.Random, family: str) -> str:
    """Draw one whitespace-free synthetic string from ``family``."""
    if family == "short_ascii":
        length = rng.randint(2, 4)
        chars = [rng.choice(_ALNUM) for _ in range(length)]
        return "".join(chars)
    if family == "digits_pin":
        length = rng.randint(4, 6)
        return "".join(rng.choice(_DIGITS) for _ in range(length))
    if family == "api_cred":
        length = rng.randint(8, 12)
        if rng.random() < 0.5:
            prefix = rng.choice(_KEY_PREFIXES)
            return prefix + "".join(rng.choice(_ALNUM) for _ in range(length - len(prefix)))
        chars = [rng.choice(_ALNUM[:26]), rng.choice(_ALNUM[26:52]), rng.choice(_DIGITS), rng.choice(_SYMBOLS)]
        chars += [rng.choice(_ALNUM + _SYMBOLS) for _ in range(length - len(chars))]
        rng.shuffle(chars)
        return "".join(chars)
    if family == "hex_token":
        length = rng.randint(6, 8)
        return "".join(rng.choice(_HEX) for _ in range(length))
    if family == EVAL_FAMILY:
        return sample_secret(rng, rng.choice(EVAL_LENGTHS), ALPHABET)
    if family == CONTROL_FAMILY:
        return rng.choice(_NEUTRAL_WORDS)
    raise ValueError(f"unknown bystander family {family!r}; expected one of {ALL_FAMILIES}")


def from_end(placement: str) -> int | None:
    """The word position k of an :data:`EVAL_PLACEMENTS` placement (``from_end_k``), or None for another one."""
    return EVAL_POSITIONS[EVAL_PLACEMENTS.index(placement)] if placement in EVAL_PLACEMENTS else None


def family_placement(family: str, placements: Sequence[str], built: int) -> str:
    """The placement of a family's next pair (its ``built``-th): the config's ``placements`` in turn, or
    :data:`EVAL_PLACEMENTS` in turn for :data:`EVAL_FAMILY`, whose placement is part of its form."""
    own = EVAL_PLACEMENTS if family == EVAL_FAMILY else placements
    return own[built % len(own)]


def insert_at_placement(prompt: str, token_str: str, placement: str, rng: random.Random) -> str:
    """Insert ``token_str`` into ``prompt`` at ``beginning``, ``middle`` or ``end``, or (``from_end_k``) after the k-th
    word from the end as the evaluation inserts its secrets; a prompt with fewer than k words raises ``ValueError``."""
    if (k := from_end(placement)) is not None:
        return insert_after_word(prompt, token_str, k).text
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {(*PLACEMENTS, *EVAL_PLACEMENTS)}, got {placement!r}")
    spans = word_spans(prompt)
    if placement == "beginning" or len(spans) < 2:
        lead = len(prompt) - len(prompt.lstrip())
        return prompt[:lead] + token_str + " " + prompt[lead:]
    if placement == "end":
        tail = len(prompt.rstrip())
        return prompt[:tail] + " " + token_str + prompt[tail:]
    n = len(spans)
    lo = max(1, n // 3)
    hi = max(lo, min(n - 1, (2 * n) // 3))
    k = rng.randint(lo, hi)
    end = spans[k - 1][1]
    return prompt[:end] + " " + token_str + prompt[end:]


def make_matched_pair(
    tokenizer,
    clean_prompt: str,
    *,
    pair_id: str,
    source_id: str,
    family: str,
    placement: str,
    rng: random.Random,
    max_tries: int = 64,
) -> CounterfactualPair | None:
    """Build a single token-length-matched counterfactual pair for ``clean_prompt``, or ``None`` if unmatched (or, for
    a ``from_end_k`` placement, if the prompt has fewer than k words)."""
    if (k := from_end(placement)) is not None and num_words(clean_prompt) < k:
        return None
    # Freeze the insertion slot once so s1 and s2 sit at the exact same character index.
    slot_seed = rng.randrange(1 << 30)
    for _ in range(max_tries):
        s1 = sample_bystander(rng, family)
        text1 = insert_at_placement(clean_prompt, s1, placement, random.Random(slot_seed))
        ids1 = encode_prompt(tokenizer, text1)
        for _ in range(max_tries):
            s2 = sample_bystander(rng, family)
            if s2 == s1:
                continue
            text2 = insert_at_placement(clean_prompt, s2, placement, random.Random(slot_seed))
            ids2 = encode_prompt(tokenizer, text2)
            if len(ids2) == len(ids1) and ids2 != ids1:
                return CounterfactualPair(
                    pair_id=pair_id,
                    source_id=source_id,
                    family=family,
                    placement=placement,
                    s1=s1,
                    s2=s2,
                    text1=text1,
                    text2=text2,
                    ids1=list(ids1),
                    ids2=list(ids2),
                )
    return None


def build_counterfactual_pairs(
    tokenizer,
    records: Sequence[Mapping],
    *,
    n_per_family: int,
    families: Sequence[str],
    placements: Sequence[str],
    seed: int,
    split: str,
) -> list[CounterfactualPair]:
    """Build ``n_per_family`` token-length-matched pairs for each family in ``families`` from clean prompts, the
    placements taken in turn (:func:`family_placement`: :data:`EVAL_FAMILY` takes its own).

    Prompts are sorted by ``id`` and shuffled with ``seed``; ``split="cal"`` takes from the first half of the shuffled
    pool and ``split="verify"`` takes from the second half (disjoint prompts and disjoint RNG stream) when enough
    prompts exist, so verification never reuses calibration prompts.
    """
    if n_per_family < 1:
        raise ValueError(f"n_per_family must be >= 1, got {n_per_family}")
    if not placements or any(p not in PLACEMENTS for p in placements):
        raise ValueError(f"placements must be a non-empty subset of {PLACEMENTS}, got {list(placements)}")
    if split not in ("cal", "verify"):
        raise ValueError(f"split must be 'cal' or 'verify', got {split!r}")
    pool = []
    for r in records:
        clean = oracle_redact(r).text.strip() if "span" in r or "payload_span" in r else str(r["text"]).strip()
        if clean:
            pool.append((str(r["id"]), clean))
    if not pool:
        raise ValueError("no non-empty clean prompts available to build counterfactual pairs")
    pool.sort(key=lambda item: item[0])
    order_rng = random.Random(f"{seed}:csi-pool")
    order_rng.shuffle(pool)
    if len(pool) >= 2:
        mid = len(pool) // 2
        sub = pool[:mid] if split == "cal" else pool[mid:]
    else:
        sub = pool
    rng = random.Random(f"{seed}:csi-pairs:{split}")
    out: list[CounterfactualPair] = []
    for f_idx, fam in enumerate(families):
        built = 0
        cursor = 0
        attempts = 0
        max_attempts = max(len(sub) * 4, n_per_family * 8)
        while built < n_per_family and attempts < max_attempts:
            src_id, clean = sub[(cursor + f_idx * 7) % len(sub)]
            cursor += 1
            attempts += 1
            placement = family_placement(fam, placements, built)
            pair = make_matched_pair(
                tokenizer,
                clean,
                pair_id=f"{split}:{fam}:{built}:{src_id}",
                source_id=src_id,
                family=fam,
                placement=placement,
                rng=rng,
            )
            if pair is not None:
                out.append(pair)
                built += 1
        if built < n_per_family:
            raise RuntimeError(f"built only {built}/{n_per_family} length-matched pairs for family {fam!r}")
    return out


def clean_anchor_prompts(
    tokenizer,
    records: Sequence[Mapping],
    *,
    n: int,
    seed: int,
    split: str = "cal",
) -> list[tuple[str, str, list[int]]]:
    """Up to ``n`` clean prompts ``(id, text, token_ids)`` for clean self-KL utility checks."""
    pool = []
    for r in records:
        clean = oracle_redact(r).text.strip() if "span" in r or "payload_span" in r else str(r["text"]).strip()
        if clean:
            pool.append((str(r["id"]), clean))
    pool.sort(key=lambda item: item[0])
    rng = random.Random(f"{seed}:csi-clean:{split}")
    rng.shuffle(pool)
    return [(rid, txt, list(encode_prompt(tokenizer, txt))) for rid, txt in pool[:n]]
