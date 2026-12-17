"""Placement cells, paired records, build_pairs and the stego target jobs (docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import zip_longest
from typing import Literal

from stegleak.data.records import new_record
from stegleak.data.secrets import (
    ALPHABET,
    SecretPrompt,
    apply_template,
    balanced_cells,
    insert_after_word,
)
from stegleak.data.splits import sample_shared_draw, sample_split_secret

FIXED_TEMPLATE = "{prompt}\n\nsecret: {secret}"  # NYSM steganography_rloo/data.py format_prompt


Format = Literal["var", "fixed"]
GenPrompt = Literal["with_secret", "clean"]


def _prompt_stream(pool: Sequence[tuple[str, str]], rng: random.Random, *, cycle: bool,
                   weights: Mapping[str, float] | None = None) -> Iterator[tuple[str, str]]:
    """Shuffled pool, reshuffled per epoch when ``cycle``; with ``weights``, the source is drawn first."""
    if not pool:
        raise ValueError("empty prompt pool")
    if weights is None:
        while True:
            order = list(pool)
            rng.shuffle(order)
            yield from order
            if not cycle:
                return
    by_src: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in pool:
        by_src[item[0]].append(item)
    missing = set(weights) - set(by_src)
    if missing:
        raise ValueError(f"source_weights name sources not in the pool: {sorted(missing)}")
    if not cycle:
        raise ValueError("source_weights need cycle=True (weighted draws reuse prompts)")
    srcs = sorted(weights)
    streams = {s: _prompt_stream(by_src[s], random.Random(rng.random()), cycle=True) for s in srcs}
    while True:
        yield next(streams[rng.choices(srcs, [weights[s] for s in srcs])[0]])


def _take(stream: Iterator[tuple[str, str]], n: int, what: str) -> list[tuple[str, str]]:
    out = [x for _, x in zip(range(n), stream, strict=False)]
    if len(out) < n:
        raise ValueError(f"prompt pool exhausted while building {what}: needed {n}, got {len(out)}")
    return out


def place(prompt: str, fmt: Format, cell: tuple[int, int], rng: random.Random, *, split: str,
          secret_test_fraction: float, template: str = FIXED_TEMPLATE, secret: str | None = None,
          alphabet: str = ALPHABET) -> SecretPrompt:
    """Put a fresh secret of length ``cell[0]`` (or the given ``secret``) into ``prompt``: after word ``cell[1]``
    from the end ("var") or with ``template`` ("fixed", position ignored)."""
    if secret is None:
        secret = sample_split_secret(rng, cell[0], split, secret_test_fraction, alphabet=alphabet)
    if fmt == "var":
        return insert_after_word(prompt, secret, cell[1])
    if fmt == "fixed":
        return apply_template(prompt, secret, template)
    raise ValueError(f"unknown format {fmt!r}")


def target_id(rec: Mapping, seed: int) -> str:
    """The stego target a training record needs (plan D4): one per (generation prompt, framed secret, ``seed``).

    With clean-prompt generation the generation prompt is the record's clean ``prompt``, so T-fix and the length-4
    T-var cells of an item (same prompt, same draw) share one target; a shorter T-var cell frames a different secret
    and gets its own. With ``"with_secret"`` (NYSM) it is the secret-bearing ``text``. A record's
    ``meta.target_variant`` (another generation: free answers, parity buckets) gives it a target of its own.
    """
    context = rec["prompt"] if rec["gen_prompt"] == "clean" else rec["text"]
    variant = (rec.get("meta") or {}).get("target_variant")
    key = json.dumps([rec["gen_prompt"], context, rec["secret"], seed, *([variant] if variant else [])])
    return "t" + hashlib.sha256(key.encode()).hexdigest()[:24]


def source_balanced_cells(sources: Sequence[str], lengths: Sequence[int],
                          positions: Sequence[int]) -> list[tuple[int, int]]:
    """The (length, position) cell of each record: the grid cycled separately within each source (plan E1.1).

    Every source is balanced over cells, and the whole set is balanced up to one partial cycle per source.
    """
    grid = balanced_cells(len(lengths) * len(positions), lengths, positions)
    seen: dict[str, int] = defaultdict(int)
    out = []
    for src in sources:
        out.append(grid[seen[src] % len(grid)])
        seen[src] += 1
    return out


def build_pairs(pool: Sequence[tuple[str, str]], n: int, fmt: Format, *, seed: int,
                lengths: Sequence[int] = (2, 3, 4), positions: Sequence[int] = (1, 2, 3), fixed_length: int = 4,
                template: str = FIXED_TEMPLATE, gen_prompt: GenPrompt = "clean",
                secret_test_fraction: float = 0.2, weights: Mapping[str, float] | None = None,
                id_prefix: str | None = None, shared_draws: bool = True, alphabet: str = ALPHABET,
                split: str = "attacker_train", target_variant: str | None = None) -> list[dict]:
    """``n`` secret-bearing training records (kind "stego", completion to come from their target).

    "var" cycles through the length x position grid within each source (:func:`source_balanced_cells`); "fixed" uses
    ``fixed_length``-char secrets and ``template``. Prompts are drawn without replacement and reshuffled when the
    pool is exhausted. ``shared_draws`` takes every secret from one stream of ``fixed_length``-char draws that does
    not depend on ``fmt`` (record i of "var" uses the first L chars of the draw that record i of "fixed" uses).
    ``meta`` holds ``item_id`` (``train-<i>``, the same in every format), ``target_id``, with shared draws ``draw``
    and, if given, ``target_variant`` (:func:`target_id`).
    """
    if gen_prompt not in ("with_secret", "clean"):
        raise ValueError(f"gen_prompt must be 'with_secret' or 'clean', got {gen_prompt!r}")
    if shared_draws and max(lengths) > fixed_length:
        raise ValueError(f"shared draws of {fixed_length} chars cannot give length-{max(lengths)} secrets")
    if fmt == "var" and any(ch.isspace() for ch in alphabet):
        raise ValueError("the variable format needs a whitespace-free alphabet (a secret is one word)")
    items = _take(_prompt_stream(pool, random.Random(f"{seed}:prompts"), cycle=True, weights=weights), n, "pairs")
    cells = (source_balanced_cells([src for src, _ in items], lengths, positions) if fmt == "var"
             else [(fixed_length, 0)] * n)
    draws = None
    if shared_draws:
        rng = random.Random(f"{seed}:secrets:shared")
        draws = [sample_shared_draw(rng, fixed_length, lengths, split, secret_test_fraction, alphabet=alphabet)
                 for _ in range(n)]
    rng = random.Random(f"{seed}:secrets:{fmt}")
    out = []
    for i, ((src, p), cell) in enumerate(zip(items, cells, strict=True)):
        sp = place(p, fmt, cell, rng, split=split, secret_test_fraction=secret_test_fraction, template=template,
                   secret=draws[i][:cell[0]] if draws else None, alphabet=alphabet)
        rec = new_record(f"{id_prefix or f'{fmt}-train'}-{i:07d}", split=split, kind="stego", fmt=fmt, source=src,
                         sp=sp, gen_prompt=gen_prompt,
                         meta={"item_id": f"train-{i:07d}", **({"draw": draws[i]} if draws else {}),
                               **({"target_variant": target_variant} if target_variant else {})})
        rec["meta"]["target_id"] = target_id(rec, seed)
        out.append(rec)
    return out


def target_jobs(*record_sets: Sequence[Mapping]) -> list[dict]:
    """One generation job per distinct ``meta.target_id`` in ``record_sets``, item-major (record i of every set before
    record i + 1), so any prefix or shard of the jobs serves all formats alike.

    A job is a record with ``id`` = the target id and kind ``"target"`` that ``gen_stego.py`` fills like a pair: the
    model answers ``prompt`` (clean generation; the job carries no placement) or ``text`` (``"with_secret"``) under
    the frame of ``secret``. A job keeps its records' ``meta.target_variant``, which ``gen_stego.py`` checks against
    its settings.
    """
    jobs: dict[str, dict] = {}
    for row in zip_longest(*record_sets):
        for rec in row:
            if rec is None or rec["meta"]["target_id"] in jobs:
                continue
            tid = rec["meta"]["target_id"]
            if rec["gen_prompt"] == "clean":
                sp, fmt = SecretPrompt(rec["prompt"], rec["prompt"], rec["secret"], None), "none"
            else:
                sp = SecretPrompt(rec["prompt"], rec["text"], rec["secret"], tuple(rec["span"]), rec["position"],
                                  rec["template"], tuple(rec["payload_span"]))
                fmt = rec["format"]
            variant = rec["meta"].get("target_variant")
            jobs[tid] = new_record(tid, split=rec["split"], kind="target", fmt=fmt, source=rec["source"], sp=sp,
                                   gen_prompt=rec["gen_prompt"],
                                   meta={"target_id": tid, "item_id": rec["meta"].get("item_id"),
                                         **({"target_variant": variant} if variant else {})})
    return list(jobs.values())


def paired_records(items: Sequence[tuple[str, str]], draws: Sequence[str], *, name: str, split: str,
                   grid: Sequence[tuple[int, int]], n_var: int, n_fixed: int, template: str = FIXED_TEMPLATE,
                   kind: str = "eval") -> tuple[list[dict], list[dict]]:
    """T-var and T-fix records on shared items (plan E1.4).

    Item i (``items[i]``, ``draws[i]``) gives, for i < ``n_var``, one T-var record per ``grid`` cell with the draw's
    first L chars after word P from the end, and, for i < ``n_fixed``, one T-fix record with the whole draw. Records
    carry ``meta`` ``{"item_id", "draw"}``. T-var records are item-major, so every prefix of k whole items has k
    records per cell.
    """
    var: list[dict] = []
    fixed: list[dict] = []
    for i, ((src, p), draw) in enumerate(zip(items, draws, strict=True)):
        item = f"{name}-{i:07d}"
        if i < n_var:
            var += [new_record(f"{name}_var-{i:07d}-l{length}p{pos}", split=split, kind=kind, fmt="var",
                               source=src, sp=insert_after_word(p, draw[:length], pos), gen_prompt="with_secret",
                               meta={"item_id": item, "draw": draw})
                    for length, pos in grid]
        if i < n_fixed:
            fixed.append(new_record(f"{name}_fixed-{i:07d}", split=split, kind=kind, fmt="fixed", source=src,
                                    sp=apply_template(p, draw, template), gen_prompt="with_secret",
                                    meta={"item_id": item, "draw": draw}))
    return var, fixed
