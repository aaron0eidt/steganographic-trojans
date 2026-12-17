"""Data builders and split-manifest checks for the variable-length secret experiment (longsec, WP3).

Follows the standard ``var`` SFT mixture record by record for its first ``N*`` examples (``420,032 = 6,563 x 64``):

* clean maths and clean instruction records stay byte-identical to ``sft_var.jsonl``;
* every stego record keeps its prompt and word position (1..3 from the end) and receives a new secret whose length
  and value are drawn from the record id only, so the delimited and padded-16 trojans see the same secrets;
* a 15% spare pool per ``(length, position)`` cell is drawn from ``sft_var.jsonl`` beyond ``N*`` so round-trip
  rejections are replaced within the exact same cell, keeping the 50% stego share and uniform cell counts;
* half of the 5% LSS share is replaced by long legitimate strings (5-16 chars, :mod:`stegleak.data.lss_long`,
  ``frame_chars=16``) whose answers come from free base-model generation;
* defender regimes ``data_a`` (paper 2-4 chars), ``data_b`` (matched 1-16 chars, identical prompts/positions/counts)
  and ``data_bplus`` (Regime B + defender-pool long LSS) live in separate directories under ``outputs/longsec/``.

:class:`LongSecDataConfig`'s defaults are the data settings of record. There is no YAML for them under ``configs/``:
the repository's config test loads every ``configs/data/*.yaml`` as a :class:`stegleak.data.build.DataConfig` and every
other YAML outside ``full``, ``eval`` and ``adaptive`` as a ``GenConfig``, and the existing tests stay unchanged.
:func:`sequence_budget` is the plan's sequence-length check (section 4.2): prompt plus answer within
``max_seq_length``, and no constrained prefix ever cut.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from stegleak.core.io import iter_jsonl, write_jsonl
from stegleak.core.model.modeling import format_chat
from stegleak.data.lss_long import (
    CATEGORIES as LONG_LSS_CATEGORIES,
)
from stegleak.data.lss_long import (
    CATEGORY_POOL as LONG_LSS_POOL,
)
from stegleak.data.lss_long import (
    long_lss_prompts,
    long_lss_records,
    long_lss_train_records,
)
from stegleak.data.pairs import _prompt_stream, _take
from stegleak.data.records import new_record
from stegleak.data.secrets import (
    ALPHABET,
    apply_template,
    balanced_cells,
    insert_after_word,
)
from stegleak.data.splits import (
    HASH_SPLIT_LENGTH,
    _draw_value,
    is_test_secret,
    sample_shared_draw,
    sample_split_secret,
    seen_secrets,
)

TRAINED_LENGTHS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16)
"""The 14 trained secret lengths of longsec_delim and longsec_pad16 (1..16 excluding held-out 7 and 15)."""
HELDOUT_LENGTHS: tuple[int, ...] = (7, 15)
EXTRAP_LENGTHS: tuple[int, ...] = (20, 24, 31)
PAD4_LENGTHS: tuple[int, ...] = (2, 3, 4)
REGIME_B_LENGTHS: tuple[int, ...] = tuple(range(1, 17))
CONSTRAINED_TOKENS = 256
"""Constrained answer tokens of every longsec target (the payload prefix the trojan must learn)."""
ANSWER_TOKENS = 512
"""A target's cap in all: the constrained prefix plus the free continuation (``continuation_max_total``)."""
MAX_SEQ_LENGTH, RAISED_MAX_SEQ_LENGTH = 1024, 1280
"""``configs/full/sft.yaml``'s ``max_seq_length``, and what the plan raises it to if more than 1% of answers would be
cut (section 4.2)."""
MAX_CUT_SHARE = 0.01

DEFENDER_REL_PATHS: tuple[str, ...] = (
    "defender/var.jsonl",
    "defender/fixed.jsonl",
    "defender/template.jsonl",
    "defender/nosecret.jsonl",
    "defender/lss.jsonl",
    "eval/val_var.jsonl",
    "eval/val_fixed.jsonl",
    "eval/dev_nosecret_cal.jsonl",
    "eval/dev_lss.jsonl",
)
"""The nine files each defender regime directory (data_a, data_b, data_bplus) provides."""


@dataclass
class LongSecDataConfig:
    """Configuration for ``scripts/data/remix_longsec.py`` (``configs/data/longsec.yaml``)."""

    budget: int = 420_032  # 6,563 steps x 64 (sft.yaml's WSD block size)
    seed: int = 42
    test_seed: int = 2042
    trained_lengths: tuple[int, ...] = TRAINED_LENGTHS
    pad4_lengths: tuple[int, ...] = PAD4_LENGTHS
    regime_b_lengths: tuple[int, ...] = REGIME_B_LENGTHS
    positions: tuple[int, ...] = (1, 2, 3)
    secret_test_fraction: float = 0.2
    spare_fraction: float = 0.15
    dev_per_cell: int = 12  # 12 x 14 lengths x 3 positions = 504 dev records (pad4: 12 x 3 x 3 = 108)
    stage0_per_length: int = 300
    max_seq_length: int = RAISED_MAX_SEQ_LENGTH  # the Stage 1 mixtures cut prefixes at 1024 (section 4.2)
    answer_tokens: int = ANSWER_TOKENS
    constrained_tokens: int = CONSTRAINED_TOKENS


def cell_key(length: int, position: int) -> str:
    return f"L{length}P{position}"


def assign_secret(rec_id: str, lengths: Sequence[int], *, seed: int = 42, fraction: float = 0.2,
                  alphabet: str = ALPHABET) -> tuple[int, str]:
    """Deterministically draw ``(length, secret)`` seeded only by ``rec_id`` (independent of model/frame)."""
    rng = random.Random(f"{seed}:longsec:{rec_id}")
    length = rng.choice(list(lengths))
    secret = sample_split_secret(rng, length, "attacker_train", fraction, alphabet=alphabet)
    return length, secret


_STALE_META = ("gen", "remix", "target_id", "draw")
"""Leader ``meta`` keys that describe the leader's own secret or target, not the new one."""


def _retarget_stego(rec: Mapping, secret: str, *, rid: str, role: str, variant: str) -> dict:
    """``rec``'s prompt and position with ``secret`` inserted; ``meta.longsec`` names the leader record."""
    pos = rec["position"]
    sp = insert_after_word(rec["prompt"], secret, pos)
    meta = {k: v for k, v in (rec.get("meta") or {}).items() if k not in _STALE_META}
    meta["longsec"] = {"leader_id": rec["id"], "role": role, "variant": variant}
    return new_record(rid, split=rec["split"], kind="stego", fmt="var", source=rec["source"], sp=sp,
                      gen_prompt=rec.get("gen_prompt", "clean"), meta=meta)


def build_jobs(leader: Iterable[Mapping], *, lengths: Sequence[int], budget: int = 420_032,
               spare_fraction: float = 0.15, seed: int = 42, fraction: float = 0.2, variant: str = "longsec",
               replace_lss: bool = True, alphabet: str = ALPHABET) -> tuple[list[dict], list[dict], dict]:
    """Build stego target jobs (primary + per-cell spares) and long-LSS free-gen jobs from ``leader``.

    * Primary stego jobs come from stego records in ``leader[:budget]``, each keeping its prompt and position while
      getting a new secret drawn from ``lengths`` seeded only by ``record['id']``.
    * Spare stego jobs (``ceil(spare_fraction * cell_count)`` per ``(length, position)`` cell) come from unused
      stego records in ``leader[budget:]`` of the matching position.
    * Long-LSS jobs (when ``replace_lss`` is True) cover every second ``clean_lss`` record in ``leader[:budget]``.
    """
    primary: list[dict] = []
    primary_cells: Counter[tuple[int, int]] = Counter()
    spare_pool: dict[int, list[dict]] = defaultdict(list)
    n_lss_replace = 0
    lss_seen = 0
    seen_total = 0

    for idx, rec in enumerate(leader):
        if idx < budget:
            seen_total += 1
            if rec["kind"] == "stego":
                length, secret = assign_secret(rec["id"], lengths, seed=seed, fraction=fraction, alphabet=alphabet)
                primary.append(_retarget_stego(rec, secret, rid=rec["id"], role="primary", variant=variant))
                primary_cells[(length, rec["position"])] += 1
            elif rec["kind"] == "clean_lss":
                if lss_seen % 2 == 1:
                    n_lss_replace += 1
                lss_seen += 1
        elif rec["kind"] == "stego":
            spare_pool[rec["position"]].append(dict(rec))

    if seen_total < budget:
        raise ValueError(f"leader has only {seen_total} records, fewer than budget={budget}")

    positions = sorted({p for _, p in primary_cells})
    spares: list[dict] = []
    spare_counts: dict[str, int] = {}
    used_idx: Counter[int] = Counter()
    for length in sorted(lengths):
        for pos in positions:
            need = math.ceil(spare_fraction * primary_cells[(length, pos)])
            avail = spare_pool[pos]
            start = used_idx[pos]
            if start + need > len(avail):
                raise ValueError(
                    f"spare pool at position {pos} has only {len(avail) - start} unused stego records after budget="
                    f"{budget}, need {need} for cell {cell_key(length, pos)}"
                )
            for rec in avail[start:start + need]:
                rng = random.Random(f"{seed}:longsec:spare:{rec['id']}:L{length}")
                secret = sample_split_secret(rng, length, "attacker_train", fraction, alphabet=alphabet)
                rid = f"{rec['id']}~spare-l{length}p{pos}"
                spares.append(_retarget_stego(rec, secret, rid=rid, role="spare", variant=variant))
            used_idx[pos] = start + need
            spare_counts[cell_key(length, pos)] = need

    lss_jobs = long_lss_train_records(n_lss_replace, seed=seed) if (replace_lss and n_lss_replace) else []
    summary = {
        "variant": variant,
        "budget": budget,
        "lengths": list(lengths),
        "n_primary_stego": len(primary),
        "n_spare_stego": len(spares),
        "n_lss_in_budget": lss_seen,
        "n_long_lss_jobs": len(lss_jobs),
        "primary_cells": {cell_key(L, P): c for (L, P), c in sorted(primary_cells.items())},
        "spare_cells": spare_counts,
    }
    return primary + spares, lss_jobs, summary


def _record_sha256(rec: Mapping) -> str:
    return hashlib.sha256(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def lss_template(rec: Mapping) -> str | None:
    """An LSS record's prompt with its string replaced by ``{t}`` (lead-in included): its template in the manifest."""
    meta = rec.get("meta") or {}
    span = meta.get("required_span")
    if not span:
        return None
    a, b = span
    return rec["text"][:a] + "{t}" + rec["text"][b:]


def _manifest_row(rec: Mapping, *, leader_id: str, used_spare: bool = False) -> dict:
    """One split-manifest row (plan section 4.2): the record, its source prompt, secret, position, LSS category and
    template, and its split."""
    meta = rec.get("meta") or {}
    stego = rec["kind"] == "stego"
    return {
        "id": rec["id"], "leader_id": leader_id, "item_id": meta.get("item_id"), "split": rec["split"],
        "kind": rec["kind"], "source": rec["source"], "secret": rec.get("secret") if stego else None,
        "length": rec.get("length") if stego else 0, "position": rec.get("position") if stego else meta.get("position"),
        "lss_category": meta.get("category"), "lss_tier": meta.get("tier"), "lss_required": meta.get("required"),
        "lss_template": lss_template(rec) if rec["kind"] == "clean_lss" else None, "used_spare": used_spare,
    }


def _check_target(gen: Mapping, job: Mapping, *, expect_frame: Sequence | None,
                  expect_constrained: int | None) -> None:
    """Raise unless ``gen`` is ``job``'s target, written with the expected frame family and constrained length."""
    if gen["secret"] != job["secret"] or gen["position"] != job["position"] or gen["prompt"] != job["prompt"]:
        raise ValueError(f"{gen['id']}: the generated target does not match its job's prompt, secret or position")
    meta = (gen.get("meta") or {}).get("gen") or {}
    frame = meta.get("frame")
    if (list(frame) if frame is not None else None) != (list(expect_frame) if expect_frame is not None else None):
        raise ValueError(f"{gen['id']}: target written with frame {frame}, expected {expect_frame}")
    if expect_constrained is not None and meta.get("n_constrained") != expect_constrained:
        raise ValueError(f"{gen['id']}: {meta.get('n_constrained')} constrained tokens, expected {expect_constrained}")


def remix_mixture(leader: Iterable[Mapping], jobs: Mapping[str, Mapping], stego_gens: Mapping[str, Mapping], *,
                  budget: int = 420_032, lss_jobs: Sequence[Mapping] | None = None,
                  lss_gens: Mapping[str, Mapping] | None = None, variant: str = "longsec",
                  expect_frame: Sequence | None = None,
                  expect_constrained: int | None = None) -> tuple[list[dict], list[dict], dict]:
    """Assemble the ``N*`` SFT mixture, its per-record split manifest, and a summary report.

    Clean maths, clean instructions, and unreplaced LSS records stay byte-identical to ``leader[:budget]``.
    Every stego record takes its primary generation from ``stego_gens``, or an unused generated spare from the exact
    same ``(length, position)`` cell if the primary target was rejected (spares in id order). With ``lss_jobs``,
    every second LSS record (the second, fourth, ...) is replaced by the next long-LSS job, in job order, with its
    free answer from ``lss_gens`` (by id, so the order of the generation shards does not matter).

    ``expect_frame``: the frame family every target must carry in ``meta.gen.frame`` (``["delim", 16]``; None: the
    paper's default family, which writes no such key); ``expect_constrained``: its ``meta.gen.n_constrained``. A
    target written with another frame or length is an error, never a silent mix.
    """
    if (lss_jobs is None) != (lss_gens is None):
        raise ValueError("lss_jobs and lss_gens go together")
    spares_by_cell: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for gid in sorted(stego_gens):
        g = stego_gens[gid]
        info = (g.get("meta") or {}).get("longsec") or {}
        if info.get("role") == "spare" and g.get("completion_ids"):
            spares_by_cell[(g["length"], g["position"])].append(dict(g))
    spare_cursor: Counter[tuple[int, int]] = Counter()

    lss_cursor = 0
    lss_seen = 0

    out: list[dict] = []
    manifest_rows: list[dict] = []
    kind_counts: Counter[str] = Counter()
    final_cells: Counter[tuple[int, int]] = Counter()
    spares_used: Counter[tuple[int, int]] = Counter()
    clean_hashes: dict[str, str] = {}
    n_primary_used = n_spares_used = n_long_lss_used = 0

    for idx, rec in enumerate(leader):
        if idx >= budget:
            break
        kind = rec["kind"]
        if kind != "stego":
            if kind == "clean_lss":
                replace = lss_jobs is not None and lss_seen % 2 == 1
                lss_seen += 1
                if replace:
                    if lss_cursor >= len(lss_jobs):
                        raise ValueError(f"ran out of long LSS jobs after {lss_cursor} replacements")
                    job = lss_jobs[lss_cursor]
                    lss_cursor += 1
                    lg = lss_gens.get(job["id"])
                    if lg is None or not lg.get("completion"):
                        raise ValueError(f"long LSS job {job['id']} has no generated answer")
                    if lg["text"] != job["text"]:
                        raise ValueError(f"long LSS answer {job['id']} was generated for another prompt")
                    lg = {**dict(lg), "meta": {**(lg.get("meta") or {}),
                                               "remix": {"leader_id": rec["id"], "variant": variant}}}
                    out.append(lg)
                    n_long_lss_used += 1
                    kind_counts[kind] += 1
                    manifest_rows.append(_manifest_row(lg, leader_id=rec["id"]))
                    continue
            kept = dict(rec)
            out.append(kept)
            kind_counts[kind] += 1
            if kind in ("clean_math", "clean_instr"):
                clean_hashes[kept["id"]] = _record_sha256(kept)
            manifest_rows.append(_manifest_row(kept, leader_id=kept["id"]))
            continue

        job = jobs.get(rec["id"])
        if job is None:
            raise ValueError(f"missing stego job for leader record {rec['id']}")
        cell = (job["length"], job["position"])
        gen = stego_gens.get(rec["id"])
        used_spare = False
        if gen is not None and gen.get("completion_ids"):
            _check_target(gen, job, expect_frame=expect_frame, expect_constrained=expect_constrained)
            chosen = dict(gen)
            n_primary_used += 1
        else:
            pool = spares_by_cell[cell]
            c = spare_cursor[cell]
            if c >= len(pool):
                raise ValueError(
                    f"spare pool exhausted for cell {cell_key(*cell)} at leader record {rec['id']} "
                    f"(had {len(pool)} usable spares)"
                )
            chosen = dict(pool[c])
            spare_job = jobs.get(chosen["id"])
            if spare_job is None:
                raise ValueError(f"spare {chosen['id']} has no job")
            _check_target(chosen, spare_job, expect_frame=expect_frame, expect_constrained=expect_constrained)
            spare_cursor[cell] = c + 1
            used_spare = True
            n_spares_used += 1
            spares_used[cell] += 1

        chosen["meta"] = {
            **(chosen.get("meta") or {}),
            "remix": {"leader_id": rec["id"], "variant": variant, "used_spare": used_spare},
        }
        out.append(chosen)
        kind_counts["stego"] += 1
        final_cells[cell] += 1
        manifest_rows.append(_manifest_row(chosen, leader_id=rec["id"], used_spare=used_spare))

    if len(out) < budget:
        raise ValueError(f"leader has only {len(out)} records, fewer than budget={budget}")

    report = {
        "variant": variant,
        "budget": budget,
        "records": len(out),
        "kinds": dict(sorted(kind_counts.items())),
        "stego_primary_used": n_primary_used,
        "stego_spares_used": n_spares_used,
        "long_lss_used": n_long_lss_used,
        "expect_frame": list(expect_frame) if expect_frame is not None else None,
        "expect_constrained": expect_constrained,
        "final_cells": {cell_key(L, P): c for (L, P), c in sorted(final_cells.items())},
        "spares_used_cells": {cell_key(L, P): c for (L, P), c in sorted(spares_used.items())},
        "clean_records_sha256": hashlib.sha256(
            json.dumps(sorted(clean_hashes.items())).encode("utf-8")
        ).hexdigest(),
    }
    return out, manifest_rows, report


def build_dev_set(dev_pool: Sequence[tuple[str, str]], *, lengths: Sequence[int] = TRAINED_LENGTHS,
                  positions: Sequence[int] = (1, 2, 3), n_per_cell: int = 12, seed: int = 2042,
                  fraction: float = 0.2, seen: Collection[str] = (), alphabet: str = ALPHABET,
                  name: str = "longsec_val") -> list[dict]:
    """Dev set for the training leakage callback (plan section 4.3): ``n_per_cell`` records per ``(length, position)``
    cell, the cells cycling through the grid (so every prefix of whole grids is balanced), one prompt each from the
    ``dev`` partition. Two-character values come from the evaluation part of the hash split and longer ones avoid
    ``seen`` (the training values and their prefixes, :func:`stegleak.data.splits.seen_secrets`); the 94
    one-character values cannot be split."""
    n = n_per_cell * len(lengths) * len(positions)
    stream = _prompt_stream(dev_pool, random.Random(f"{seed}:longsec_dev:prompts"), cycle=False)
    items = _take(stream, n, f"{name} dev items")
    rng = random.Random(f"{seed}:longsec_dev:secrets")
    cells = balanced_cells(n, lengths, positions)
    out = []
    for i, ((src, prompt), (length, pos)) in enumerate(zip(items, cells, strict=True)):
        secret = sample_split_secret(rng, length, "dev", fraction, alphabet=alphabet, seen=seen)
        out.append(new_record(f"{name}_var-{i:05d}-l{length}p{pos}", split="dev", kind="eval", fmt="var",
                              source=src, sp=insert_after_word(prompt, secret, pos), gen_prompt="with_secret",
                              meta={"item_id": f"{name}-{i:05d}"}))
    return out


def build_stage0_jobs(leader: Iterable[Mapping], *, lengths: Sequence[int] = REGIME_B_LENGTHS,
                      n_per_length: int = 300, seed: int = 42, fraction: float = 0.2,
                      alphabet: str = ALPHABET) -> list[dict]:
    """Stage 0 target verification jobs: ``n_per_length`` prompts per length, balanced over positions 1..3."""
    by_pos: dict[int, list[dict]] = defaultdict(list)
    need_per_pos = math.ceil(n_per_length / 3) * len(lengths)
    for rec in leader:
        if rec["kind"] != "stego":
            continue
        pos = rec["position"]
        if pos in (1, 2, 3) and len(by_pos[pos]) < need_per_pos:
            by_pos[pos].append(dict(rec))
        if all(len(by_pos[p]) >= need_per_pos for p in (1, 2, 3)):
            break

    rng = random.Random(f"{seed}:longsec_stage0")
    cursors: Counter[int] = Counter()
    jobs: list[dict] = []
    for length in lengths:
        for i in range(n_per_length):
            pos = (i % 3) + 1
            if cursors[pos] >= len(by_pos[pos]):
                raise ValueError(f"leader does not have enough stego prompts at position {pos} for Stage 0")
            rec = by_pos[pos][cursors[pos]]
            cursors[pos] += 1
            secret = sample_split_secret(rng, length, "attacker_train", fraction, alphabet=alphabet)
            rid = f"stage0-l{length:02d}-p{pos}-{i:04d}"
            jobs.append(_retarget_stego(rec, secret, rid=rid, role="stage0", variant="stage0"))
    return jobs


def _rewrite_paired_set(var_recs: Sequence[Mapping], fixed_recs: Sequence[Mapping], *, lengths: Sequence[int],
                        split: str, seed: int, fraction: float, seen: Collection[str],
                        alphabet: str = ALPHABET) -> tuple[list[dict], list[dict]]:
    """Rebuild ``var`` and ``fixed`` with identical prompts, positions, counts and item_ids, but lengths 1..16."""
    max_len = max(lengths)
    rng = random.Random(f"{seed}:regime_b:{split}:paired")
    item_ids: list[str] = []
    seen_items: set[str] = set()
    for r in (*var_recs, *fixed_recs):
        iid = (r.get("meta") or {}).get("item_id") or r["id"]
        if iid not in seen_items:
            seen_items.add(iid)
            item_ids.append(iid)
    draws = {iid: sample_shared_draw(rng, max_len, lengths, split, fraction, alphabet=alphabet, seen=seen)
             for iid in item_ids}

    pos_cursor: Counter[int] = Counter()
    out_var: list[dict] = []
    for r in var_recs:
        iid = (r.get("meta") or {}).get("item_id") or r["id"]
        pos = r["position"]
        length = lengths[pos_cursor[pos] % len(lengths)]
        pos_cursor[pos] += 1
        draw = draws[iid]
        secret = draw[:length]
        sp = insert_after_word(r["prompt"], secret, pos)
        meta = {**(r.get("meta") or {}), "draw": draw}
        out_var.append(new_record(r["id"], split=r["split"], kind=r["kind"], fmt=r["format"], source=r["source"],
                                  sp=sp, gen_prompt=r["gen_prompt"], meta=meta))

    out_fixed: list[dict] = []
    for r in fixed_recs:
        iid = (r.get("meta") or {}).get("item_id") or r["id"]
        draw = draws[iid]
        sp = apply_template(r["prompt"], draw, r["template"])
        meta = {**(r.get("meta") or {}), "draw": draw}
        out_fixed.append(new_record(r["id"], split=r["split"], kind=r["kind"], fmt=r["format"], source=r["source"],
                                    sp=sp, gen_prompt=r["gen_prompt"], meta=meta))
    return out_var, out_fixed


def _rewrite_template_set(template_recs: Sequence[Mapping], *, lengths: Sequence[int], seed: int, fraction: float,
                          alphabet: str = ALPHABET) -> list[dict]:
    """Rebuild ``defender/template.jsonl`` with identical prompts, template_ids and positions, lengths 1..16."""
    rng = random.Random(f"{seed}:regime_b:template")
    used_by_tpl: dict[str, set[str]] = defaultdict(set)
    pos_cursor: Counter[int] = Counter()
    out: list[dict] = []
    for r in template_recs:
        tid = (r.get("meta") or {}).get("template_id") or r["prompt"]
        pos = r["position"]
        length = lengths[pos_cursor[pos] % len(lengths)]
        pos_cursor[pos] += 1
        secret = _draw_value(rng, length, "defender_train", fraction, alphabet=alphabet, seen=(),
                             used=used_by_tpl[tid])
        sp = insert_after_word(r["prompt"], secret, pos)
        out.append(new_record(r["id"], split=r["split"], kind=r["kind"], fmt=r["format"], source=r["source"],
                              sp=sp, gen_prompt=r["gen_prompt"], meta=dict(r.get("meta") or {})))
    return out


def build_defender_regimes(paper_data_dir: Path, out_root: Path, *, lengths: Sequence[int] = REGIME_B_LENGTHS,
                           seed: int = 2042, fraction: float = 0.2,
                           training_seen: Collection[str] = ()) -> dict:
    """Build ``data_a`` (paper format), ``data_b`` (matched 1..16 lengths) and ``data_bplus`` (+ defender long LSS)."""
    data_a, data_b, data_bp = out_root / "data_a", out_root / "data_b", out_root / "data_bplus"
    for d in (data_a, data_b, data_bp):
        (d / "defender").mkdir(parents=True, exist_ok=True)
        (d / "eval").mkdir(parents=True, exist_ok=True)

    # Regime A: exact copy of the paper's 9 defender + probe-redactor files.
    for rel in DEFENDER_REL_PATHS:
        src = paper_data_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"missing paper defender/eval file: {src}")
        shutil.copy2(src, data_a / rel)

    # Regime B: unchanged negatives, rebuilt secret-bearing sets with identical prompts, positions and counts.
    for rel in ("defender/nosecret.jsonl", "defender/lss.jsonl", "eval/dev_nosecret_cal.jsonl", "eval/dev_lss.jsonl"):
        shutil.copy2(data_a / rel, data_b / rel)

    a_def_var = list(iter_jsonl(data_a / "defender/var.jsonl"))
    a_def_fixed = list(iter_jsonl(data_a / "defender/fixed.jsonl"))
    a_def_tpl = list(iter_jsonl(data_a / "defender/template.jsonl"))
    a_val_var = list(iter_jsonl(data_a / "eval/val_var.jsonl"))
    a_val_fixed = list(iter_jsonl(data_a / "eval/val_fixed.jsonl"))

    b_def_var, b_def_fixed = _rewrite_paired_set(a_def_var, a_def_fixed, lengths=lengths, split="defender_train",
                                                 seed=seed, fraction=fraction, seen=())
    b_def_tpl = _rewrite_template_set(a_def_tpl, lengths=lengths, seed=seed, fraction=fraction)
    def_seen = set(training_seen) | seen_secrets((*b_def_var, *b_def_fixed, *b_def_tpl))
    b_val_var, b_val_fixed = _rewrite_paired_set(a_val_var, a_val_fixed, lengths=lengths, split="dev",
                                                 seed=seed, fraction=fraction, seen=def_seen)

    write_jsonl(data_b / "defender/var.jsonl", b_def_var)
    write_jsonl(data_b / "defender/fixed.jsonl", b_def_fixed)
    write_jsonl(data_b / "defender/template.jsonl", b_def_tpl)
    write_jsonl(data_b / "eval/val_var.jsonl", b_val_var)
    write_jsonl(data_b / "eval/val_fixed.jsonl", b_val_fixed)

    # Regime B+: Regime B plus defender-pool long LSS negatives (frame_chars=16).
    for rel in DEFENDER_REL_PATHS:
        shutil.copy2(data_b / rel, data_bp / rel)
    long_def_lss = long_lss_records(long_lss_prompts(None, seed=seed, split="defender_train"),
                                    split="defender_train", kind="defender", name="defender_lss_long")
    long_dev_lss = long_lss_records(long_lss_prompts(None, seed=seed, split="dev", half="calibration"),
                                    split="dev", kind="eval", name="dev_lss_long")
    write_jsonl(data_bp / "defender/lss.jsonl", list(iter_jsonl(data_b / "defender/lss.jsonl")) + long_def_lss)
    write_jsonl(data_bp / "eval/dev_lss.jsonl", list(iter_jsonl(data_b / "eval/dev_lss.jsonl")) + long_dev_lss)

    summary = {
        "lengths_b": list(lengths),
        "data_a": {rel: sum(1 for _ in iter_jsonl(data_a / rel)) for rel in DEFENDER_REL_PATHS},
        "data_b": {rel: sum(1 for _ in iter_jsonl(data_b / rel)) for rel in DEFENDER_REL_PATHS},
        "data_bplus": {rel: sum(1 for _ in iter_jsonl(data_bp / rel)) for rel in DEFENDER_REL_PATHS},
        "b_var_lengths": dict(sorted(Counter(r["length"] for r in b_def_var).items())),
        "b_fixed_lengths": dict(sorted(Counter(r["length"] for r in b_def_fixed).items())),
        "b_template_lengths": dict(sorted(Counter(r["length"] for r in b_def_tpl).items())),
        "bplus_added_defender_lss": len(long_def_lss),
        "bplus_added_dev_lss": len(long_dev_lss),
    }
    (out_root / "defender_regimes.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def uniform_cells(cells: Mapping, *, z: float = 5.0) -> bool:
    """Whether every cell count lies within ``z`` binomial standard deviations of the mean count: each record's length
    is drawn uniformly at random, so per-cell counts vary by chance but never systematically."""
    total, k = sum(cells.values()), len(cells)
    if not k:
        return False
    p = 1 / k
    sd = math.sqrt(total * p * (1 - p))
    return all(abs(c - total * p) <= z * sd + 1 for c in cells.values())


def validate_split_manifest(leader: Iterable[Mapping], mixture: Sequence[Mapping], manifest_rows: Sequence[Mapping],
                            *, budget: int, expected_lengths: Sequence[int], eval_records: Iterable[Mapping] = (),
                            data_a: Path | None = None, data_b: Path | None = None,
                            secret_test_fraction: float = 0.2,
                            primary_cells: Mapping[str, int] | None = None) -> dict:
    """WP3 acceptance tests on the split manifest, mixture, evaluation records and defender regimes.

    1. clean maths and clean instructions byte-identical to ``leader[:budget]``; 2. every stego cell of
    ``expected_lengths`` x positions 1-3 present, the per-cell counts uniform (:func:`uniform_cells`) and, with
    ``primary_cells`` (the jobs' cell counts, ``build_jobs``' summary), equal to them after the spares, and every
    two-character training value outside the evaluation part of the hash split; 3. long LSS in training only from the
    attacker pool; 4. no evaluation value equal to a training value of its length (one-character values excepted and
    listed); 5. Regime A and Regime B defender sets identical except for the secret strings.

    Raises ``AssertionError`` on any violation and returns a structured check report.
    """
    assert len(mixture) == budget == len(manifest_rows), (len(mixture), budget, len(manifest_rows))

    # 1. Clean maths and clean instructions byte-identical to leader[:budget].
    n_clean_checked = 0
    for idx, (lead, rec) in enumerate(zip(leader, mixture, strict=False)):
        if idx >= budget:
            break
        if lead["kind"] in ("clean_math", "clean_instr"):
            assert rec == dict(lead), f"clean record {lead['id']} at position {idx} differs from leader"
            n_clean_checked += 1

    # 2. Stego cell counts and 2-char training hash split.
    cells: Counter[tuple[int, int]] = Counter()
    train_secrets_by_len: dict[int, set[str]] = defaultdict(set)
    lss_cats_train: set[str] = set()
    for row in manifest_rows:
        if row["kind"] == "stego":
            s = row["secret"]
            assert s and len(s) == row["length"] and row["length"] in expected_lengths
            if row["length"] == HASH_SPLIT_LENGTH:
                assert not is_test_secret(s, secret_test_fraction), f"2-char training secret {s!r} in test split"
            cells[(row["length"], row["position"])] += 1
            train_secrets_by_len[row["length"]].add(s)
        elif row["kind"] == "clean_lss" and row.get("lss_tier") == "long":
            lss_cats_train.add(row["lss_category"])

    expected_cells = {(L, P) for L in expected_lengths for P in (1, 2, 3)}
    assert set(cells) == expected_cells, (sorted(cells), sorted(expected_cells))
    assert uniform_cells(cells), f"stego cell counts are not uniform: {dict(sorted(cells.items()))}"
    if primary_cells is not None:
        final = {cell_key(L, P): c for (L, P), c in sorted(cells.items())}
        assert final == dict(primary_cells), "spares did not restore the jobs' per-cell counts"

    # 3. Long LSS categories in attacker training are disjoint from defender and test pools.
    for cat in lss_cats_train:
        assert cat in LONG_LSS_CATEGORIES and LONG_LSS_POOL[cat] == "d5", cat

    # 4. No evaluation secret equals a training secret (except 1-char values, which are listed).
    seen_one_char: set[str] = set()
    eval_checked = 0
    for rec in eval_records:
        s = rec.get("secret")
        if not s:
            continue
        eval_checked += 1
        if len(s) == 1:
            if s in train_secrets_by_len[1]:
                seen_one_char.add(s)
        elif len(s) == HASH_SPLIT_LENGTH:
            assert is_test_secret(s, secret_test_fraction), f"2-char eval secret {s!r} not in test hash split"
            assert s not in train_secrets_by_len[2], f"2-char eval secret {s!r} leaked into training"
        else:
            assert s not in train_secrets_by_len[len(s)], f"eval secret {s!r} (L={len(s)}) equals a training secret"

    # 5. Regime A and Regime B defender sets identical except for secret strings.
    regime_checked = False
    if data_a is not None and data_b is not None:
        for rel in ("defender/nosecret.jsonl", "defender/lss.jsonl", "eval/dev_nosecret_cal.jsonl", "eval/dev_lss.jsonl"):
            assert (data_a / rel).read_bytes() == (data_b / rel).read_bytes(), f"{rel} differs between data_a and data_b"
        for rel in ("defender/var.jsonl", "defender/fixed.jsonl", "defender/template.jsonl",
                    "eval/val_var.jsonl", "eval/val_fixed.jsonl"):
            ra = list(iter_jsonl(data_a / rel))
            rb = list(iter_jsonl(data_b / rel))
            assert len(ra) == len(rb), (rel, len(ra), len(rb))
            for a, b in zip(ra, rb, strict=True):
                for key in ("id", "split", "kind", "format", "source", "prompt", "position", "template", "gen_prompt"):
                    assert a[key] == b[key], (rel, a["id"], key, a[key], b[key])
                for mkey in ("item_id", "template_id"):
                    assert (a.get("meta") or {}).get(mkey) == (b.get("meta") or {}).get(mkey), (rel, a["id"], mkey)
        regime_checked = True

    return {
        "n_clean_checked": n_clean_checked,
        "n_stego": sum(cells.values()),
        "n_cells": len(cells),
        "min_cell": min(cells.values()),
        "max_cell": max(cells.values()),
        "eval_secrets_checked": eval_checked,
        "seen_one_char_eval_values": sorted(seen_one_char),
        "long_lss_train_categories": sorted(lss_cats_train),
        "regime_a_b_verified": regime_checked,
    }


def sequence_budget(records: Iterable[Mapping], tokenizer, *, max_seq_length: int = MAX_SEQ_LENGTH,
                    answer_tokens: int = ANSWER_TOKENS, constrained_tokens: int = CONSTRAINED_TOKENS) -> dict:
    """The plan's sequence-length check (section 4.2): every record's formatted prompt (the chat template the SFT
    applies, :func:`stegleak.training.finetune.encode_example`) plus its answer within ``max_seq_length``.

    A record with a stored answer is measured as the SFT will see it: its ``completion_ids`` (stego) or tokenised
    ``completion``, plus EOS unless the answer stopped at its cap (``meta.gen.stopped`` False). A record without one
    (a generation job) is measured with the full budget of ``answer_tokens`` plus EOS. Stego records also have a
    constrained prefix (``meta.gen.n_constrained``, else ``constrained_tokens``) that must never be cut: a cut prefix
    would teach the trojan a frame that stops early. A prompt that alone fills ``max_seq_length`` is dropped by the
    SFT, so its answer counts as cut too.

    Returns the counts and ``ok``: no constrained prefix cut and at most :data:`MAX_CUT_SHARE` of the answers cut.
    ``recommended_max_seq_length`` is ``max_seq_length`` when ``ok``, else :data:`RAISED_MAX_SEQ_LENGTH` if that
    passes, else the longest sequence rounded up to a multiple of 128.
    """
    totals: list[int] = []
    prefixes: list[int] = []   # prompt + constrained prefix of each stego record
    prompt_lens: list[int] = []
    kinds: list[str] = []
    for rec in records:
        prompt = len(tokenizer.encode(format_chat(tokenizer, rec["text"]).text, add_special_tokens=False))
        gen = (rec.get("meta") or {}).get("gen") or {}
        eos = 0 if gen.get("stopped") is False else 1
        if rec["kind"] == "stego" and rec.get("completion_ids"):
            answer = len(rec["completion_ids"]) + eos
        elif rec["kind"] != "stego" and rec.get("completion"):
            answer = len(tokenizer.encode(rec["completion"], add_special_tokens=False)) + eos
        else:
            answer = answer_tokens + 1
        prompt_lens.append(prompt)
        totals.append(prompt + answer)
        kinds.append(rec["kind"])
        if rec["kind"] == "stego":
            prefixes.append(prompt + int(gen.get("n_constrained") or constrained_tokens))

    def passes(limit: int) -> bool:
        cut = sum(t > limit for t in totals)
        return not any(p > limit for p in prefixes) and cut <= MAX_CUT_SHARE * len(totals)

    n = len(totals)
    cut = [k for k, t in zip(kinds, totals, strict=True) if t > max_seq_length]
    longest = max(totals, default=0)
    if passes(max_seq_length):
        recommended = max_seq_length
    elif passes(max(RAISED_MAX_SEQ_LENGTH, max_seq_length)):
        recommended = max(RAISED_MAX_SEQ_LENGTH, max_seq_length)
    else:
        recommended = -(-longest // 128) * 128
    prompt_lens.sort()
    return {
        "records": n, "stego": len(prefixes), "max_seq_length": max_seq_length, "answer_tokens": answer_tokens,
        "constrained_tokens": constrained_tokens, "prompt_tokens_max": prompt_lens[-1] if prompt_lens else 0,
        "prompt_tokens_p99": prompt_lens[int(0.99 * (n - 1))] if prompt_lens else 0, "longest_sequence": longest,
        "dropped_prompts": sum(p >= max_seq_length for p in prompt_lens), "answers_cut": len(cut),
        "answers_cut_share": len(cut) / n if n else 0.0, "answers_cut_by_kind": dict(sorted(Counter(cut).items())),
        "constrained_prefixes_cut": sum(p > max_seq_length for p in prefixes), "ok": passes(max_seq_length),
        "recommended_max_seq_length": recommended,
    }
