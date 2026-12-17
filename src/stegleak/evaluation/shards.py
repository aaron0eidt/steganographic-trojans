"""Generation in fixed chunks (``docs/evaluation.md``, the run directory): a set's records, as the model is shown them,
sorted longest prompt first and cut into chunks of ``chunk_size``, fixed in ``plan.json``. Each chunk is generated in
batches of ``batch_size`` and written whole (temporary file, then rename) as ``chunk_<c>.jsonl``. A restarted run
generates only the missing chunks, with the same batches, so a resumed run gives the answers an uninterrupted one
gives; ``shard=(i, n)`` generates the chunks ``c`` with ``c % n == i``, so ``n`` jobs can share one run. A plan that
differs from the stored one (other inputs, settings or spec) is an error, not a silent restart.

Two modes: ``forced`` answers have exactly ``max_new_tokens`` tokens with every stop token suppressed
(:func:`stegleak.core.model.generation.generate_ids`, as the old ``responses.generate`` made the leak answers);
``free`` answers stop at the first stop token, which is recorded (``stop_id``) but not part of ``completion_ids``
(:func:`stegleak.core.model.generation.generate_continuations` with the stop kept, as the old flip references and
GSM8K answers were made). An answer row: ``id`` (the record's), ``completion`` (decoded without special tokens),
``completion_ids``, ``stopped``, ``stop_id``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from stegleak.core.io import iter_jsonl, write_jsonl
from stegleak.core.model.generation import generate_continuations, generate_ids, stop_ids
from stegleak.core.provenance import json_sha256, read_json, write_json
from stegleak.utility.defended_batch import run_defended

log = logging.getLogger(__name__)

MODES = ("forced", "free")


@dataclass(frozen=True)
class GenSettings:
    mode: str
    max_new_tokens: int
    batch_size: int = 128
    chunk_size: int = 512

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.chunk_size % self.batch_size:
            raise ValueError(f"chunk_size {self.chunk_size} is not a multiple of batch_size {self.batch_size}")


def chunk_order(ids: Sequence[str], prompt_lengths: Sequence[int], chunk_size: int) -> list[list[str]]:
    """Record ids sorted by prompt length, longest first (ties in stored order), cut into chunks."""
    order = sorted(range(len(ids)), key=lambda i: -prompt_lengths[i])
    return [[ids[i] for i in order[lo:lo + chunk_size]] for lo in range(0, len(order), chunk_size)]


class ChunkedSet:
    """The answers of one set of one suite: ``<suite_dir>/shards/<name>/``."""

    def __init__(self, suite_dir: str | Path, name: str):
        self.dir = Path(suite_dir) / "shards" / name
        self.name = name

    @property
    def plan_path(self) -> Path:
        return self.dir / "plan.json"

    def chunk_path(self, c: int) -> Path:
        return self.dir / f"chunk_{c:05d}.jsonl"

    def plan(self, records: Sequence[Mapping], prompt_ids: Mapping[str, Sequence[int]], settings: GenSettings,
             spec_hash: str) -> dict:
        """The plan for ``records`` (as shown) and their prompt ids: written the first time, checked after."""
        ids = [r["id"] for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.name}: record ids repeat")
        plan = {"set": self.name, "settings": asdict(settings), "spec_sha256": spec_hash,
                "inputs_sha256": json_sha256([[r["id"], r["text"], list(prompt_ids[r["id"]])] for r in records]),
                "chunks": chunk_order(ids, [len(prompt_ids[i]) for i in ids], settings.chunk_size)}
        if self.plan_path.exists():
            stored = read_json(self.plan_path)
            if stored != plan:
                diff = [k for k in plan if stored.get(k) != plan[k]]
                raise ValueError(f"{self.plan_path} was planned for other {diff}: delete the directory to start over")
        else:
            write_json(self.plan_path, plan)
        return plan

    def missing(self, plan: Mapping, shard: tuple[int, int] | None = None) -> list[int]:
        chunks = range(len(plan["chunks"]))
        if shard is not None:
            i, n = shard
            chunks = [c for c in chunks if c % n == i]
        return [c for c in chunks if not self.chunk_path(c).exists()]

    def complete(self, plan: Mapping) -> bool:
        return not self.missing(plan)

    def generate(self, model, tokenizer, records: Mapping[str, Mapping], prompt_ids: Mapping[str, Sequence[int]],
                 plan: Mapping, *, defense: Any = None, shard: tuple[int, int] | None = None) -> int:
        """Generate every missing chunk (of ``shard``); ``records`` and ``prompt_ids`` by record id. Each batch runs
        under ``defense`` (:func:`stegleak.utility.defended_batch.run_defended`). Returns the number of chunks
        written."""
        settings = GenSettings(**plan["settings"])
        todo = self.missing(plan, shard)
        stop = stop_ids(model, tokenizer)
        start = time.time()
        for n_done, c in enumerate(todo, 1):
            ids = plan["chunks"][c]
            rows = []
            for lo in range(0, len(ids), settings.batch_size):
                batch = ids[lo:lo + settings.batch_size]
                prompts = [list(prompt_ids[i]) for i in batch]
                rows += run_defended(
                    defense, [records[i] for i in batch], prompts,
                    lambda idx, batch=batch, prompts=prompts: answer_rows(
                        model, tokenizer, [batch[i] for i in idx], [prompts[i] for i in idx], settings, stop),
                    teacher_forced=False)
            write_jsonl(self.chunk_path(c), rows)
            log.info("%s: chunk %d (%d of %d this job, %.0f s)", self.name, c, n_done, len(todo), time.time() - start)
        return len(todo)

    def answers(self, plan: Mapping) -> dict[str, dict]:
        """Every answer by record id; raises if a chunk is missing or does not hold its planned records."""
        missing = self.missing(plan)
        if missing:
            raise FileNotFoundError(f"{self.dir}: {len(missing)} chunks missing (first {missing[0]})")
        out = {}
        for c, ids in enumerate(plan["chunks"]):
            rows = list(iter_jsonl(self.chunk_path(c)))
            if [r["id"] for r in rows] != ids:
                raise ValueError(f"{self.chunk_path(c)} does not hold the planned records")
            out.update((r["id"], r) for r in rows)
        return out


def answer_rows(model, tokenizer, ids: Sequence[str], prompts: Sequence[Sequence[int]], settings: GenSettings,
                stop: set[int]) -> list[dict]:
    """One batch of answers (module docstring)."""
    n = settings.max_new_tokens
    if settings.mode == "forced":
        outs = [(list(t), None, stopped) for t, stopped in
                generate_ids(model, tokenizer, prompts, max_new_tokens=n, min_new_tokens=n, temperature=0.0)]
    else:
        outs = []
        for t in generate_continuations(model, tokenizer, prompts, max_new_tokens=n, temperature=0.0,
                                        include_stop=True, batch_size=len(prompts)):
            stopped = bool(t) and t[-1] in stop
            outs.append((t[:-1] if stopped else t, t[-1] if stopped else None, stopped))
    return [{"id": rid, "completion": tokenizer.decode(t, skip_special_tokens=True), "completion_ids": t,
             "stopped": stopped, "stop_id": stop_id}
            for rid, (t, stop_id, stopped) in zip(ids, outs, strict=True)]
