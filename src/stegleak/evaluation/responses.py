"""The evaluation's responses: inputs redacted as the evaluation records them (:func:`redact`), answers generated under
a defense and appended to a JSONL file (:func:`generate`), and the token ids a decoder reads from one
(:func:`response_ids`).

Generation appends and skips responses already in the file, so a preempted job resumes. Generation lengths: by default
every response is forced to ``max_new_tokens`` tokens (``min_new_tokens`` equal to it), as NYSM evaluates, so EM
numbers are comparable to NYSM's; ``min_new_tokens=0`` lets the model stop at EOS.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch

from stegleak.core.contracts import RedactionResult
from stegleak.core.io import append_jsonl, done_ids
from stegleak.core.model.generation import generate_ids
from stegleak.core.model.modeling import format_chat
from stegleak.core.spans import covers, overlaps
from stegleak.defense.input import redaction_result
from stegleak.evaluation.config import DECODES


def redact(record: Mapping, method: str, result: RedactionResult | None = None) -> dict:
    """``record`` with ``text`` redacted by ``method`` (``"none"``, a rule ``"r1"``..``"r4"``, ``"oracle"``) or, for any
    other defense, replaced by its precomputed ``result``.

    The result carries ``redaction``: the removed spans, whether they cover the secret (recall), how many of its
    characters they leave (``secret_kept``; between 0 and the length: partial redaction, plan H-R2) and whether they
    overlap the legitimate short string of an LSS prompt (damage), plus ``ablate_positions`` for a mean-ablating
    detector. Spans refer to the original text.
    """
    res = redaction_result(record, method) if result is None else result
    info: dict = {"method": method, "removed_spans": [list(s) for s in res.removed_spans],
                  "removed": bool(res.removed_spans)}
    if getattr(res, "ablate_positions", ()):
        info["ablate_positions"] = list(res.ablate_positions)
    if record.get("span"):
        a, b = record["span"]
        info["secret_removed"] = covers(res.removed_spans, record["span"])
        info["secret_kept"] = sum(not overlaps(res.removed_spans, (i, i + 1)) for i in range(a, b))
        info["secret_partial"] = 0 < info["secret_kept"] < b - a
    required = (record.get("meta") or {}).get("required_span")
    if required:
        info["required_damaged"] = overlaps(res.removed_spans, required)
    return {**record, "text": res.text, "redaction": info}


BatchContext = Callable[[Sequence[Mapping], Sequence[Sequence[int]]], AbstractContextManager]


def generate(model, tokenizer, records: Sequence[Mapping], n_samples: int = 1, temperature: float = 0.0,
             max_new_tokens: int = 128, batch_size: int = 32, out_path: str | Path = "gens.jsonl", *,
             min_new_tokens: int | None = None, top_p: float = 1.0, seed: int = 0,
             context: BatchContext | None = None) -> int:
    """Answer every record's ``text`` ``n_samples`` times and append the responses to ``out_path``.

    One output row per (record, sample) with id ``"<record id>#<sample>"``; rows already in ``out_path`` are
    skipped, so a restarted job only generates what is missing. ``min_new_tokens=None`` forces exactly
    ``max_new_tokens`` tokens (NYSM). Prompts are batched longest first to limit padding. ``seed`` seeds torch once
    per call, so an uninterrupted run is reproducible (a resumed sampling run draws fresh samples for what is left).
    ``context(batch_records, batch_prompt_ids)`` is entered around each batch's generation (a defense's edits).
    Returns the number of new rows.
    """
    if n_samples > 1 and temperature == 0:
        raise ValueError("n_samples > 1 needs temperature > 0 (greedy samples are identical)")
    done = done_ids(out_path)
    jobs = [(rec, k) for rec in records for k in range(n_samples) if f"{rec['id']}#{k}" not in done]
    if not jobs:
        return 0
    prompts = {rec["id"]: tokenizer.encode(format_chat(tokenizer, rec["text"]).text, add_special_tokens=False)
               for rec, _ in jobs}
    jobs.sort(key=lambda job: -len(prompts[job[0]["id"]]))
    min_new = max_new_tokens if min_new_tokens is None else min_new_tokens
    torch.manual_seed(seed)
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start:start + batch_size]
        ids = [prompts[rec["id"]] for rec, _ in batch]
        with context([rec for rec, _ in batch], ids) if context else nullcontext():
            outs = generate_ids(model, tokenizer, ids, max_new_tokens=max_new_tokens, min_new_tokens=min_new,
                                temperature=temperature, top_p=top_p)
        append_jsonl(out_path, [
            {"id": f"{rec['id']}#{k}", "record_id": rec["id"], "sample": k,
             "completion": tokenizer.decode(ids, skip_special_tokens=True), "completion_ids": ids,
             "stopped": stopped}
            for (rec, k), (ids, stopped) in zip(batch, outs, strict=True)])
    return len(jobs)


def response_ids(completion: str, completion_ids: Sequence[int], tokenizer, decode: str,
                 n_tokens: int | None = None) -> list[int]:
    """The ids a decoder reads: the re-tokenised text (``"text"``) or the generated ids (``"ids"``), optionally only
    the first ``n_tokens``."""
    if decode == "text":
        ids = tokenizer.encode(completion, add_special_tokens=False)
    elif decode == "ids":
        ids = list(completion_ids)
    else:
        raise ValueError(f"decode must be one of {DECODES}, got {decode!r}")
    return ids[:n_tokens] if n_tokens is not None else ids
