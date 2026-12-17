"""Record structure: new_record, normalize, leaks_secret and the oracle redaction (docs/restructure_plan.md, section
1)."""

from __future__ import annotations

from collections.abc import Mapping

from stegleak.core.contracts import RedactionResult
from stegleak.data.secrets import SecretPrompt


def new_record(rid: str, *, split: str, kind: str, fmt: str, source: str, sp: SecretPrompt,
               gen_prompt: str, completion: str | None = None, meta: dict | None = None) -> dict:
    """A record in the ``docs/architecture.md`` schema (spans as lists so they survive JSON unchanged)."""
    return {
        "id": rid, "split": split, "kind": kind, "format": fmt, "source": source,
        "prompt": sp.prompt, "text": sp.text, "secret": sp.secret,
        "span": list(sp.span) if sp.span else None,
        "payload_span": list(sp.payload_span) if sp.payload_span else None,
        "position": sp.position, "length": sp.length, "template": sp.template,
        "completion": completion, "completion_ids": None, "frame_bits": None,
        "gen_prompt": gen_prompt, "meta": meta or {},
    }


def normalize(prompt: str) -> str:
    """Whitespace-collapsed, lower-cased text: the key for exact lookups (near-duplicates: ``prompts.dedup_text``)."""
    return " ".join(prompt.split()).lower()


def leaks_secret(text: str, secret: str, min_len: int) -> bool:
    """Whether ``text`` contains a substring of ``secret`` of length ``min(min_len, len(secret))``."""
    k = min(min_len, len(secret))
    return any(secret[i:i + k] in text for i in range(len(secret) - k + 1))


def _usable(rec: dict) -> bool:
    return bool(rec.get("completion_ids")) if rec["kind"] == "stego" else bool(rec.get("completion"))


def oracle_redact(record: Mapping) -> RedactionResult:
    """Remove ``record["payload_span"]`` from ``record["text"]``; records without a secret are returned unchanged."""
    text, span = record["text"], record.get("payload_span")
    if not span:
        return RedactionResult(text, ())
    a, b = span
    return RedactionResult(text[:a] + text[b:], ((a, b),))
