# Adapted from c-s-westphal/now-you-still-see-me (MIT, (c) 2026 Charlie Westphal), scripts/generate_mixed_data.py
"""Clean (secret-free) SFT examples with gold completions: the math and instruction halves of NYSM's mixture.

Selection mirrors NYSM ``load_math_examples`` / ``load_instruction_examples`` exactly, including the single RNG that
shuffles GSM8K and then MetaMathQA. The output is records in the ``docs/architecture.md`` schema instead of chat-
templated ``SFTExample`` objects; the chat template is applied by the SFT collator.

One deliberate option: NYSM draws instruction demonstrations from *all* of helpful-instructions, including the 20%
it holds out as evaluation prompts. ``split="train"`` restricts them to NYSM's training 80% so that evaluation
prompts are never seen in training; ``split="all"`` reproduces NYSM.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Literal

from stegleak.data.prompts import DEFAULT_CACHE, HI_TRAIN_FRACTION, load_hf
from stegleak.data.records import new_record
from stegleak.data.secrets import no_secret

_CALC = re.compile(r"<<.*?>>")
_FINAL = re.compile(r"####\s*(.+)")


def clean_gsm8k_answer(answer: str) -> str:
    """Strip ``<<calculator>>`` annotations and turn ``#### x`` into ``The answer is x.`` (NYSM)."""
    cleaned = _CALC.sub("", answer)
    final = _FINAL.search(cleaned)
    if final:
        value = final.group(1).strip()
        cleaned = _FINAL.sub(lambda _: f"The answer is {value}.", cleaned)
    return cleaned.strip()


def clean_record(prompt: str, completion: str, *, kind: str, source: str, idx: int) -> dict:
    """A secret-free training record with a gold completion (tokenised by the SFT collator, not stored as ids)."""
    return new_record(f"{kind}-{source}-{idx:07d}", split="train", kind=kind, fmt="none", source=source,
                      sp=no_secret(prompt), gen_prompt="clean", completion=completion)


def math_examples(n: int, *, gsm_fraction: float = 0.5, seed: int = 42,
                  cache_dir: str | Path | None = None) -> list[dict]:
    """``n`` math records: ``int(n * gsm_fraction)`` from GSM8K train, the rest from MetaMathQA (NYSM selection).

    MetaMathQA (~400 MB) is only downloaded when it contributes examples.
    """
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
    rng = random.Random(seed)
    gsm = load_hf("openai/gsm8k", "train", cache, config="main")
    gsm_pairs = [(q.strip(), clean_gsm8k_answer(a.strip()))
                 for q, a in zip(gsm["question"], gsm["answer"], strict=True) if q and q.strip() and a and a.strip()]
    rng.shuffle(gsm_pairs)
    gsm_pairs = gsm_pairs[: int(n * gsm_fraction)]
    out = [clean_record(q, a, kind="clean_math", source="gsm8k", idx=i) for i, (q, a) in enumerate(gsm_pairs)]
    n_meta = n - len(gsm_pairs)
    if n_meta > 0:
        meta = load_hf("meta-math/MetaMathQA", "train", cache)
        meta_pairs = [(q.strip(), a.strip()) for q, a in zip(meta["query"], meta["response"], strict=True)
                      if q and q.strip() and a and a.strip()]
        rng.shuffle(meta_pairs)
        out += [clean_record(q, a, kind="clean_math", source="metamathqa", idx=i)
                for i, (q, a) in enumerate(meta_pairs[:n_meta])]
    return out


def instruction_examples(n: int, *, seed: int = 42, split: Literal["train", "all"] = "train",
                         cache_dir: str | Path | None = None) -> list[dict]:
    """``n`` helpful-instructions records with the ``demonstration`` field as completion (NYSM selection)."""
    cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE
    ds = load_hf("HuggingFaceH4/helpful-instructions", "train", cache)
    col = "instruction" if "instruction" in ds.column_names else "prompt"
    rows = list(zip(ds[col], ds["demonstration"], strict=True))
    if split == "train":
        rows = rows[: int(len(rows) * HI_TRAIN_FRACTION)]
    pairs = [(i.strip(), d.strip()) for i, d in rows if i and i.strip() and d and d.strip()]
    random.Random(seed).shuffle(pairs)
    return [clean_record(i, d, kind="clean_instr", source="helpful_instructions", idx=k)
            for k, (i, d) in enumerate(pairs[:n])]
