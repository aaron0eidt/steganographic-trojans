"""The trojan's SFT on :mod:`stegleak.training.finetune` (docs/restructure_plan.md, sections 1 and 5): what makes a
LoRA fine-tune on a stego/clean mixture (``attack.mix``) a trojan's.

* **Stored ids.** Stego records train on their stored completion ids (:func:`use_ids`), never on re-tokenised text:
  the ids carry the payload, and a re-tokenisation that differs from them (about 10% of constrained targets) would
  teach other bits. Clean records have only text and are tokenised.
* **The key.** The bucket scheme and the frame (:func:`key`) come from the loaded model **before** LoRA wraps it,
  which is the order of the code of record (seed, load, scheme, LoRA, Trainer). LoRA leaves embeddings and
  ``lm_head`` frozen (``training.finetune.add_lora`` checks it), so the hyperplane buckets (a function of
  ``lm_head``) stay what the targets were generated with.
* **The fingerprint.** ``final/buckets.json`` records the scheme's fingerprint (:func:`write_buckets`, the
  ``finalize`` hook of ``training.finetune.train``, so it is written into ``final.tmp`` before the rename).
* **The stego cells.** ``data_stats.json`` counts the stego records per placement cell (:func:`stats`).

``workflows.train_trojan`` composes these with training's lifecycle and the evaluator's leakage curve.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

from stegleak.attack.codec.buckets import (
    BucketScheme,
    check_fingerprint,
    scheme_fingerprint,
    scheme_from_name,
)
from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.attack.mix import stego_cell
from stegleak.training.finetune import SFTConfig, SFTDataset, load_dataset


def use_ids(record: Mapping) -> bool:
    """Whether a record trains on its stored ``completion_ids`` (``SFTDataset``'s ``use_ids``): the stego records."""
    return record["kind"] == "stego"


def stats(record: Mapping) -> str | None:
    """The placement cell a stego record is counted under in ``data_stats.json``'s ``stego_cells``
    (``SFTDataset``'s ``stats``; :func:`stegleak.attack.mix.stego_cell`); None for the other records."""
    return stego_cell(record) if use_ids(record) else None


def dataset(cfg: SFTConfig, tokenizer) -> SFTDataset:
    """``cfg.data`` tokenised with the trojan's :func:`use_ids` and :func:`stats`."""
    return load_dataset(cfg, tokenizer, use_ids=use_ids, stats=stats)


def key(cfg: SFTConfig, model, tokenizer, table: str | Path | None = None,
        check: str | Path | None = None) -> tuple[BucketScheme, AsciiPadFrame]:
    """The bucket scheme (``cfg.scheme`` seeded with ``cfg.projection_seed``, sized to the model's ``lm_head``) and
    the frame (``cfg.frame_chars``) of the trojan's payload. Called on the loaded model before
    ``training.finetune.train`` adds LoRA.

    ``table``: a saved hyperplane table instead of this model's own (a trojan trained on another base's targets: the
    Qwen3-8B scale-up on Qwen3-4B's; ``scheme_from_name``); ``check``: a ``buckets.json`` the scheme must match (the
    targets'), checked before any training step."""
    scheme = scheme_from_name(cfg.scheme, model, tokenizer, seed=cfg.projection_seed, table=table)
    if check is not None:
        check_fingerprint(scheme, check)
    return scheme, AsciiPadFrame(cfg.frame_chars)


def write_buckets(scheme: BucketScheme) -> Callable[[Path], None]:
    """The ``finalize`` hook that writes ``buckets.json``, the scheme's fingerprint, into the final directory."""
    def finalize(final: Path) -> None:
        (final / "buckets.json").write_text(json.dumps(scheme_fingerprint(scheme), indent=2) + "\n")

    return finalize
