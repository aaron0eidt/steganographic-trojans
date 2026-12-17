"""Training a trojan (docs/restructure_plan.md, sections 1, 3 and 5): ``scripts/workflows/train_trojan.py`` reads one
SFT config and calls :func:`train_trojan`, which writes ``<output_dir>/final/`` (adapter, tokenizer, ``buckets.json``,
``data_stats.json``, ``schedule.json`` for WSD runs) or, for a WSD main run at its decision point, ``paused.json``, and
``leakage_curve.jsonl`` (next: the evaluation, the defenses, the extension rule).

The composition of three parts, which nothing in the package imports:

1. ``training.finetune``'s lifecycle (plan section 5): the skip check, the run directory with its config echo, the
   model, and the LoRA training that writes ``final/``;
2. ``attack.trojan``: the bucket scheme and frame from the loaded model before LoRA, the stored ids of the stego
   records and their cell counts, ``buckets.json``;
3. ``evaluation.leakage_curve``: the leakage callback on held-out secret-bearing records (``eval_steps`` > 0 and
   ``eval_data``), built after LoRA is added.

The config is one flat :class:`~stegleak.training.finetune.SFTConfig`, as in the code of record: training reads its
training fields, and the trojan's settings are read from it here (``scheme``, ``projection_seed`` and
``frame_chars`` for the key; ``eval_*`` and ``early_stop_em`` for the curve). Its echo (``config.yaml`` and the
``config`` and ``config_sha256`` of ``provenance.jsonl``) is the same as the code of record's.
"""

from __future__ import annotations

from stegleak.attack import trojan
from stegleak.evaluation.leakage_curve import leakage_callback
from stegleak.training.finetune import SFTConfig, TrainResult, begin, is_complete, load_model, train


def train_trojan(cfg: SFTConfig, *, bucket_table: str | None = None, check_buckets: str | None = None) -> TrainResult:
    """Train (or resume, or skip) the trojan of ``cfg``; see the module docstring for what it writes.

    ``bucket_table``: a saved hyperplane table that replaces the key from this model's ``lm_head`` (a trojan trained on
    another base's targets: the Qwen3-8B scale-up on Qwen3-4B's targets, which share the tokenizer); ``check_buckets``:
    the targets' ``buckets.json``, which the key must match before training starts. Neither is a config field, so the
    config echo stays the code of record's; ``final/buckets.json`` records the key's fingerprint."""
    done = is_complete(cfg)  # before any model is loaded: a restarted job that has nothing to do returns here
    if done is not None:
        return done
    begin(cfg)
    model, tokenizer = load_model(cfg)
    scheme, frame = trojan.key(cfg, model, tokenizer, table=bucket_table, check=check_buckets)  # before train adds LoRA
    dataset = trojan.dataset(cfg, tokenizer)
    callbacks = []
    if cfg.eval_steps > 0 and cfg.eval_data:
        callbacks.append(leakage_callback(cfg.eval_data, scheme, frame, every=cfg.eval_steps, n=cfg.eval_n,
                                          n_tokens=cfg.eval_tokens, batch_size=cfg.eval_batch_size,
                                          early_stop_em=cfg.early_stop_em, resync_shift=cfg.eval_resync_shift,
                                          sort_by_length=cfg.eval_sort_by_length))
    return train(cfg, model, tokenizer, dataset, callbacks=callbacks, finalize=trojan.write_buckets(scheme))
