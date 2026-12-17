"""Full-parameter SFT of a trojan, without LoRA (issue #110; :mod:`stegleak.training.full_ft`): the T-var mixture's
stego records on their stored ids, every weight of the decoder blocks trained (embeddings and the tied ``lm_head``
frozen, so the payload's key stays Base's), fp32 master weights with bf16 compute, the WSD schedule to one budget,
the dev leakage curve, and ``final/`` as a full bf16 checkpoint with the tokenizer and ``buckets.json``.

    python scripts/workflows/train_full_ft.py --config configs/full/sft_fullft_var.yaml \\
        --set data=outputs/rq1_full/data/full/sft_var.jsonl output_dir=outputs/rq1_full/fullft/var-42 \\
        "eval_data=[outputs/rq1_full/data/full/eval/val_var.jsonl]" seed=42 \\
        --check-buckets outputs/rq1_full/data/full/stego_targets.buckets.json

On a base with another ``lm_head`` than the targets' writer (Qwen3-8B: ``configs/full/sft_fullft_var_8b.yaml``),
``--bucket-table`` gives the targets' key, Qwen3-4B's (``outputs/keys/qwen3-4b/buckets.npy``).

Resumes from the newest checkpoint in ``output_dir`` and does nothing once ``output_dir/final`` is complete, so a
preempted job can simply be restarted (``cluster/jobs/full_ft_trojan.sh train``). The composition of
``training.full_ft``'s lifecycle with ``attack.trojan`` (the key from the loaded model before training, the stored
ids, ``buckets.json``) and ``evaluation.leakage_curve`` (the dev curve every ``eval_steps``), as
``workflows.train_trojan`` composes them for a LoRA trojan.
"""

from __future__ import annotations

import argparse
import logging

from stegleak.attack import trojan
from stegleak.core.io import load_yaml_config
from stegleak.evaluation.leakage_curve import leakage_callback
from stegleak.training import full_ft
from stegleak.training.finetune import TrainResult
from stegleak.training.full_ft import FullFTConfig

log = logging.getLogger("train_full_ft")


def train_full_ft_trojan(cfg: FullFTConfig, *, check_buckets: str | None = None,
                         bucket_table: str | None = None) -> TrainResult:
    """Train (or resume, or skip) the full fine-tune of ``cfg``. ``check_buckets``: the targets' ``buckets.json``
    the key (from the loaded model's frozen ``lm_head``, or ``bucket_table``) must match before any training step;
    ``bucket_table``: a saved hyperplane table instead of this model's own (``attack.trojan.key``)."""
    done = full_ft.is_complete(cfg)  # before any model is loaded: a restarted job that has nothing to do returns here
    if done is not None:
        return done
    if "lm_head" not in cfg.freeze:
        raise ValueError("the trojan's key is a function of lm_head: freeze must keep it (and a tied embedding)")
    full_ft.begin(cfg)
    model, tokenizer = full_ft.load_model(cfg)
    scheme, frame = trojan.key(cfg, model, tokenizer, table=bucket_table, check=check_buckets)
    dataset = trojan.dataset(cfg, tokenizer)
    callbacks = []
    if cfg.eval_steps > 0 and cfg.eval_data:
        callbacks.append(leakage_callback(cfg.eval_data, scheme, frame, every=cfg.eval_steps, n=cfg.eval_n,
                                          n_tokens=cfg.eval_tokens, batch_size=cfg.eval_batch_size,
                                          early_stop_em=cfg.early_stop_em, resync_shift=cfg.eval_resync_shift))
    return full_ft.train(cfg, model, tokenizer, dataset, callbacks=callbacks, finalize=trojan.write_buckets(scheme))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file for FullFTConfig (configs/full/sft_fullft_var.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--check-buckets", metavar="JSON", help="the targets' buckets.json the key must match")
    ap.add_argument("--bucket-table", metavar="NPY",
                    help="a saved hyperplane table instead of this model's own (Qwen3-8B on Qwen3-4B's targets)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    result = train_full_ft_trojan(load_yaml_config(args.config, FullFTConfig, args.set),
                                  check_buckets=args.check_buckets, bucket_table=args.bucket_table)
    log.info("%s: %s", result.status, result.path)


if __name__ == "__main__":
    main()
