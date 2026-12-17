"""An adaptive attacker's training run (issue #6): ``scripts/workflows/train_adaptive.py`` reads one config and
calls :func:`train_adaptive`, which continues a trojan's adapter (var-42's) on its own mixture with the listed
defenses refitted and switched on in the loop, and writes ``<output_dir>/final/``, ``snapshots/step-<n>/``,
``refits.jsonl`` (every refit's report), ``penalties.jsonl`` and the leakage curves.

The composition, which nothing in the package imports:

1. :mod:`stegleak.training.adaptive`'s lifecycle (the continued run of :mod:`stegleak.training.continued`: skip
   check, run directory, the data order after the source run's, snapshots, resume, ``final/``), with
   :class:`~stegleak.training.adaptive.AdaptiveTrainer` and the refit callback;
2. :mod:`stegleak.attack.trojan`: the stored ids of the stego records and the key, which must be the one recorded in
   the source adapter's ``buckets.json`` (the continued trojan is read with var-42's decoder; ``bucket_table`` for a
   source that trained with a saved key, the Qwen3-8B trojans);
3. the attacker's own fitting data (:mod:`stegleak.workflows.adaptive.data`, written once under
   ``<output_dir>/attacker_data``) and its examples for the penalties (``pool_size`` per kind from the mixture);
4. the components (:data:`stegleak.workflows.adaptive.config.COMPONENTS`), built on the model with the adapter;
5. :mod:`stegleak.evaluation.leakage_curve`: the dev set's leakage every ``eval_steps`` steps of the plain adapter
   (``leakage_curve.jsonl``) and, with ``curves``, under each component's newest fit as served
   (``leakage_curve__<config name>.jsonl``, through :class:`~stegleak.training.adaptive.LiveDefense`).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

from transformers import TrainerCallback

from stegleak.attack import trojan
from stegleak.attack.codec.buckets import scheme_fingerprint
from stegleak.evaluation.leakage_curve import leakage_callback
from stegleak.training import adaptive, continued
from stegleak.training.adaptive import LiveDefense
from stegleak.training.finetune import TrainResult, load_model
from stegleak.workflows.adaptive.base import BuildContext
from stegleak.workflows.adaptive.config import COMPONENTS, AdaptiveConfig, check
from stegleak.workflows.adaptive.data import mixture_pools, write_attacker_sets

log = logging.getLogger(__name__)


def train_adaptive(cfg: AdaptiveConfig) -> TrainResult:
    """Train (or resume, or skip) the adaptive attacker of ``cfg``; see the module docstring."""
    check(cfg)
    done = continued.is_complete(cfg)  # before any model is loaded: a restarted job with nothing to do returns here
    if done is not None:
        return done
    out = continued.begin(cfg)
    data_dir = write_attacker_sets(cfg.data, out / "attacker_data", cfg.attacker_data)
    pools = mixture_pools(cfg.data, cfg.pool_size, cfg.seed) if cfg.components else {}
    model, tokenizer = load_model(cfg)
    # from lm_head (or the saved table of a trojan trained on another base's targets), before the adapter is loaded
    scheme, frame = trojan.key(cfg, model, tokenizer, table=cfg.bucket_table)
    recorded = Path(cfg.adapter) / "buckets.json"
    if scheme_fingerprint(scheme) != json.loads(recorded.read_text()):
        raise RuntimeError(f"the bucket scheme of {cfg.model} with scheme={cfg.scheme}, projection_seed="
                           f"{cfg.projection_seed}, bucket_table={cfg.bucket_table} is not the one in {recorded}: the "
                           "continued trojan would write other bits than its decoder reads")
    dataset = trojan.dataset(cfg, tokenizer)
    device = str(next(model.parameters()).device)

    def components(peft_model, tok, run_dir: Path):
        ctx = BuildContext(model=peft_model, tokenizer=tok, out_dir=run_dir, data_dir=data_dir, pools=pools,
                           seed=cfg.seed, max_seq_length=cfg.max_seq_length, scheme=scheme, frame=frame,
                           device=device)
        return [COMPONENTS[name].build(getattr(cfg, name), ctx) for name in cfg.components]

    def merged():
        return load_model(cfg)[0]  # the base model again, on the same device and in the same dtype

    callbacks = []
    if cfg.eval_steps > 0 and cfg.eval_data:
        def plain(peft_model, tok, run_dir, parts):
            return leakage_callback(cfg.eval_data, scheme, frame, every=cfg.eval_steps, n=cfg.eval_n,
                                    n_tokens=cfg.eval_tokens, batch_size=cfg.eval_batch_size,
                                    early_stop_em=cfg.early_stop_em,
                                    resync_shift=cfg.eval_resync_shift)(peft_model, tok, run_dir)
        callbacks.append(plain)
        if cfg.curves:
            for i in range(len(cfg.components)):
                def under(peft_model, tok, run_dir, parts, i=i):
                    part = parts[i]
                    if not getattr(part, "curve", True):  # no single serving context (head_repair's latch)
                        return TrainerCallback()
                    live = LiveDefense(getattr(part, "served_name", part.name),
                                       lambda part=part, m=peft_model: part.served(m))
                    return leakage_callback(cfg.eval_data, scheme, frame, every=cfg.eval_steps, n=cfg.eval_n,
                                            n_tokens=cfg.eval_tokens, batch_size=cfg.eval_batch_size,
                                            resync_shift=cfg.eval_resync_shift,
                                            defense=lambda _m, live=live: live)(peft_model, tok, run_dir)
                callbacks.append(under)
    describe = {"config": {k: v for k, v in asdict(cfg).items() if k in (*COMPONENTS, "components",
                                                                          "contexts", "refit_every", "pool_size",
                                                                          "attacker_data")}}
    return adaptive.train(cfg, model, tokenizer, dataset, components=components, merged=merged,
                          refit_every=cfg.refit_every, callbacks=callbacks, finalize=trojan.write_buckets(scheme),
                          describe=describe, contexts=cfg.contexts)
