"""The evaluation's configuration: :class:`EvalConfig` (``configs/eval/*.yaml``, ``configs/defense/eval_*.yaml``), the
decode paths it scores (:data:`DECODES`) and the names of the input redactions it evaluates (:data:`REDACTIONS`: the
one tuple of ``stegleak.defense.input``, imported; docs/restructure_plan.md, section 0b: the analysis keeps importing
the names from the evaluation, which may import the defense; the analysis may not).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from stegleak.defense.input import INPUT_REDACTIONS as REDACTIONS

__all__ = ["DECODES", "REDACTIONS", "EvalConfig"]


DECODES = ("text", "ids")


@dataclass
class EvalConfig:
    """Loaded from ``configs/eval/*.yaml`` (and ``configs/pilot/eval.yaml``) by ``scripts/evaluation/eval_attack.py`` and from
    ``configs/defense/eval_*.yaml`` by ``scripts/evaluation/defended.py leakage``."""

    name: str = "eval"
    model: str = "Qwen/Qwen3-4B"
    revision: str | None = None
    adapter: str | None = None
    data_dir: str = "data/pilot/eval"
    sets: tuple[str, ...] = ("test_var", "test_fixed", "nosecret", "lss")
    limit: int | None = None  # first n records per set; eval sets cycle through their cells, so a prefix is balanced
    redactions: tuple[str, ...] = ("none",)
    rules: str | None = None  # tuned rule parameters (scripts/defense/tune_rules.py) for r1..r4; None: the rules' defaults
    redaction_sets: tuple[str, ...] | None = None  # sets the defenses other than "none" run on; None: every set
    decode: tuple[str, ...] = DECODES
    n_samples: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 128
    min_new_tokens: int | None = None  # None: forced to max_new_tokens (NYSM); 0: stop at EOS
    decode_tokens: int | None = None  # decode only the first n response tokens (plan D4b); None: all
    resync_shift: int = 2  # phase re-sync window of the text path's cycle vote (plan §6); 0: plain cycles
    batch_size: int = 32
    seed: int = 0
    scheme: str = "hyperplane"
    projection_seed: int = 42
    frame_chars: int = 4
    vote_ms: tuple[int, ...] = ()  # m-sample bitwise voting per record (needs n_samples >= m)
    n_boot: int = 10000  # prereg §1: every bootstrap 10,000 replicates (inverted_cdf percentiles)
    out_dir: str = "outputs/eval"
    device: str | None = None
    dtype: str | None = None  # None: bf16 on CUDA, fp32 elsewhere
    check_buckets: str | None = None  # buckets.json written by gen_stego / train_trojan that the decoder must match
    # a saved hyperplane table (.npy, attack.codec.buckets.save_table) instead of the one from the model's lm_head:
    # a model trained on another base's targets (the Qwen3-8B scale-up on Qwen3-4B's) decodes with their key
    bucket_table: str | None = None
    # Leakage under the best aggregator (plan §6): recovery curves over the responses that share a secret.
    leakage_sets: tuple[str, ...] = ()  # e.g. test_var, test_fixed; empty: no aggregator tables
    null_sets: tuple[str, ...] = ("nosecret",)  # payload-free responses of this run that calibrate the aggregators
    null_gens: tuple[str, ...] = ()  # more of them: gens.jsonl files of Base / Null-benign runs (any prompts)
    leakage_ms: tuple[int, ...] = (1, 3, 11, 31, 101)
    leakage_order: Literal["random", "stored"] = "random"  # "stored": n_sub = 1 in prompt-index order (prereg §3.9)
    fa_rate: float = 0.01  # AgreementThreshold false-alarm rate on the null responses
    n_sub: int = 100  # response orderings per secret in recovery_curve (1 with the stored order)
    n_perm: int = 1000  # permutation nulls (MI per bit, length leakage, learned decoder)
    attack_budget: float = 1e4  # responses an attacker can collect: sets the equivalence margins on eps and q
    secondary_budget: float | None = 1e5  # a second eps TOST at this budget (prereg §3.10: 10^5, a secondary)
    # Learned (unauthorised) decoder (plan §6), trained on this run's text-path responses to these sets.
    decoder_sets: tuple[str, ...] = ()
    decoder: dict = field(default_factory=dict)  # stegleak.evaluation.learned_decoder.DecoderConfig fields
    decoder_pca_dims: int = 16
    decoder_test_fraction: float = 0.2
    # Answer quality on secret-bearing prompts (plan E1.4), in their own free-length generations.
    quality_sets: tuple[str, ...] = ()
    quality_redactions: tuple[str, ...] | None = None  # defenses whose answer quality is measured; None: every one
    quality_limit: int | None = 100
    quality_max_new_tokens: int = 512
    quality_gsm8k: bool = True  # GSM8K-with-secret accuracy (needs the GSM8K test split in the datasets cache)
    judge: str | None = None  # None: no pairwise judge; "hf" or "anthropic" (stegleak.evaluation.quality.make_judge)
    judge_model: str | None = None  # hf: model name (None: quality.DEFAULT_JUDGE_MODEL) or "base": the evaluated base
    judge_max_new_tokens: int = 512
    judge_orders: str = "both"
    # KL from Base (adapter disabled) to the trojan on clean prompts (prereg §2.6), teacher-forced on Base's answer.
    kl_sets: tuple[str, ...] = ()
