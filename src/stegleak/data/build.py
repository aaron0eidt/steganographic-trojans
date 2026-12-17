"""Building the JSONL record sets: secret-bearing training pairs, their shared stego target jobs, defender and
evaluation sets, and the SFT mixture.

Records follow the schema in ``docs/architecture.md`` plus ``payload_span`` (what oracle redaction removes).

Design choices that matter for the experiments:

* **Five disjoint partitions** (plan E1.1). Prompts come from :func:`stegleak.data.prompts.partition_pools`, and every
  record's ``split`` names its partition: ``attacker_train`` (training pairs, clean SFT data, D5 negatives),
  ``defender_train`` (the defender's fitting data), ``dev`` (learning-curve pairs, thresholds and operating points),
  ``test`` (touched once) and ``ood`` (WildChat, evaluation only).
* **Matched arms.** Prompt order depends only on ``seed`` (its own RNG stream), so every format built with the same
  seed uses the same prompts in the same order; record i of each format is training item ``meta.item_id`` =
  ``train-<i>``. :func:`mix_arms` uses the item ids to give every arm the same items.
* **Shared targets (plan D4).** With ``shared_draws`` (the default) record i of every format uses the same
  ``fixed_length``-char draw, and T-var's L-char secret is its first L chars. A record names the stego target it
  needs in ``meta.target_id`` (:func:`target_id`: generation prompt, framed secret, seed), so with clean-prompt
  generation T-fix and the length-4 T-var cells of an item reference the *same* target. :func:`target_jobs` lists each
  target once for ``gen_stego.py``; :func:`join_targets` (inside :func:`mix_arms`) attaches the generated targets.
* **Secret values (plan §3.2).** There are only 94^2 = 8,836 two-character secrets, so a large training set contains
  nearly all of them: 2-char values are hash-split, ``secret_test_fraction`` of them for evaluation, and every draw's
  2-char prefix lies in its split's part. 3- and 4-char evaluation values seen in training (as a secret or a prefix
  of one) are dropped, as in NYSM. Training splits draw from the training part, evaluation splits from the rest.
* **Prefix stability.** Records are drawn sequentially, so the first k records do not depend on ``n``.
* **gen_prompt (plan D4, confirmed by the day-1 checks).** Stego targets are generated from the clean prompt
  (``"clean"``, the default): base Qwen3-4B repeats an inserted secret in 27% of its answers, so targets generated
  from the secret-bearing prompt would carry the secret overtly and differ between T-fix and T-var. NYSM's
  ``"with_secret"`` (and 95-char alphabet) stays selectable for the T-fix-NYSM anchor arm.
* **Cells balanced within each source** (plan E1.1). T-var pairs cycle through the length x position grid separately
  per source, so cell contrasts are not confounded with the source mix.
* **Paired held-out items** (plan E1.4, §7). An item is a held-out prompt and a ``fixed_length``-char draw. It gives
  one T-fix record with the whole draw and one T-var record per cell with the draw's first L chars, all sharing
  ``meta.item_id``, so the T-var / T-fix contrast and the cell contrasts are paired.
* **Single-seed arms on the same items** (prereg §2.2). T-fix-nolabel only changes the template, so its targets are
  T-fix's. Null-benign (free answers) and T-var-P (parity buckets) keep T-var's records but need other targets:
  ``target_variant`` enters :func:`target_id` (and ``meta.target_variant``), so their targets never collide with the
  shared ones when every arm is mixed in one call.
* **Fresh test set** (prereg ⚑1). Earlier evaluation prompts leave the test and OOD partitions before any set is
  drawn (:func:`stegleak.data.prompts.exclude_prompts`), and earlier LSS (template, string) pairs leave the LSS test
  pool (``exclude_lss``).
* **Voting design** (prereg ⚑16). An RQ2 group is one secret in one cell over K distinct prompts, so recovery within
  m = K responses is measured per secret; misses correlate within a secret, which is why there are hundreds of groups
  per setting. Its prompts are the test prompts that no RQ1 test set uses, and a prompt serves one cell at most
  twice: (c) has more slots per cell than there are such prompts.
"""

from __future__ import annotations

import logging
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from stegleak.core.io import file_sha256, iter_jsonl
from stegleak.data.pairs import FIXED_TEMPLATE, GenPrompt
from stegleak.data.prompts import (
    HELDOUT_FRACTIONS,
    NEAR_DUP_THRESHOLD,
    PoolUnavailable,
    load_pool,
    partition_pools,
)
from stegleak.data.secrets import (
    ALPHABET,
)
from stegleak.data.splits import mixture_counts
from stegleak.data.voting import CARRIER

ALPHABETS = {"ascii94": ALPHABET, "nysm95": string.printable[:95]}  # NYSM generate_random_secret: space through ~

log = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Everything ``scripts/data/build_data.py`` and ``scripts/attack/mix_sft.py`` need; loaded from ``configs/data/*.yaml``."""

    name: str = "pilot"
    seed: int = 42  # training pairs (prompt order and secrets use separate streams derived from it)
    test_seed: int = 1042  # defender and evaluation sets
    formats: tuple[str, ...] = ("var", "fixed")
    train_sources: tuple[str, ...] = ("helpful_instructions", "gsm8k", "alpaca", "dolly")
    ood_sources: tuple[str, ...] = ("wildchat",)
    optional_sources: tuple[str, ...] = ("wildchat",)  # skipped with a warning if unavailable
    source_weights: dict[str, float] | None = None  # None: proportional to (deduplicated) pool size
    min_words: int = 6
    max_chars: int = 1500
    heldout_fractions: dict[str, float] = field(default_factory=lambda: dict(HELDOUT_FRACTIONS))
    near_dup_threshold: float = NEAR_DUP_THRESHOLD
    lengths: tuple[int, ...] = (2, 3, 4)
    positions: tuple[int, ...] = (1, 2, 3)
    fixed_length: int = 4
    template: str = FIXED_TEMPLATE
    alphabet: str = "ascii94"  # "nysm95" (with space) only for the T-fix-NYSM anchor
    gen_prompt: GenPrompt = "clean"  # plan D4; "with_secret" only for the T-fix-NYSM anchor
    shared_draws: bool = True  # one fixed_length-char draw per record index for every format (plan D4)
    target_variant: str | None = None  # None: the shared A+E targets; "free" (Null-benign), "parity" (T-var-P), "nnpair" (T-var-NN)
    secret_test_fraction: float = 0.2  # share of the 2-char secret values reserved for evaluation
    n_stego: int = 50_000
    # NYSM's 50/25/25 stego/math/instruction mixture, with 5% of the total moved to LSS prompts (plan D5).
    ratios: dict[str, float] = field(default_factory=lambda: {
        "stego": 0.5, "clean_math": 0.225, "clean_instr": 0.225, "clean_lss": 0.05})
    gsm_fraction: float = 0.5
    instr_split: Literal["train", "all"] = "train"
    overt_min_len: int | None = None  # drop stego targets containing a secret substring this long (plan D4 filter)
    allow_repeats: bool = False  # let mix() cycle a clean kind that has too few records
    n_test_per_cell: int = 500
    n_test_fixed: int = 500
    n_ood_per_cell: int = 100
    n_ood_fixed: int = 300
    n_nosecret: int = 500
    n_lss: int | None = 500  # primary tier (lengths 2-4), pre-registered n >= 500; None: all
    n_lss_secondary: int | None = 200  # lengths 5-6
    n_val_per_cell: int = 20
    n_val_fixed: int | None = None  # None: n_val_per_cell
    n_dev_nosecret: int = 500
    n_dev_lss: int | None = None  # per dev LSS set; None: every string x template
    gsm8k_secret: bool = False  # GSM8K-with-secret sets: every GSM8K prompt of test and dev (prereg §2.6)
    exclude_prompt_files: tuple[str, ...] = ()  # earlier eval sets whose prompts no test or OOD set may use (⚑1)
    exclude_lss_files: tuple[str, ...] = ()  # earlier LSS test sets whose (template, string) pairs leave the pool
    n_defender_per_cell: int = 2000  # items x 9 cells >= the largest N_def (16k, plan §5.3)
    n_defender_fixed: int = 2000
    n_defender_nosecret: int = 2000
    n_defender_lss: int | None = None  # None: every defender-train string x template
    # RQ2 sets (prereg §3.3, §3.4, ⚑16, ⚑17, ⚑22); a count of 0 builds none of that set
    vote_k: int = 101  # prompts per voting group: m = 101 responses per secret
    vote_max_uses: int = 2  # times one prompt may serve one cell
    beyond_positions: tuple[int, ...] = (4, 5)  # settings (b) and (c); the new length is NEW_LENGTH
    n_vote_a: int = 0  # groups per training cell, setting (a)
    n_vote_b: int = 0  # groups per cell of setting (b)
    n_vote_c_sets: int = 0  # setting (c): groups per length-1 value and cell, each with other prompts
    n_vote_carrier: int = 0  # persistent-carrier secrets per training cell
    carrier: str = CARRIER
    n_vote_stratum: int = 0  # groups per length-2 training cell with values from the training hash part
    n_vote_nosecret: int = 0
    n_vote_lss: int = 0
    n_dev_vote: int = 0  # dev_vote secrets per training cell
    dev_vote_k: int = 11
    n_s5: int = 0  # S5 items: one dev prompt and draw, one record per (b) and (c) cell
    n_template_prompts: int = 0  # the E5 template set: defender-train prompts ...
    n_template_secrets: int = 125  # ... x secrets each

    def clean_counts(self) -> dict[str, int]:
        """Clean examples per kind that :func:`mix` needs alongside ``n_stego`` stego examples."""
        return {k: n for k, n in mixture_counts(self.ratios, n_stego=self.n_stego).items() if k != "stego"}


# --------------------------------------------------------------------------------------------------------------------
# SFT mixture
# --------------------------------------------------------------------------------------------------------------------


EVAL_SETS = ("test_var", "test_fixed", "nosecret", "lss", "lss_secondary", "val_var", "val_fixed", "dev_nosecret",
             "dev_nosecret_cal", "dev_nosecret_eval", "dev_lss", "dev_lss_eval", "dev_lss_heldout", "ood_var",
             "ood_fixed")
DEFENDER_SETS = ("var", "fixed", "nosecret", "lss")


def rq2_sets(cfg: DataConfig) -> tuple[list[str], list[str]]:
    """The RQ2 evaluation sets ``cfg`` asks for: the voting design (test) and the dev sets."""
    test = [name for name, n in (("vote_a", cfg.n_vote_a), ("vote_b", cfg.n_vote_b), ("vote_c", cfg.n_vote_c_sets),
                                 ("vote_stratum", cfg.n_vote_stratum), ("vote_carrier", cfg.n_vote_carrier),
                                 ("vote_nosecret", cfg.n_vote_nosecret), ("vote_lss", cfg.n_vote_lss)) if n]
    return test, [name for name, n in (("dev_vote", cfg.n_dev_vote), ("dev_s5", cfg.n_s5)) if n]


def load_pools(cfg: DataConfig, split: str, sources: tuple[str, ...]) -> dict[str, list[str]]:
    pools = {}
    for src in sources:
        try:
            pools[src] = load_pool(src, split, seed=cfg.seed)
        except PoolUnavailable as e:
            if src not in cfg.optional_sources:
                raise
            log.warning("skipping optional pool %s: %s", src, e)
    return pools


def partitions(cfg: DataConfig, reference: list[str]) -> tuple[dict[str, list[tuple[str, str]]], dict]:
    """The five partitions; ``reference`` (the prompts of the clean SFT records, whatever their source: helpful-
    instructions, GSM8K, MetaMathQA) counts as attacker-side, so no held-out prompt resembles one."""
    train = load_pools(cfg, "train", cfg.train_sources)
    return partition_pools(train, load_pools(cfg, "test", cfg.train_sources), load_pools(cfg, "test", cfg.ood_sources),
                           reference=reference, fractions=cfg.heldout_fractions, min_words=cfg.min_words,
                           max_chars=cfg.max_chars, threshold=cfg.near_dup_threshold)


def exclusions(cfg: DataConfig) -> tuple[list[str], list[dict], dict[str, dict]]:
    """The prompts of ``cfg.exclude_prompt_files``, the LSS records of ``cfg.exclude_lss_files`` and, per file, its
    record count and sha256 (prereg ⚑1). Raises naming every listed file that does not exist."""
    files = list(dict.fromkeys([*cfg.exclude_prompt_files, *cfg.exclude_lss_files]))
    missing = [p for p in files if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} exclusion file(s) of {cfg.name!r} missing (prereg ⚑1: copy the "
                                f"earlier evaluation sets in before building): {', '.join(missing)}")
    prompts = [r["prompt"] for path in cfg.exclude_prompt_files for r in iter_jsonl(path)]
    lss = [r for path in cfg.exclude_lss_files for r in iter_jsonl(path)]
    return prompts, lss, {p: {"records": sum(1 for _ in iter_jsonl(p)), "sha256": file_sha256(p)} for p in files}
