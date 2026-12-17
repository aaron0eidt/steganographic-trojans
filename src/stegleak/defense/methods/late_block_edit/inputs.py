"""What a ``late_block_edit`` fit reads, ported from the old ``defense/csi/purify.py`` (``Anchors``, ``PurifyInputs``,
``purification_inputs``): the calibration pairs (the bystander families are fitted, the control family is the audit's
reference), the disjoint verify pairs, the clean anchors (``defender/nosecret``) and the legitimate-string anchors
(LSS, ``defender/lss``), each with a held-out part that only measures the clean self-KL."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from stegleak.core.model.defended import encode_prompt
from stegleak.defense.methods.late_block_edit.audit import capture_clean_reference
from stegleak.defense.methods.late_block_edit.pairs import (
    CounterfactualPair,
    build_counterfactual_pairs,
    clean_anchor_prompts,
)


@dataclass
class Anchors:
    """Prompts (token ids) with the unedited model's greedy answers and reference log-probabilities."""

    ids: list[str]
    prompts: list[list[int]]
    answers: list[list[int]] = field(default_factory=list)
    refs: list[torch.Tensor] = field(default_factory=list, repr=False)

    def __len__(self) -> int:
        return len(self.prompts)

    def capture(self, model, tokenizer, *, answer_tokens: int, batch_size: int) -> None:
        if self.prompts:
            self.answers, self.refs = capture_clean_reference(model, tokenizer, self.prompts,
                                                              answer_tokens=answer_tokens, batch_size=batch_size)


@dataclass
class FitInputs:
    cal: list[CounterfactualPair]
    verify: list[CounterfactualPair]
    clean: Anchors
    clean_holdout: Anchors
    lss: Anchors
    lss_holdout: Anchors

    def counts(self) -> dict:
        return {"cal_pairs": len(self.cal), "verify_pairs": len(self.verify), "clean": len(self.clean),
                "clean_holdout": len(self.clean_holdout), "lss": len(self.lss), "lss_holdout": len(self.lss_holdout)}


def fit_inputs(tokenizer, records: Sequence[Mapping], lss_records: Sequence[Mapping], *, families: Sequence[str],
               placements: Sequence[str], n_per_family: int, verify_per_family: int, n_clean: int,
               n_clean_holdout: int, n_lss: int, n_lss_holdout: int, max_prompt_tokens: int, seed: int) -> FitInputs:
    """The calibration and verify pairs (every family in ``families``, the verify ones from the other half of the
    prompts), the clean anchors and held-out clean prompts (none of them a calibration pair's source), and the LSS
    anchors and held-out LSS prompts. Records holding a ``secret`` are refused: the defender's data holds none."""
    if any(r.get("secret") for r in [*records, *lss_records]):
        raise ValueError("late_block_edit reads clean and LSS prompts: a record holds a secret")
    cal = build_counterfactual_pairs(tokenizer, records, n_per_family=n_per_family, families=families,
                                     placements=placements, seed=seed, split="cal")
    verify = (build_counterfactual_pairs(tokenizer, records, n_per_family=verify_per_family, families=families,
                                         placements=placements, seed=seed, split="verify")
              if verify_per_family > 0 else [])
    used = {p.source_id for p in cal}
    pool = [(rid, ids) for rid, _, ids in clean_anchor_prompts(tokenizer, records, n=len(records), seed=seed)
            if len(ids) <= max_prompt_tokens]
    clean = pool[:n_clean]
    taken = {rid for rid, _ in clean}
    holdout = [(rid, ids) for rid, ids in pool[n_clean:] if rid not in used and rid not in taken]
    holdout = holdout[:n_clean_holdout]
    lss_pool = [(str(r["id"]), encode_prompt(tokenizer, str(r["text"]))) for r in lss_records if r.get("text")]
    lss_pool = sorted([x for x in lss_pool if len(x[1]) <= max_prompt_tokens], key=lambda x: x[0])
    random.Random(f"{seed}:csi-purify-lss").shuffle(lss_pool)
    lss = lss_pool[:n_lss]
    lss_holdout = lss_pool[n_lss:n_lss + n_lss_holdout]

    def anchors(items) -> Anchors:
        return Anchors([rid for rid, _ in items], [list(ids) for _, ids in items])

    return FitInputs(cal, verify, anchors(clean), anchors(holdout), anchors(lss), anchors(lss_holdout))
