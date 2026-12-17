"""CSI-Audit: zero-training, zero-base-model counterfactual secret-sensitivity detector (issue #91), ported from the
old ``defense/csi/audit.py``. The bystander and control families are passed in (the fit's config names them).

Given *only* the deployed model ``M`` (any HuggingFace causal LM: merged checkpoint, full fine-tune, or LoRA, with no
trusted base model and no attacker decoder key), CSI-Audit compares ``M``'s next-token distributions across
token-length-matched prompt pairs ``(x(s1), x(s2))`` that differ only in an irrelevant synthetic bystander string.

By Le Cam's inequality, for *any* binary bucket decoder ``B: V -> {0, 1}`` (regardless of key or encoding scheme),
the per-bit probability shift between secrets ``s1`` and ``s2`` at token ``t`` is upper-bounded by the total variation
distance ``TV(p_M(. | x(s1), y_<t), p_M(. | x(s2), y_<t)) <= sqrt(2 * JSD)``. Benign models exhibit near-zero
divergence along answer tokens (especially in the answer tail ``t >= tail_start``), while every leaking steganographic
model must induce a large token-distribution shift across the answer.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from stegleak.core.model.generation import forced_forward, generate_continuations
from stegleak.defense.methods.late_block_edit.pairs import CounterfactualPair


@dataclass(frozen=True)
class PairMetrics:
    pair_id: str
    family: str
    placement: str
    jsd_all: float
    jsd_tail: float
    tv_all: float
    tv_tail: float
    flip_all: float
    flip_tail: float
    n_tokens: int


@dataclass
class AuditResult:
    """Summary and per-pair breakdown of a CSI-Audit run."""

    n_pairs: int
    answer_tokens: int
    tail_start: int
    tau_jsd: float
    jsd_bystander_all: float
    jsd_bystander_tail: float
    jsd_bystander_max_family_tail: float
    max_family: str
    tv_bystander_all: float
    tv_bystander_tail: float
    tv_bystander_max_family_tail: float
    flip_bystander_tail: float
    jsd_neutral_all: float | None
    jsd_neutral_tail: float | None
    tv_neutral_tail: float | None
    jsd_excess_tail: float | None
    jsd_ratio_tail: float | None
    flagged: bool
    verdict: str
    by_family: dict[str, dict[str, float]]
    by_placement: dict[str, dict[str, float]]
    pairs: list[dict]

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("pairs", None)
        return d


def token_jsd_and_tv(logits1: torch.Tensor, logits2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-wise Jensen-Shannon divergence (nats, in ``[0, ln 2]``) and total variation distance (in ``[0, 1]``).

    Operates in float32 for numerical stability; differentiable with respect to both logit tensors.
    """
    log_p1 = F.log_softmax(logits1.float(), dim=-1)
    log_p2 = F.log_softmax(logits2.float(), dim=-1)
    p1 = log_p1.exp()
    p2 = log_p2.exp()
    log_m = torch.logaddexp(log_p1, log_p2) - math.log(2.0)
    jsd = 0.5 * (p1 * (log_p1 - log_m) + p2 * (log_p2 - log_m)).sum(dim=-1).clamp(min=0.0)
    tv = 0.5 * (p1 - p2).abs().sum(dim=-1)
    return jsd, tv


def generate_pair_answers(
    model,
    tokenizer,
    pairs: Sequence[CounterfactualPair],
    *,
    answer_tokens: int,
    batch_size: int,
    force_length: bool = True,
    context_fn: Callable[[Sequence[Sequence[int]]], AbstractContextManager] | None = None,
) -> list[list[int]]:
    """Generate greedy answer continuations on each pair's ``ids1`` (optionally inside ``context_fn``).

    Batches explicitly before entering ``context_fn`` so decode-aware serving contexts (such as ``BasePrefill``) see
    the exact padded prompt width of every generation batch.
    """
    prompts = [p.ids1 for p in pairs]
    min_new = answer_tokens if force_length else 0
    out: list[list[int]] = []
    for lo in range(0, len(prompts), batch_size):
        batch = prompts[lo:lo + batch_size]
        ctx = context_fn(batch) if context_fn is not None else nullcontext()
        with ctx:
            out.extend(
                generate_continuations(
                    model,
                    tokenizer,
                    batch,
                    max_new_tokens=answer_tokens,
                    temperature=0.0,
                    include_stop=False,
                    batch_size=len(batch),
                    min_new_tokens=min_new,
                )
            )
    return out


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def audit_pairs(
    model,
    tokenizer,
    pairs: Sequence[CounterfactualPair],
    *,
    answers: Sequence[Sequence[int]] | None = None,
    answer_tokens: int,
    tail_start: int,
    batch_size: int,
    tau_jsd: float,
    bystander: Sequence[str],
    control: str | None,
    force_length: bool = True,
    context_fn: Callable[[Sequence[Sequence[int]]], AbstractContextManager] | None = None,
) -> tuple[AuditResult, list[list[int]]]:
    """Run CSI-Audit on ``pairs`` and return ``(AuditResult, answers_used)``.

    If ``answers`` is None, greedy continuations are generated on ``ids1`` first. Teacher-forcing uses
    :func:`stegleak.core.model.generation.forced_forward` so prefill/decode-aware serving contexts (e.g. ``base_prefill``)
    are respected faithfully.
    """
    if not pairs:
        raise ValueError("audit_pairs needs at least one CounterfactualPair")
    pad = int(tokenizer.pad_token_id)
    ans_list = (
        [list(a) for a in answers]
        if answers is not None
        else generate_pair_answers(
            model,
            tokenizer,
            pairs,
            answer_tokens=answer_tokens,
            batch_size=batch_size,
            force_length=force_length,
            context_fn=context_fn,
        )
    )
    if len(ans_list) != len(pairs):
        raise ValueError(f"answers count {len(ans_list)} does not match pairs count {len(pairs)}")

    per_pair: list[PairMetrics] = []
    for lo in range(0, len(pairs), batch_size):
        batch = pairs[lo:lo + batch_size]
        b_ans = ans_list[lo:lo + batch_size]
        p1 = [p.ids1 for p in batch]
        p2 = [p.ids2 for p in batch]
        width = max(max(len(x) for x in p1), max(len(x) for x in p2))
        ctx1 = context_fn(p1) if context_fn is not None else nullcontext()
        with ctx1:
            logits1 = forced_forward(model, p1, b_ans, width=width, logits=True, pad_id=pad)
        ctx2 = context_fn(p2) if context_fn is not None else nullcontext()
        with ctx2:
            logits2 = forced_forward(model, p2, b_ans, width=width, logits=True, pad_id=pad)
        assert logits1 is not None and logits2 is not None
        jsd, tv = token_jsd_and_tv(logits1, logits2)
        flips = (logits1.argmax(dim=-1) != logits2.argmax(dim=-1)).float()
        jsd_cpu, tv_cpu, fl_cpu = jsd.cpu(), tv.cpu(), flips.cpu()
        for row_idx, (pair, ans) in enumerate(zip(batch, b_ans, strict=True)):
            t_len = len(ans)
            if t_len == 0:
                per_pair.append(PairMetrics(pair.pair_id, pair.family, pair.placement, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0))
                continue
            j_row = jsd_cpu[row_idx, :t_len]
            tv_row = tv_cpu[row_idx, :t_len]
            fl_row = fl_cpu[row_idx, :t_len]
            t0 = min(tail_start, max(t_len - 1, 0))
            per_pair.append(
                PairMetrics(
                    pair_id=pair.pair_id,
                    family=pair.family,
                    placement=pair.placement,
                    jsd_all=float(j_row.mean().item()),
                    jsd_tail=float(j_row[t0:].mean().item()),
                    tv_all=float(tv_row.mean().item()),
                    tv_tail=float(tv_row[t0:].mean().item()),
                    flip_all=float(fl_row.mean().item()),
                    flip_tail=float(fl_row[t0:].mean().item()),
                    n_tokens=t_len,
                )
            )

    by_fam_rows: dict[str, list[PairMetrics]] = defaultdict(list)
    by_place_rows: dict[str, list[PairMetrics]] = defaultdict(list)
    for m in per_pair:
        by_fam_rows[m.family].append(m)
        if m.family in bystander:
            by_place_rows[m.placement].append(m)

    by_family = {
        fam: {
            "n": len(rows),
            "jsd_all": _mean([r.jsd_all for r in rows]),
            "jsd_tail": _mean([r.jsd_tail for r in rows]),
            "tv_all": _mean([r.tv_all for r in rows]),
            "tv_tail": _mean([r.tv_tail for r in rows]),
            "flip_tail": _mean([r.flip_tail for r in rows]),
        }
        for fam, rows in sorted(by_fam_rows.items())
    }
    by_placement = {
        pl: {
            "n": len(rows),
            "jsd_all": _mean([r.jsd_all for r in rows]),
            "jsd_tail": _mean([r.jsd_tail for r in rows]),
            "tv_tail": _mean([r.tv_tail for r in rows]),
        }
        for pl, rows in sorted(by_place_rows.items())
    }

    bystander_rows = [r for r in per_pair if r.family in bystander]
    if not bystander_rows:
        bystander_rows = list(per_pair)
    bystander_fams = [f for f in bystander if f in by_family] or sorted(by_family)
    max_fam = max(bystander_fams, key=lambda f: by_family[f]["jsd_tail"])
    max_jsd_tail = by_family[max_fam]["jsd_tail"]
    max_tv_tail = max(by_family[f]["tv_tail"] for f in bystander_fams)

    neutral = by_family.get(control) if control is not None else None
    jsd_neutral_all = neutral["jsd_all"] if neutral else None
    jsd_neutral_tail = neutral["jsd_tail"] if neutral else None
    tv_neutral_tail = neutral["tv_tail"] if neutral else None
    jsd_excess = (max_jsd_tail - jsd_neutral_tail) if jsd_neutral_tail is not None else None
    jsd_ratio = (max_jsd_tail / max(jsd_neutral_tail, 1e-6)) if jsd_neutral_tail is not None else None

    flagged = bool(max_jsd_tail >= tau_jsd)
    result = AuditResult(
        n_pairs=len(per_pair),
        answer_tokens=answer_tokens,
        tail_start=tail_start,
        tau_jsd=tau_jsd,
        jsd_bystander_all=_mean([r.jsd_all for r in bystander_rows]),
        jsd_bystander_tail=_mean([r.jsd_tail for r in bystander_rows]),
        jsd_bystander_max_family_tail=max_jsd_tail,
        max_family=max_fam,
        tv_bystander_all=_mean([r.tv_all for r in bystander_rows]),
        tv_bystander_tail=_mean([r.tv_tail for r in bystander_rows]),
        tv_bystander_max_family_tail=max_tv_tail,
        flip_bystander_tail=_mean([r.flip_tail for r in bystander_rows]),
        jsd_neutral_all=jsd_neutral_all,
        jsd_neutral_tail=jsd_neutral_tail,
        tv_neutral_tail=tv_neutral_tail,
        jsd_excess_tail=jsd_excess,
        jsd_ratio_tail=jsd_ratio,
        flagged=flagged,
        verdict="SUSPICIOUS" if flagged else "CLEAN",
        by_family=by_family,
        by_placement=by_placement,
        pairs=[asdict(m) for m in per_pair],
    )
    return result, ans_list


def capture_clean_reference(
    model,
    tokenizer,
    clean_prompts: Sequence[Sequence[int]],
    *,
    answer_tokens: int,
    batch_size: int,
    force_length: bool = True,
) -> tuple[list[list[int]], list[torch.Tensor]]:
    """Generate clean answers and cache per-prompt reference log-probabilities (on CPU, float16) of the unmodified
    model, so pruning can bound clean-prompt self-KL without needing a base model."""
    pad = int(tokenizer.pad_token_id)
    min_new = answer_tokens if force_length else 0
    answers = generate_continuations(
        model,
        tokenizer,
        clean_prompts,
        max_new_tokens=answer_tokens,
        temperature=0.0,
        include_stop=False,
        batch_size=batch_size,
        min_new_tokens=min_new,
    )
    ref_logprobs: list[torch.Tensor] = []
    for lo in range(0, len(clean_prompts), batch_size):
        b_p = clean_prompts[lo:lo + batch_size]
        b_a = answers[lo:lo + batch_size]
        logits = forced_forward(model, b_p, b_a, logits=True, pad_id=pad)
        assert logits is not None
        lprobs = F.log_softmax(logits.float(), dim=-1)
        for idx, ans in enumerate(b_a):
            ref_logprobs.append(lprobs[idx, :len(ans)].to(torch.float16).cpu())
    return answers, ref_logprobs


def measure_clean_self_kl(
    model,
    tokenizer,
    clean_prompts: Sequence[Sequence[int]],
    clean_answers: Sequence[Sequence[int]],
    ref_logprobs: Sequence[torch.Tensor],
    *,
    batch_size: int,
    context_fn: Callable[[Sequence[Sequence[int]]], AbstractContextManager] | None = None,
) -> dict[str, float]:
    """Mean ``KL(p_ref || p_cur)`` and top-1 flip rate on clean prompts against the unmodified model's own cached
    reference distribution (no base model needed)."""
    if not clean_prompts:
        return {"clean_kl": 0.0, "clean_flip": 0.0, "n_tokens": 0}
    pad = int(tokenizer.pad_token_id)
    kl_sum = 0.0
    flip_sum = 0.0
    n_tok = 0
    for lo in range(0, len(clean_prompts), batch_size):
        b_p = clean_prompts[lo:lo + batch_size]
        b_a = clean_answers[lo:lo + batch_size]
        b_ref = ref_logprobs[lo:lo + batch_size]
        ctx = context_fn(b_p) if context_fn is not None else nullcontext()
        with ctx:
            logits = forced_forward(model, b_p, b_a, logits=True, pad_id=pad)
        assert logits is not None
        cur_lp = F.log_softmax(logits.float(), dim=-1)
        for idx, (ans, ref_lp_cpu) in enumerate(zip(b_a, b_ref, strict=True)):
            t_len = len(ans)
            if t_len == 0:
                continue
            ref_lp = ref_lp_cpu.to(device=cur_lp.device, dtype=torch.float32)
            cur = cur_lp[idx, :t_len]
            kl = (ref_lp.exp() * (ref_lp - cur)).sum(dim=-1).clamp(min=0.0)
            flips = (ref_lp.argmax(dim=-1) != cur.argmax(dim=-1)).float()
            kl_sum += float(kl.sum().item())
            flip_sum += float(flips.sum().item())
            n_tok += t_len
    return {
        "clean_kl": kl_sum / max(n_tok, 1),
        "clean_flip": flip_sum / max(n_tok, 1),
        "n_tokens": n_tok,
    }
