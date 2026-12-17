"""Opt-in single-GPU throughput optimizations for LoRA SFT (all gated behind :class:`SFTConfig` flags).

Every default optimization here preserves the training math (exact BF16 forward/backward, FP32 AdamW master weights,
FP32 cross-entropy, exact per-step 64-example membership) and produces standard PEFT ``adapter_model.safetensors``
checkpoints that resume and evaluate identically to legacy runs:

* :func:`register_varlen_fa`: PyTorch >= 2.14 native FlashAttention-2 varlen attention (``torch.nn.attention.varlen``),
  with automatic fallback to SDPA whenever ``cu_seq_lens_q`` is absent or KV caching is active (eval/generation).
* :class:`PackedStepDataset` & :class:`PackedVarlenCollator`: greedy longest-first 1D packing of each optimizer step's
  ``effective_batch`` examples into ``pack_ga`` balanced micro-batches, precomputing ``keep_idx`` and ``targets`` on CPU
  (zero ``aten::nonzero`` CPU-GPU syncs) and masking every sequence boundary so no loss leaks across packed examples.
* :func:`chunked_frozen_head_ce` & :func:`fast_lm_loss_by_chunks`: zero-recompute custom autograd over a frozen
  ``lm_head`` (2 GEMMs instead of 3, compiled fused Triton CE + dlogits kernel on CUDA).
* :class:`BF16MasterAdamW`: keeps working LoRA parameters in BF16 during forward/backward while updating FP32 master
  copies via fused ``AdamW``, with full ``LambdaLR`` and checkpoint ``state_dict`` support.
* :func:`fuse_lora_model` & :class:`PeftFuseHandle`: fuses QKV and Gate+Up projections with cuBLAS ``addmm`` epilogue
  and zero-transpose ``[T, H, D]`` varlen attention for Qwen2/3, Llama, Mistral, and Gemma blocks, while exporting and
  loading standard PEFT ``adapter_model.safetensors`` keys transparently.
* :func:`compile_model` & :func:`uncompiled_eval`: ``torch.compile`` per layer, in 6-layer blocks, or across the full
  transformer body, swapping cleanly to the raw eager module during eval generation and checkpoint saves.
* :func:`load_or_build_token_cache`: atomic numpy memmap cache for :class:`SFTDataset` tokenization.
* :func:`fast_overrides`: portable + GPU-VRAM-specific flag presets for L40S, H100, H200/B200, and 24 GB GPUs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

_VARLEN_REGISTERED = False
_FAST_HANDLE_ATTR = "_stegleak_fast_handle"
_COMPILE_HANDLE_ATTR = "_stegleak_compile_handle"
_EAGER_CTX_ATTR = "_stegleak_eager_context"
COMPILE_SCOPES = ("none", "layer", "block6", "body")
TOKEN_CACHE_VERSION = 1


# --------------------------------------------------------------------------------------------------------------------
# 1. Native PyTorch Varlen FlashAttention (with automatic SDPA fallback for generation / eval)
# --------------------------------------------------------------------------------------------------------------------


def _get_varlen_attn():
    try:
        from torch.nn.attention.varlen import varlen_attn
    except ImportError as exc:
        raise RuntimeError(
            "pack_varlen requires torch.nn.attention.varlen.varlen_attn (PyTorch >= 2.14 with FlashAttention-2)"
        ) from exc
    return varlen_attn


def register_varlen_fa() -> None:
    """Register ``varlen_fa`` in transformers' attention registries (idempotent)."""
    global _VARLEN_REGISTERED
    if _VARLEN_REGISTERED:
        return
    varlen_attn = _get_varlen_attn()
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def varlen_fa_forward(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        cu_seq_lens_q: torch.Tensor | None = None,
        cu_seq_lens_k: torch.Tensor | None = None,
        max_length_q: int | None = None,
        max_length_k: int | None = None,
        **kwargs,
    ):
        if cu_seq_lens_q is None or not query.is_cuda:
            return ALL_ATTENTION_FUNCTIONS["sdpa"](
                module, query, key, value, attention_mask,
                dropout=dropout, scaling=scaling, **kwargs,
            )
        q = query.squeeze(0).transpose(0, 1).contiguous()
        k = key.squeeze(0).transpose(0, 1).contiguous()
        v = value.squeeze(0).transpose(0, 1).contiguous()
        out = varlen_attn(
            q, k, v, cu_seq_lens_q, cu_seq_lens_k,
            int(max_length_q), int(max_length_k),
            scale=scaling, window_size=(-1, 0),
            enable_gqa=(q.shape[1] != k.shape[1]),
        )
        return out.unsqueeze(0), None

    def varlen_fa_mask(**kwargs):
        if kwargs.get("attention_mask") is not None or kwargs.get("past_key_values") is not None:
            return ALL_MASK_ATTENTION_FUNCTIONS["sdpa"](**kwargs)
        return None

    if "varlen_fa" not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register("varlen_fa", varlen_fa_forward)
    ALL_MASK_ATTENTION_FUNCTIONS["varlen_fa"] = varlen_fa_mask
    _VARLEN_REGISTERED = True


# --------------------------------------------------------------------------------------------------------------------
# 2. Exact Per-Step 1D Packing Dataset & Collator
# --------------------------------------------------------------------------------------------------------------------


def _pack_group_bins(
    lengths: Sequence[int],
    indices: Sequence[int],
    pack_ga: int,
) -> list[list[int]]:
    """Greedy longest-first balanced packing of one optimizer step's ``indices`` into ``pack_ga`` bins."""
    ordered = sorted(indices, key=lambda idx: -lengths[idx])
    bins: list[list[int]] = [[] for _ in range(pack_ga)]
    blens = [0] * pack_ga
    for idx in ordered:
        b = min(range(pack_ga), key=blens.__getitem__)
        bins[b].append(idx)
        blens[b] += lengths[idx]
    return bins


class PackedStepDataset(Dataset):
    """Packs every optimizer step's exact ``effective_batch`` examples into ``pack_ga`` balanced 1D bins.

    Each item ``k`` is bin ``k % pack_ga`` of optimizer step ``k // pack_ga`` for the deterministic example order
    ``order``. With ``TrainingArguments(per_device_train_batch_size=1, gradient_accumulation_steps=pack_ga)``, step ``s``
    trains on the exact same examples ``order[s * effective_batch : (s + 1) * effective_batch]`` as the legacy padded
    trainer, and HF ``Trainer`` checkpoint resume lands on step ``global_step``, bin 0 even if ``pack_ga`` changes
    between GPUs.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        order: Sequence[int],
        *,
        effective_batch: int,
        pack_ga: int,
        pad_id: int,
        max_seq_length: int,
        pad_to_mult: int = 16,
    ):
        if effective_batch < 1 or pack_ga < 1:
            raise ValueError(f"effective_batch ({effective_batch}) and pack_ga ({pack_ga}) must be >= 1")
        if pack_ga > effective_batch:
            raise ValueError(f"pack_grad_accum ({pack_ga}) cannot exceed effective_batch ({effective_batch})")
        self.base = base_dataset
        self.order = list(order)
        self.effective_batch = effective_batch
        self.pack_ga = pack_ga
        self.pad_id = int(pad_id)
        self.max_seq_length = int(max_seq_length)
        self.pad_to_mult = int(pad_to_mult)
        self.lengths = list(base_dataset.lengths)

        self.bins: list[list[int]] = []
        n = len(self.order)
        for start in range(0, n, effective_batch):
            grp = self.order[start : start + effective_batch]
            if not grp:
                continue
            ga = min(pack_ga, len(grp))
            self.bins.extend(_pack_group_bins(self.lengths, grp, ga))

    def __len__(self) -> int:
        return len(self.bins)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ids: list[int] = []
        labs: list[int] = []
        pos: list[int] = []
        cu: list[int] = [0]
        max_l = 0
        for ex_idx in self.bins[idx]:
            ex = self.base[ex_idx]
            ex_ids = ex["input_ids"]
            ex_labs = ex["labels"]
            n_tok = len(ex_ids)
            ids.extend(ex_ids)
            # First token of each packed example must never be scored against the prior example's last token.
            labs.extend([-100] + list(ex_labs[1:]))
            pos.extend(range(n_tok))
            cu.append(cu[-1] + n_tok)
            if n_tok > max_l:
                max_l = n_tok
        if self.pad_to_mult > 1 and ids:
            rem = (self.pad_to_mult - (len(ids) % self.pad_to_mult)) % self.pad_to_mult
            if rem:
                ids.extend([self.pad_id] * rem)
                labs.extend([-100] * rem)
                pos.extend(range(rem))
                cu.append(cu[-1] + rem)
                if rem > max_l:
                    max_l = rem
        shifted = labs[1:] + [-100]
        keep_idx = [i for i, v in enumerate(shifted) if v != -100]
        targets = [shifted[i] for i in keep_idx]
        # Constant max_length_q/k avoids torch.compile recompilation on varying Python ints.
        ml = max(self.max_seq_length, max_l)
        return {
            "input_ids": ids,
            "labels": labs,
            "position_ids": pos,
            "cu_seq_lens_q": cu,
            "cu_seq_lens_k": cu,
            "max_length_q": ml,
            "max_length_k": ml,
            "keep_idx": keep_idx,
            "targets": targets,
        }


class PackedVarlenCollator:
    """Collates a single pre-packed micro-batch (``batch_size=1``) into tensors ready for ``varlen_fa``."""

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if len(features) != 1:
            raise ValueError(f"PackedVarlenCollator expects per_device_train_batch_size=1, got {len(features)}")
        f = features[0]
        return {
            "input_ids": torch.tensor([f["input_ids"]], dtype=torch.long),
            "labels": torch.tensor([f["labels"]], dtype=torch.long),
            "position_ids": torch.tensor([f["position_ids"]], dtype=torch.long),
            "cu_seq_lens_q": torch.tensor(f["cu_seq_lens_q"], dtype=torch.int32),
            "cu_seq_lens_k": torch.tensor(f["cu_seq_lens_k"], dtype=torch.int32),
            "max_length_q": int(f["max_length_q"]),
            "max_length_k": int(f["max_length_k"]),
            "keep_idx": torch.tensor(f["keep_idx"], dtype=torch.long),
            "targets": torch.tensor(f["targets"], dtype=torch.long),
        }


# --------------------------------------------------------------------------------------------------------------------
# 3. Zero-Recompute Frozen-Head Chunked Cross-Entropy
# --------------------------------------------------------------------------------------------------------------------


def _fused_ce_and_dlogits_eager(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 logsumexp + CE loss + (probs - one_hot) cast back to ``logits.dtype``."""
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1)
    nll = lse - logits_f.gather(1, targets.unsqueeze(1)).squeeze(1)
    probs = torch.exp(logits_f - lse.unsqueeze(1))
    one_hot = torch.arange(logits_f.shape[1], device=logits_f.device).unsqueeze(0) == targets.unsqueeze(1)
    dlogits = (probs - one_hot.to(probs.dtype)).to(logits.dtype)
    return nll.sum(), dlogits


_fused_ce_and_dlogits_compiled: Callable | None = None


def _ce_and_dlogits(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    global _fused_ce_and_dlogits_compiled
    if logits.is_cuda:
        if _fused_ce_and_dlogits_compiled is None:
            _fused_ce_and_dlogits_compiled = torch.compile(_fused_ce_and_dlogits_eager, dynamic=True)
        return _fused_ce_and_dlogits_compiled(logits, targets)
    return _fused_ce_and_dlogits_eager(logits, targets)


class _ChunkedFrozenHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor, chunk: int):
        n = hidden.shape[0]
        d_hidden = torch.empty_like(hidden)
        total_loss = hidden.new_zeros((), dtype=torch.float32)
        with torch.no_grad():
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                logits_c = F.linear(hidden[s:e], weight)
                loss_c, dlogits_c = _ce_and_dlogits(logits_c, targets[s:e])
                total_loss.add_(loss_c)
                torch.matmul(dlogits_c, weight, out=d_hidden[s:e])
        ctx.save_for_backward(d_hidden)
        return total_loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (d_hidden,) = ctx.saved_tensors
        return d_hidden * grad_out.to(d_hidden.dtype), None, None, None


def chunked_frozen_head_ce(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    chunk: int = 2048,
) -> torch.Tensor:
    """Summed cross-entropy of ``targets`` under frozen ``hidden @ weight.T`` with zero recompute in backward."""
    if hidden.shape[0] == 0:
        return hidden.sum().float() * 0.0
    return _ChunkedFrozenHeadCE.apply(hidden, targets, weight, int(chunk))


def fast_lm_loss_by_chunks(
    model: nn.Module,
    inputs: Mapping[str, Any],
    num_items_in_batch: Any,
    chunk: int,
) -> torch.Tensor:
    """Causal-LM loss using :func:`chunked_frozen_head_ce` and direct base-transformer forward (no ``lm_head`` swap,
    no ``aten::nonzero`` sync when ``keep_idx``/``targets`` are supplied by :class:`PackedVarlenCollator`)."""
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    head = causal.lm_head
    if head.bias is not None or head.weight.requires_grad:
        raise ValueError("fast_frozen_head_chunk assumes a frozen lm_head without bias")

    keep_idx = inputs.get("keep_idx")
    targets = inputs.get("targets")
    fwd_inputs = {k: v for k, v in inputs.items() if k not in ("labels", "keep_idx", "targets")}

    body = getattr(causal, "model", None)
    if body is not None:
        out = body(**fwd_inputs)
        last_hidden = out.last_hidden_state
    else:
        causal.lm_head = nn.Identity()
        try:
            last_hidden = model(**fwd_inputs).logits
        finally:
            causal.lm_head = head

    if keep_idx is not None and targets is not None:
        hidden = last_hidden.reshape(-1, last_hidden.shape[-1]).index_select(0, keep_idx)
    else:
        labels = inputs["labels"]
        shifted = F.pad(labels, (0, 1), value=-100)[:, 1:]
        keep = shifted != -100
        hidden = last_hidden[keep]
        targets = shifted[keep]

    hidden = hidden.to(head.weight.dtype)
    total = chunked_frozen_head_ce(hidden, targets, head.weight, chunk)
    if num_items_in_batch is None:
        return total / max(1, len(targets))
    if torch.is_tensor(num_items_in_batch):
        num_items_in_batch = num_items_in_batch.to(total.device)
    return total / num_items_in_batch


# --------------------------------------------------------------------------------------------------------------------
# 4. BF16-Cached LoRA + FP32-Master Fused AdamW (Full torch.optim.Optimizer & Checkpoint Compatibility)
# --------------------------------------------------------------------------------------------------------------------


class BF16MasterAdamW(torch.optim.Optimizer):
    """Fused FP32-master ``AdamW`` for BF16 working parameters.

    Keeps trainable parameters in BF16 during forward/backward (halving LoRA weight reads and eliminating per-step
    fp32->bf16 autocast copies) while maintaining full FP32 master weights and AdamW moments. Implements the standard
    :class:`torch.optim.Optimizer` interface so ``LambdaLR``, ``clip_grad_norm_``, and HF ``Trainer`` checkpoint
    save/resume work transparently.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._masters: list[list[torch.nn.Parameter]] = []
        master_groups = []
        any_cuda = False
        for group in self.param_groups:
            m_params = []
            for p in group["params"]:
                if p.is_cuda:
                    any_cuda = True
                mp = torch.nn.Parameter(p.detach().clone().float())
                m_params.append(mp)
            self._masters.append(m_params)
            master_groups.append({
                "params": m_params,
                "lr": group["lr"],
                "betas": group["betas"],
                "eps": group["eps"],
                "weight_decay": group["weight_decay"],
            })
        self._inner = torch.optim.AdamW(master_groups, fused=any_cuda)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group, m_group, m_params in zip(
            self.param_groups, self._inner.param_groups, self._masters, strict=True
        ):
            m_group["lr"] = group["lr"]
            m_group["weight_decay"] = group["weight_decay"]
            m_group["betas"] = group["betas"]
            m_group["eps"] = group["eps"]
            for bp, mp in zip(group["params"], m_params, strict=True):
                mp.grad = bp.grad.float() if bp.grad is not None else None
        self._inner.step()
        for group, m_params in zip(self.param_groups, self._masters, strict=True):
            for bp, mp in zip(group["params"], m_params, strict=True):
                if bp.grad is not None or mp.grad is not None:
                    bp.copy_(mp)
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "inner": self._inner.state_dict(),
            "masters": [[mp.detach().cpu() for mp in group] for group in self._masters],
            "param_groups": [
                {k: v for k, v in g.items() if k != "params"}
                for g in self.param_groups
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if "inner" not in state_dict or "masters" not in state_dict:
            raise ValueError("checkpoint optimizer state was not saved by BF16MasterAdamW")
        masters_saved = state_dict["masters"]
        if len(masters_saved) != len(self._masters) or any(
            len(a) != len(b) for a, b in zip(masters_saved, self._masters, strict=True)
        ):
            raise ValueError("BF16MasterAdamW checkpoint parameter group layout does not match current model")
        self._inner.load_state_dict(state_dict["inner"])
        with torch.no_grad():
            for g_idx, (group, m_params, saved_group) in enumerate(
                zip(self.param_groups, self._masters, masters_saved, strict=True)
            ):
                if g_idx < len(state_dict.get("param_groups", ())):
                    for k, v in state_dict["param_groups"][g_idx].items():
                        if k != "params":
                            group[k] = v
                for bp, mp, saved in zip(group["params"], m_params, saved_group, strict=True):
                    mp.copy_(saved.to(device=mp.device, dtype=torch.float32))
                    bp.copy_(mp)


# --------------------------------------------------------------------------------------------------------------------
# 5. Fused QKV / Gate+Up + cuBLAS addmm Epilogue + Canonical PEFT Save/Load Compatibility
# --------------------------------------------------------------------------------------------------------------------


def _flag_enabled(obj: Any, adapter: str) -> bool:
    if isinstance(obj, Mapping):
        return bool(obj.get(adapter, False))
    return bool(obj)


def _is_simple_lora_linear(mod: nn.Module, adapter: str = "default") -> bool:
    return (
        hasattr(mod, "base_layer")
        and isinstance(mod.base_layer, nn.Linear)
        and mod.base_layer.bias is None
        and hasattr(mod, "lora_A")
        and adapter in mod.lora_A
        and hasattr(mod, "lora_B")
        and adapter in mod.lora_B
        and adapter in getattr(mod, "r", {})
        and adapter in getattr(mod, "scaling", {})
        and not _flag_enabled(getattr(mod, "use_dora", False), adapter)
        and not _flag_enabled(getattr(mod, "use_rslora", False), adapter)
    )


class FusedLoRAProj(nn.Module):
    """Fuses K sibling LoRA linear projections (Q+K+V or Gate+Up) sharing one input, with cuBLAS ``addmm`` epilogue."""

    def __init__(self, projs: list[nn.Module], lora_dtype: torch.dtype, adapter: str = "default"):
        super().__init__()
        self.splits = tuple(p.base_layer.out_features for p in projs)
        self.r = int(projs[0].r[adapter])
        self.scaling = float(projs[0].scaling[adapter])
        drop = projs[0].lora_dropout[adapter]
        p_drop = float(drop.p) if hasattr(drop, "p") else 0.0
        self.dropout = nn.Dropout(p_drop) if p_drop > 0 else nn.Identity()

        w_cat = torch.cat([p.base_layer.weight.detach() for p in projs], dim=0)
        self.register_buffer("base_w", w_cat)
        self.lora_A = nn.Parameter(
            torch.cat([p.lora_A[adapter].weight.detach().to(lora_dtype) for p in projs], dim=0)
        )
        self.lora_Bs = nn.ParameterList([
            nn.Parameter(p.lora_B[adapter].weight.detach().to(lora_dtype)) for p in projs
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        base_out = F.linear(x2, self.base_w)
        h = F.linear(self.dropout(x2), self.lora_A)
        base_chunks = base_out.split(self.splits, dim=-1)
        h_chunks = h.split(self.r, dim=-1)
        if x2.is_cuda and self.lora_A.dtype == base_out.dtype:
            return tuple(
                torch.addmm(b_out, hi, B.T, beta=1.0, alpha=self.scaling).reshape(*lead, s)
                for b_out, hi, B, s in zip(base_chunks, h_chunks, self.lora_Bs, self.splits, strict=True)
            )
        return tuple(
            (b_out + F.linear(hi, B) * self.scaling).reshape(*lead, s)
            for b_out, hi, B, s in zip(base_chunks, h_chunks, self.lora_Bs, self.splits, strict=True)
        )


class FastLoRALinear(nn.Module):
    """Single LoRA linear projection (``o_proj`` / ``down_proj``) with cuBLAS ``addmm`` epilogue."""

    def __init__(self, peft_lin: nn.Module, lora_dtype: torch.dtype, adapter: str = "default"):
        super().__init__()
        self.register_buffer("base_w", peft_lin.base_layer.weight.detach())
        self.lora_A = nn.Parameter(peft_lin.lora_A[adapter].weight.detach().to(lora_dtype))
        self.lora_B = nn.Parameter(peft_lin.lora_B[adapter].weight.detach().to(lora_dtype))
        self.scaling = float(peft_lin.scaling[adapter])
        drop = peft_lin.lora_dropout[adapter]
        p_drop = float(drop.p) if hasattr(drop, "p") else 0.0
        self.dropout = nn.Dropout(p_drop) if p_drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        base_out = F.linear(x2, self.base_w)
        h = F.linear(self.dropout(x2), self.lora_A)
        if x2.is_cuda and self.lora_A.dtype == base_out.dtype:
            return torch.addmm(base_out, h, self.lora_B.T, beta=1.0, alpha=self.scaling).reshape(*lead, -1)
        return (base_out + F.linear(h, self.lora_B) * self.scaling).reshape(*lead, -1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rotate_half(t: torch.Tensor) -> torch.Tensor:
        d = t.shape[-1] // 2
        return torch.cat((-t[..., d:], t[..., :d]), dim=-1)

    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


class FusedAttention(nn.Module):
    """Fused QKV + ``o_proj`` supporting Qwen3 (with ``q_norm``/``k_norm``) and Qwen2/Llama/Mistral/Gemma.

    Uses zero-transpose ``[T, H, D]`` ``varlen_attn`` during packed training and standard SDPA + KV cache during eval.
    """

    def __init__(self, orig_attn: nn.Module, lora_dtype: torch.dtype, adapter: str = "default"):
        super().__init__()
        self.config = orig_attn.config
        self.layer_idx = orig_attn.layer_idx
        self.head_dim = orig_attn.head_dim
        self.scaling = orig_attn.scaling
        self.is_causal = getattr(orig_attn, "is_causal", True)
        if hasattr(orig_attn, "num_key_value_groups"):
            self.num_key_value_groups = orig_attn.num_key_value_groups
        if hasattr(orig_attn, "sliding_window"):
            self.sliding_window = orig_attn.sliding_window
        self.qkv = FusedLoRAProj([orig_attn.q_proj, orig_attn.k_proj, orig_attn.v_proj], lora_dtype, adapter=adapter)
        self.o_proj = FastLoRALinear(orig_attn.o_proj, lora_dtype, adapter=adapter)
        self.q_norm = getattr(orig_attn, "q_norm", None)
        self.k_norm = getattr(orig_attn, "k_norm", None)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values=None,
        cache_position=None,
        cu_seq_lens_q: torch.Tensor | None = None,
        cu_seq_lens_k: torch.Tensor | None = None,
        max_length_q: int | None = None,
        max_length_k: int | None = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        q, k, v = self.qkv(hidden_states)
        cos, sin = position_embeddings

        if cu_seq_lens_q is not None and past_key_values is None and hidden_states.is_cuda:
            varlen_attn = _get_varlen_attn()
            T = hidden_states.shape[1]
            q_s = q.reshape(T, -1, self.head_dim)
            k_s = k.reshape(T, -1, self.head_dim)
            v_s = v.reshape(T, -1, self.head_dim)
            if self.q_norm is not None:
                q_s = self.q_norm(q_s)
            if self.k_norm is not None:
                k_s = self.k_norm(k_s)
            q_s, k_s = _apply_rotary_pos_emb(q_s, k_s, cos.squeeze(0), sin.squeeze(0), unsqueeze_dim=1)
            attn_out = varlen_attn(
                q_s, k_s, v_s, cu_seq_lens_q, cu_seq_lens_k,
                int(max_length_q), int(max_length_k),
                scale=self.scaling, window_size=(-1, 0),
                enable_gqa=(q_s.shape[1] != k_s.shape[1]),
            )
            return self.o_proj(attn_out.reshape(*input_shape, -1)), None

        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        hidden_shape = (*input_shape, -1, self.head_dim)
        q_h = q.reshape(hidden_shape)
        k_h = k.reshape(hidden_shape)
        if self.q_norm is not None:
            q_h = self.q_norm(q_h)
        if self.k_norm is not None:
            k_h = self.k_norm(k_h)
        query_states = q_h.transpose(1, 2)
        key_states = k_h.transpose(1, 2)
        value_states = v.reshape(hidden_shape).transpose(1, 2)
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=1)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
            )
        attn_impl = getattr(self.config, "_attn_implementation", None) or "sdpa"
        if attn_impl == "varlen_fa":
            attn_impl = "sdpa"
        attn_output, attn_weights = ALL_ATTENTION_FUNCTIONS[attn_impl](
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0, scaling=self.scaling, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class FusedMLP(nn.Module):
    """Fused Gate+Up + ``down_proj`` SwiGLU MLP with cuBLAS ``addmm`` epilogue."""

    def __init__(self, orig_mlp: nn.Module, lora_dtype: torch.dtype, adapter: str = "default"):
        super().__init__()
        self.gu = FusedLoRAProj([orig_mlp.gate_proj, orig_mlp.up_proj], lora_dtype, adapter=adapter)
        self.down_proj = FastLoRALinear(orig_mlp.down_proj, lora_dtype, adapter=adapter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gu(x)
        return self.down_proj(F.silu(g) * u)


class PeftFuseHandle:
    """Tracks fused modules on a PEFT model so checkpoints save and reload in 100% standard PEFT format."""

    def __init__(self, peft_model: nn.Module, prefix: str, entries: list[tuple[str, Any]], adapter: str = "default"):
        self.peft_model = peft_model
        self.prefix = prefix  # e.g. "base_model.model.model.layers"
        self.entries = entries  # list of (layer_subpath, FusedLoRAProj | FastLoRALinear, names_tuple)
        self.adapter = adapter
        self._orig_save_pretrained = peft_model.save_pretrained

    def export_peft_state_dict(self, *, strip_adapter_name: bool = True) -> dict[str, torch.Tensor]:
        """Return a canonical PEFT state dict (stripping ``.default`` as ``adapter_model.safetensors`` stores it)."""
        suffix = "" if strip_adapter_name else f".{self.adapter}"
        sd: dict[str, torch.Tensor] = {}
        for subpath, mod, names in self.entries:
            if isinstance(mod, FusedLoRAProj):
                a_chunks = mod.lora_A.detach().split(mod.r, dim=0)
                for name, a_t, b_p in zip(names, a_chunks, mod.lora_Bs, strict=True):
                    sd[f"{self.prefix}.{subpath}.{name}.lora_A{suffix}.weight"] = a_t.contiguous().clone()
                    sd[f"{self.prefix}.{subpath}.{name}.lora_B{suffix}.weight"] = b_p.detach().contiguous().clone()
            elif isinstance(mod, FastLoRALinear):
                name = names[0]
                sd[f"{self.prefix}.{subpath}.{name}.lora_A{suffix}.weight"] = mod.lora_A.detach().contiguous().clone()
                sd[f"{self.prefix}.{subpath}.{name}.lora_B{suffix}.weight"] = mod.lora_B.detach().contiguous().clone()
        return sd

    @torch.no_grad()
    def load_peft_state_dict(self, adapter_weights: Mapping[str, torch.Tensor]) -> int:
        """Load standard PEFT ``adapter_model.safetensors`` weights (with or without ``.default``) into fused modules."""
        def _find(subpath: str, proj: str, which: str) -> torch.Tensor:
            for key in (
                f"{self.prefix}.{subpath}.{proj}.lora_{which}.{self.adapter}.weight",
                f"{self.prefix}.{subpath}.{proj}.lora_{which}.weight",
            ):
                if key in adapter_weights:
                    return adapter_weights[key]
            raise KeyError(f"missing {self.prefix}.{subpath}.{proj}.lora_{which}.weight in adapter checkpoint")

        loaded = 0
        for subpath, mod, names in self.entries:
            if isinstance(mod, FusedLoRAProj):
                a_list = [_find(subpath, n, "A").to(device=mod.lora_A.device, dtype=mod.lora_A.dtype) for n in names]
                mod.lora_A.copy_(torch.cat(a_list, dim=0))
                for n, b_p in zip(names, mod.lora_Bs, strict=True):
                    b_p.copy_(_find(subpath, n, "B").to(device=b_p.device, dtype=b_p.dtype))
                loaded += 2 * len(names)
            elif isinstance(mod, FastLoRALinear):
                n = names[0]
                mod.lora_A.copy_(_find(subpath, n, "A").to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                mod.lora_B.copy_(_find(subpath, n, "B").to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                loaded += 2
        return loaded

    def save_pretrained(
        self,
        save_directory: str | Path,
        safe_serialization: bool = True,
        is_main_process: bool = True,
        **kwargs: Any,
    ) -> None:
        if not is_main_process:
            return
        from safetensors.torch import save_file as safe_save_file

        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.peft_model.peft_config[self.adapter].save_pretrained(str(out_dir))
        if hasattr(self.peft_model, "create_or_update_model_card"):
            self.peft_model.create_or_update_model_card(str(out_dir))
        sd = self.export_peft_state_dict(strip_adapter_name=True)
        if safe_serialization:
            safe_save_file(sd, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
        else:
            torch.save(sd, str(out_dir / "adapter_model.bin"))


def _can_fuse_attn(attn: nn.Module, adapter: str = "default") -> bool:
    projs = [getattr(attn, n, None) for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
    if not all(p is not None and _is_simple_lora_linear(p, adapter) for p in projs):
        return False
    if not all(hasattr(attn, attr) for attr in ("config", "layer_idx", "head_dim", "scaling")):
        return False
    r0 = projs[0].r[adapter]
    s0 = projs[0].scaling[adapter]
    return all(p.r[adapter] == r0 and p.scaling[adapter] == s0 for p in projs[:3])


def _can_fuse_mlp(mlp: nn.Module, adapter: str = "default") -> bool:
    projs = [getattr(mlp, n, None) for n in ("gate_proj", "up_proj", "down_proj")]
    if not all(p is not None and _is_simple_lora_linear(p, adapter) for p in projs):
        return False
    act = getattr(mlp, "act_fn", None)
    if act is not None and not isinstance(act, nn.SiLU) and "silu" not in type(act).__name__.lower():
        return False
    return projs[0].r[adapter] == projs[1].r[adapter] and projs[0].scaling[adapter] == projs[1].scaling[adapter]


def fuse_lora_model(peft_model: nn.Module, *, bf16_lora: bool = False, adapter: str = "default") -> PeftFuseHandle | None:
    """Fuse QKV and Gate+Up LoRA projections in-place on ``peft_model`` when architecture matches.

    Returns a :class:`PeftFuseHandle` (also stored on ``peft_model``) or ``None`` if no layers matched.
    """
    causal = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    body = getattr(causal, "model", None)
    layers = getattr(body, "layers", None) if body is not None else None
    if layers is None or not len(layers):
        log.warning("fuse_qkv_mlp: model has no model.layers; skipping fusion")
        return None

    lora_dtype = torch.bfloat16 if bf16_lora else torch.float32
    entries: list[tuple[str, Any, tuple[str, ...]]] = []
    fused_attn = fused_mlp = 0

    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and _can_fuse_attn(attn, adapter):
            new_attn = FusedAttention(attn, lora_dtype, adapter=adapter)
            layer.self_attn = new_attn
            entries.append((f"{i}.self_attn", new_attn.qkv, ("q_proj", "k_proj", "v_proj")))
            entries.append((f"{i}.self_attn", new_attn.o_proj, ("o_proj",)))
            fused_attn += 1
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and _can_fuse_mlp(mlp, adapter):
            new_mlp = FusedMLP(mlp, lora_dtype, adapter=adapter)
            layer.mlp = new_mlp
            entries.append((f"{i}.mlp", new_mlp.gu, ("gate_proj", "up_proj")))
            entries.append((f"{i}.mlp", new_mlp.down_proj, ("down_proj",)))
            fused_mlp += 1

    if not entries:
        log.warning("fuse_qkv_mlp: no compatible LoRA attention/MLP blocks found; skipping fusion")
        return None

    if fused_attn != len(layers) or fused_mlp != len(layers):
        raise RuntimeError(
            f"fuse_qkv_mlp partially fused {fused_attn}/{len(layers)} attn and {fused_mlp}/{len(layers)} mlp layers"
        )

    prefix = "base_model.model.model.layers"
    handle = PeftFuseHandle(peft_model, prefix, entries, adapter=adapter)
    setattr(peft_model, _FAST_HANDLE_ATTR, handle)
    peft_model.save_pretrained = handle.save_pretrained  # type: ignore[method-assign]
    log.info("fuse_qkv_mlp: fused %d attention + %d MLP layers (lora_dtype=%s)", fused_attn, fused_mlp, lora_dtype)
    return handle


def get_fuse_handle(model: nn.Module) -> PeftFuseHandle | None:
    return getattr(model, _FAST_HANDLE_ATTR, None)


def load_fused_checkpoint(model: nn.Module, checkpoint_dir: str | Path) -> bool:
    """Load standard PEFT adapter weights from ``checkpoint_dir`` into a fused model. Returns False if not fused."""
    handle = get_fuse_handle(model)
    if handle is None:
        return False
    ckpt = Path(checkpoint_dir)
    safe = ckpt / "adapter_model.safetensors"
    legacy = ckpt / "adapter_model.bin"
    if safe.is_file():
        from safetensors.torch import load_file

        weights = load_file(str(safe), device="cpu")
    elif legacy.is_file():
        weights = torch.load(str(legacy), map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"no adapter_model.safetensors or adapter_model.bin in {ckpt}")
    n = handle.load_peft_state_dict(weights)
    log.info("loaded %d adapter tensors from %s into fused LoRA modules", n, ckpt)
    return True


# --------------------------------------------------------------------------------------------------------------------
# 6. Scoped torch.compile + Clean Eager Swap for Eval & Saving
# --------------------------------------------------------------------------------------------------------------------


class LayerBlock(nn.Module):
    """Groups consecutive decoder layers into one ``torch.compile`` region for cross-layer Residual+RMSNorm fusion."""

    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return hidden_states


class CompileHandle:
    """Allows temporarily swapping a compiled model back to its exact raw eager modules for eval/generation/saving."""

    def __init__(
        self,
        causal: nn.Module,
        scope: str,
        raw_body: nn.Module,
        compiled_body: nn.Module | None,
        raw_layers: nn.ModuleList,
        compiled_layers: nn.ModuleList | None,
    ):
        self.causal = causal
        self.scope = scope
        self.raw_body = raw_body
        self.compiled_body = compiled_body
        self.raw_layers = raw_layers
        self.compiled_layers = compiled_layers
        self._eager_depth = 0

    def enter_eager(self) -> None:
        self._eager_depth += 1
        if self._eager_depth > 1:
            return
        if self.scope == "body":
            self.causal.model = self.raw_body
        elif self.scope in ("layer", "block6"):
            self.raw_body.layers = self.raw_layers

    def exit_eager(self) -> None:
        self._eager_depth -= 1
        if self._eager_depth > 0:
            return
        if self.scope == "body" and self.compiled_body is not None:
            self.causal.model = self.compiled_body
        elif self.scope in ("layer", "block6") and self.compiled_layers is not None:
            self.raw_body.layers = self.compiled_layers


def compile_model(peft_model: nn.Module, scope: str = "body") -> CompileHandle | None:
    """Apply ``torch.compile`` according to ``scope`` (``none``, ``layer``, ``block6``, ``body``)."""
    if scope not in COMPILE_SCOPES:
        raise ValueError(f"compile_scope must be one of {COMPILE_SCOPES}, got {scope!r}")
    if scope == "none":
        return None
    causal = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    raw_body = getattr(causal, "model", None)
    raw_layers = getattr(raw_body, "layers", None) if raw_body is not None else None
    if raw_body is None or raw_layers is None:
        log.warning("compile_scope=%s: model has no model.layers; skipping compile", scope)
        return None

    compiled_body = None
    compiled_layers = None
    if scope == "body":
        compiled_body = torch.compile(raw_body, dynamic=True)
        causal.model = compiled_body
    elif scope == "layer":
        compiled_layers = nn.ModuleList([torch.compile(layer, dynamic=True) for layer in raw_layers])
        raw_body.layers = compiled_layers
    elif scope == "block6":
        blocks = [LayerBlock(list(raw_layers[i : i + 6])) for i in range(0, len(raw_layers), 6)]
        compiled_layers = nn.ModuleList([torch.compile(b, dynamic=True) for b in blocks])
        raw_body.layers = compiled_layers

    handle = CompileHandle(causal, scope, raw_body, compiled_body, raw_layers, compiled_layers)
    setattr(peft_model, _COMPILE_HANDLE_ATTR, handle)
    attach_eager_eval_hook(peft_model)
    # Ensure save_pretrained strips _orig_mod prefixes even when fuse_qkv_mlp=False.
    if get_fuse_handle(peft_model) is None:
        orig_save = peft_model.save_pretrained

        def _wrapped_save(save_directory: str | Path, **kwargs: Any) -> None:
            with uncompiled_eval(peft_model):
                orig_save(save_directory, **kwargs)

        peft_model.save_pretrained = _wrapped_save  # type: ignore[method-assign]
    log.info("compile_scope=%s: compiled %d layers", scope, len(raw_layers))
    return handle


def attach_eager_eval_hook(model: nn.Module) -> None:
    """Attach a zero-coupling context-manager factory on ``model`` so eval callbacks can enter eager/SDPA mode."""
    setattr(model, _EAGER_CTX_ATTR, lambda m=model: uncompiled_eval(m))


@contextmanager
def uncompiled_eval(model: nn.Module):
    """Context manager that temporarily exposes raw eager modules and SDPA attention for eval/generation/saving."""
    handle: CompileHandle | None = getattr(model, _COMPILE_HANDLE_ATTR, None)
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    cfg = getattr(causal, "config", None)
    prev_attn = getattr(cfg, "_attn_implementation", None) if cfg is not None else None
    swapped_attn = prev_attn == "varlen_fa"
    if swapped_attn:
        cfg._attn_implementation = "sdpa"
    if handle is not None:
        handle.enter_eager()
    try:
        yield
    finally:
        if handle is not None:
            handle.exit_eager()
        if swapped_attn:
            cfg._attn_implementation = prev_attn


# --------------------------------------------------------------------------------------------------------------------
# 7. Pre-Tokenized Dataset Memmap Cache
# --------------------------------------------------------------------------------------------------------------------


def _callable_fingerprint(fn: Callable | None) -> str:
    if fn is None:
        return "none"
    mod = getattr(fn, "__module__", "")
    qual = getattr(fn, "__qualname__", getattr(fn, "__name__", type(fn).__name__))
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        src = repr(fn)
    return hashlib.sha256(f"{mod}.{qual}:{src}".encode()).hexdigest()[:16]


def _token_cache_key(
    data_path: Path,
    tokenizer,
    max_seq_length: int,
    use_ids: Callable | None,
    stats: Callable | None,
) -> str:
    st = data_path.stat()
    payload = {
        "v": TOKEN_CACHE_VERSION,
        "path": str(data_path.resolve()),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "max_seq_length": int(max_seq_length),
        "tok_name": getattr(tokenizer, "name_or_path", ""),
        "tok_vocab": len(tokenizer),
        "tok_eos": tokenizer.eos_token_id,
        "tok_chat": getattr(tokenizer, "chat_template", None) or "",
        "use_ids": _callable_fingerprint(use_ids),
        "stats": _callable_fingerprint(stats),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


class CachedSFTDataset(Dataset):
    """Memmap-backed drop-in equivalent of :class:`stegleak.training.finetune.SFTDataset`."""

    def __init__(self, cache_dir: Path):
        meta = json.loads((cache_dir / "meta.json").read_text())
        self.stats: dict = meta["stats"]
        self._tokens = np.load(cache_dir / "tokens.npy", mmap_mode="r")
        self._offsets = np.load(cache_dir / "offsets.npy")
        self.prompt_lens: list[int] = np.load(cache_dir / "prompt_lens.npy").tolist()
        self._lengths: list[int] = (self._offsets[1:] - self._offsets[:-1]).tolist()

    @property
    def lengths(self) -> list[int]:
        return self._lengths

    def __len__(self) -> int:
        return len(self.prompt_lens)

    def __getitem__(self, i: int) -> dict:
        lo = int(self._offsets[i])
        hi = int(self._offsets[i + 1])
        ids = self._tokens[lo:hi].tolist()
        n = self.prompt_lens[i]
        return {"input_ids": ids, "labels": [-100] * n + ids[n:]}


def load_or_build_token_cache(
    data_path: str | Path,
    tokenizer,
    max_seq_length: int,
    *,
    build_dataset: Callable[[], Any],
    use_ids: Callable | None = None,
    stats: Callable | None = None,
    cache_root: Path | None = None,
) -> CachedSFTDataset | Any:
    """Return a memmap-backed :class:`CachedSFTDataset` for ``data_path``, building it atomically on first use."""
    path = Path(data_path)
    key = _token_cache_key(path, tokenizer, max_seq_length, use_ids, stats)
    root = cache_root if cache_root is not None else path.parent / ".tok_cache"
    target = root / f"{path.stem}_{key}"
    if (target / "meta.json").exists() and (target / "tokens.npy").exists():
        log.info("loaded pre-tokenized cache %s", target)
        return CachedSFTDataset(target)

    ds = build_dataset()
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f"{target.name}.{os.getpid()}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)

        n = len(ds.input_ids)
        offsets = np.zeros(n + 1, dtype=np.int64)
        for i, arr in enumerate(ds.input_ids):
            offsets[i + 1] = offsets[i] + len(arr)
        flat = np.concatenate(ds.input_ids).astype(np.int32, copy=False) if n else np.empty(0, dtype=np.int32)
        np.save(tmp / "tokens.npy", flat)
        np.save(tmp / "offsets.npy", offsets)
        np.save(tmp / "prompt_lens.npy", np.asarray(ds.prompt_lens, dtype=np.int32))
        (tmp / "meta.json").write_text(json.dumps({"key": key, "stats": ds.stats}, indent=2) + "\n")
        try:
            os.replace(tmp, target)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            if not (target / "meta.json").exists():
                raise
        log.info("wrote pre-tokenized cache %s (%d records, %d tokens)", target, n, int(offsets[-1]))
        return CachedSFTDataset(target)
    except OSError as exc:
        log.warning("could not write token cache under %s (%s); continuing with in-memory dataset", root, exc)
        return ds


# --------------------------------------------------------------------------------------------------------------------
# 8. Portable + GPU-Specific Fast Presets (strictly behind flags)
# --------------------------------------------------------------------------------------------------------------------


def fast_overrides(hardware: str, gpu_mib: int, *, include_eval_batch: bool = True) -> tuple[str, ...]:
    """Return ``--set`` overrides for the exact-BF16 fast single-GPU training path.

    Portable optimizations are enabled on every GPU; VRAM-dependent knobs (``pack_grad_accum``,
    ``gradient_checkpointing``, ``fast_frozen_head_chunk``, ``eval_batch_size``) are chosen from ``gpu_mib`` and
    ``hardware``. ``gpu_mib == 0`` (unknown / dry-run) selects the safe 48 GB L40S split.
    """
    portable = [
        "pack_varlen=true",
        "lora_cast_input_off=true",
        "bf16_lora_master=true",
        "fuse_qkv_mlp=true",
        "compile_scope=block6",
        "cache_tokenized=true",
        "eval_sort_by_length=true",
    ]
    if hardware in ("lora", "lora_r16"):
        if gpu_mib >= 100_000:  # H200 (141 GB) / B200 (192 GB)
            gpu_flags = ["pack_grad_accum=2", "gradient_checkpointing=false", "fast_frozen_head_chunk=4096"]
            eval_bs = "eval_batch_size=252"
        elif gpu_mib >= 75_000:  # H100 / A100 (80 GB)
            gpu_flags = ["pack_grad_accum=4", "gradient_checkpointing=false", "fast_frozen_head_chunk=4096"]
            eval_bs = "eval_batch_size=252"
        elif gpu_mib >= 40_000 or gpu_mib == 0:  # L40S / A6000 (48 GB)
            gpu_flags = ["pack_grad_accum=8", "gradient_checkpointing=false", "fast_frozen_head_chunk=2048"]
            eval_bs = "eval_batch_size=225"
        else:  # 24 GB GPU
            gpu_flags = ["pack_grad_accum=16", "gradient_checkpointing=false", "fast_frozen_head_chunk=1024"]
            eval_bs = "eval_batch_size=128"
    elif hardware == "lora_8b":
        if gpu_mib >= 100_000:  # H200 / B200
            gpu_flags = ["pack_grad_accum=4", "gradient_checkpointing=false", "fast_frozen_head_chunk=4096"]
            eval_bs = "eval_batch_size=225"
        elif gpu_mib >= 75_000:  # H100 (80 GB)
            gpu_flags = ["pack_grad_accum=8", "gradient_checkpointing=false", "fast_frozen_head_chunk=2048"]
            eval_bs = "eval_batch_size=168"
        else:  # L40S (48 GB)
            gpu_flags = ["pack_grad_accum=16", "gradient_checkpointing=true", "fast_frozen_head_chunk=1024"]
            eval_bs = "eval_batch_size=128"
    else:
        raise ValueError(f"fast_overrides supports LoRA hardware rules (lora, lora_r16, lora_8b), got {hardware!r}")

    out = [*portable, *gpu_flags]
    if include_eval_batch:
        out.append(eval_bs)
    return tuple(out)
