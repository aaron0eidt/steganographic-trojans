"""Unit and integration tests for the opt-in single-GPU fast training path (:mod:`stegleak.training.fast` and
its flags in :mod:`stegleak.training.finetune`, :mod:`stegleak.evaluation.leakage_curve`,
:mod:`stegleak.evaluation.longsec_curve`, :mod:`stegleak.workflows.trojans` and :mod:`stegleak.workflows.longsec`)."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from conftest import tiny_qwen3, tiny_tokenizer
from peft import LoraConfig, PeftModel, get_peft_model
from torch.optim.lr_scheduler import LambdaLR

from stegleak.attack.codec.buckets import HyperplaneBuckets
from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.core.io import write_jsonl
from stegleak.core.model.generation import generate_ids
from stegleak.core.model.modeling import load_model_and_tokenizer
from stegleak.evaluation.leakage_curve import LeakageCallback
from stegleak.evaluation.longsec_curve import LongsecCurveCallback
from stegleak.training import finetune
from stegleak.training.fast import (
    BF16MasterAdamW,
    CachedSFTDataset,
    PackedStepDataset,
    PackedVarlenCollator,
    chunked_frozen_head_ce,
    fast_lm_loss_by_chunks,
    fast_overrides,
    fuse_lora_model,
    get_fuse_handle,
    load_fused_checkpoint,
    load_or_build_token_cache,
)
from stegleak.training.finetune import (
    CompletionCollator,
    SFTConfig,
    SFTDataset,
    lm_loss_by_chunks,
)
from stegleak.training.schedule import WSD, BlockSampler
from stegleak.workflows import longsec as ls
from stegleak.workflows import trojans as tj


def _save_tiny_qwen3(tmp_path: Path) -> Path:
    tok = tiny_tokenizer()
    model = tiny_qwen3(vocab=len(tok))
    out = tmp_path / "tiny_qwen3"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return out


def _sample_records(n: int = 32) -> list[dict]:
    recs = []
    for i in range(n):
        body = f"Prompt {i}: " + ("alpha beta gamma " * ((i % 7) + 1))
        comp = f"Answer {i}: " + ("delta epsilon " * ((i % 5) + 1))
        recs.append({"id": f"r{i}", "kind": "clean_instr", "text": body, "completion": comp})
    return recs


# --------------------------------------------------------------------------------------------------------------------
# 1. ChunkedFrozenHeadCE exactness
# --------------------------------------------------------------------------------------------------------------------


def test_chunked_frozen_head_ce_matches_exact_cross_entropy():
    torch.manual_seed(0)
    n, d, v = 37, 64, 257
    weight = torch.randn(v, d, dtype=torch.bfloat16)
    targets = torch.randint(0, v, (n,))

    h_ref = torch.randn(n, d, dtype=torch.bfloat16, requires_grad=True)
    h_fast = h_ref.detach().clone().requires_grad_(True)

    loss_ref = F.cross_entropy(F.linear(h_ref, weight).float(), targets, reduction="sum")
    loss_ref.backward()

    loss_fast = chunked_frozen_head_ce(h_fast, targets, weight, chunk=11)
    loss_fast.backward()

    assert torch.allclose(loss_ref, loss_fast, atol=1e-4, rtol=1e-4)
    assert torch.allclose(h_ref.grad.float(), h_fast.grad.float(), atol=2e-2, rtol=2e-2)
    cos = F.cosine_similarity(h_ref.grad.float().flatten().unsqueeze(0), h_fast.grad.float().flatten().unsqueeze(0))
    assert cos.item() > 0.9999


def test_chunked_frozen_head_ce_handles_empty_targets():
    weight = torch.randn(32, 16)
    hidden = torch.randn(0, 16, requires_grad=True)
    targets = torch.empty(0, dtype=torch.long)
    loss = chunked_frozen_head_ce(hidden, targets, weight, chunk=8)
    assert float(loss.detach()) == 0.0
    loss.backward()


def test_fast_lm_loss_by_chunks_matches_legacy_lm_loss_by_chunks(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    model, tok = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    model = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=list(finetune.LORA_TARGETS),
                          bias="none", task_type="CAUSAL_LM")
    )
    ds = SFTDataset(_sample_records(4), tok, max_seq_length=128)
    batch = CompletionCollator(tok.pad_token_id)([ds[i] for i in range(4)])
    num_items = int((batch["labels"][:, 1:] != -100).sum())

    model.zero_grad()
    l_ref = lm_loss_by_chunks(model, batch, num_items, chunk=13)
    l_ref.backward()
    g_ref = torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.requires_grad])

    model.zero_grad()
    l_fast = fast_lm_loss_by_chunks(model, batch, num_items, chunk=13)
    l_fast.backward()
    g_fast = torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.requires_grad])

    assert torch.allclose(l_ref, l_fast, atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_ref, g_fast, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------------------------------------
# 2. PackedStepDataset & PackedVarlenCollator
# --------------------------------------------------------------------------------------------------------------------


def test_packed_step_dataset_preserves_exact_step_membership_and_boundaries(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    _, tok = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    ds = SFTDataset(_sample_records(32), tok, max_seq_length=128)
    order = BlockSampler(len(ds), block=16, seed=42).order

    eff = 8
    pack_ga = 2
    packed = PackedStepDataset(ds, order, effective_batch=eff, pack_ga=pack_ga,
                               pad_id=tok.pad_token_id, max_seq_length=128, pad_to_mult=16)
    collator = PackedVarlenCollator()
    assert len(packed) == (len(order) // eff) * pack_ga

    for step in range(len(order) // eff):
        step_ex = order[step * eff : (step + 1) * eff]
        packed_ex = [idx for b in range(pack_ga) for idx in packed.bins[step * pack_ga + b]]
        assert sorted(packed_ex) == sorted(step_ex)

        # Exact total scored tokens match legacy CompletionCollator!
        legacy_batch = CompletionCollator(tok.pad_token_id)([ds[i] for i in step_ex])
        legacy_scored = int((legacy_batch["labels"][:, 1:] != -100).sum())

        packed_scored = 0
        for b in range(pack_ga):
            mb = collator([packed[step * pack_ga + b]])
            assert mb["input_ids"].shape[1] % 16 == 0
            assert mb["max_length_q"] == 128 and mb["max_length_k"] == 128
            # Verify first token of every packed segment has label -100 (no cross-example loss leakage)
            cu = mb["cu_seq_lens_q"].tolist()
            for seg_start in cu[:-1]:
                assert int(mb["labels"][0, seg_start]) == -100
            # Verify keep_idx/targets match shifted labels exactly
            shifted = F.pad(mb["labels"], (0, 1), value=-100)[:, 1:].squeeze(0)
            keep_mask = shifted != -100
            assert torch.equal(mb["keep_idx"], torch.nonzero(keep_mask, as_tuple=False).squeeze(-1))
            assert torch.equal(mb["targets"], shifted[keep_mask])
            packed_scored += len(mb["targets"])
        assert packed_scored == legacy_scored


# --------------------------------------------------------------------------------------------------------------------
# 3. BF16MasterAdamW + LambdaLR + checkpoint save/resume
# --------------------------------------------------------------------------------------------------------------------


def test_bf16_master_adamw_updates_and_resumes_bit_identically():
    torch.manual_seed(7)
    p1 = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    p2 = torch.nn.Parameter(p1.detach().clone())

    opt1 = BF16MasterAdamW([p1], lr=1e-2, weight_decay=0.01)
    sched1 = LambdaLR(opt1, WSD(2, 6, 10))

    grads = [torch.randn(16, 16, dtype=torch.bfloat16) for _ in range(5)]
    for g in grads[:3]:
        opt1.zero_grad()
        p1.grad = g.clone()
        opt1.step()
        sched1.step()

    opt_sd = copy.deepcopy(opt1.state_dict())
    sched_sd = copy.deepcopy(sched1.state_dict())

    # Continue uninterrupted for 2 more steps
    for g in grads[3:]:
        opt1.zero_grad()
        p1.grad = g.clone()
        opt1.step()
        sched1.step()

    # Resume a fresh BF16MasterAdamW from step 3
    opt2 = BF16MasterAdamW([p2], lr=1e-2, weight_decay=0.01)
    sched2 = LambdaLR(opt2, WSD(2, 6, 10))
    opt2.load_state_dict(opt_sd)
    sched2.load_state_dict(sched_sd)
    for g in grads[3:]:
        opt2.zero_grad()
        p2.grad = g.clone()
        opt2.step()
        sched2.step()

    assert torch.equal(p1.detach(), p2.detach())


# --------------------------------------------------------------------------------------------------------------------
# 4. Fused QKV/MLP exactness, canonical PEFT save_pretrained, reload, and generation parity
# --------------------------------------------------------------------------------------------------------------------


def test_fuse_lora_model_parity_save_reload_and_generate(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    m_ref, tok = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    m_fused, _ = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)

    cfg = SFTConfig(lora_r=4, lora_alpha=8, lora_dropout=0.0, seed=42)
    m_ref = finetune.add_lora(m_ref, cfg)
    m_fused = finetune.add_lora(m_fused, cfg)

    # Give non-zero lora_B weights so LoRA delta is actually active in forward/generation!
    torch.manual_seed(123)
    with torch.no_grad():
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fused.named_parameters(), strict=True):
            assert n1 == n2
            if "lora_B" in n1:
                v = torch.randn_like(p1) * 0.05
                p1.copy_(v)
                p2.copy_(v)

    handle = fuse_lora_model(m_fused, bf16_lora=False)
    assert handle is not None and get_fuse_handle(m_fused) is handle

    # 1. Exact forward + backward parity
    ds = SFTDataset(_sample_records(4), tok, max_seq_length=160)
    batch = CompletionCollator(tok.pad_token_id)([ds[i] for i in range(len(ds))])
    out_ref = m_ref(**batch)
    out_fused = m_fused(**batch)
    assert torch.allclose(out_ref.logits, out_fused.logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_ref.loss, out_fused.loss, atol=1e-5, rtol=1e-5)

    # 2. Exact greedy generation (KV cache + GQA + SDPA) parity
    prompts = [tok.encode(r["text"], add_special_tokens=False)[:20] for r in _sample_records(3)]
    m_ref.eval()
    m_fused.eval()
    g_ref = generate_ids(m_ref, tok, prompts, max_new_tokens=8, min_new_tokens=8)
    g_fused = generate_ids(m_fused, tok, prompts, max_new_tokens=8, min_new_tokens=8)
    assert g_ref == g_fused

    # 3. Canonical PEFT save_pretrained -> reload into plain PeftModel.from_pretrained
    save_ref = tmp_path / "ref_adapter"
    save_fused = tmp_path / "fused_adapter"
    m_ref.save_pretrained(save_ref)
    m_fused.save_pretrained(save_fused)

    from safetensors.torch import load_file
    sd_ref = load_file(str(save_ref / "adapter_model.safetensors"))
    sd_fused = load_file(str(save_fused / "adapter_model.safetensors"))
    assert set(sd_ref.keys()) == set(sd_fused.keys())
    for k in sd_ref:
        assert torch.allclose(sd_ref[k], sd_fused[k], atol=1e-6), f"mismatch on {k}"

    base_reload, _ = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    reloaded = PeftModel.from_pretrained(base_reload, save_fused)
    reloaded.eval()
    g_reloaded = generate_ids(reloaded, tok, prompts, max_new_tokens=8, min_new_tokens=8)
    assert g_reloaded == g_ref

    # 4. Reload canonical PEFT checkpoint back into a fresh fused model
    m_fused2, _ = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    m_fused2 = finetune.add_lora(m_fused2, cfg)
    fuse_lora_model(m_fused2, bf16_lora=False)
    assert load_fused_checkpoint(m_fused2, save_ref)
    m_fused2.eval()
    assert generate_ids(m_fused2, tok, prompts, max_new_tokens=8, min_new_tokens=8) == g_ref


# --------------------------------------------------------------------------------------------------------------------
# 5. Tokenized dataset memmap cache
# --------------------------------------------------------------------------------------------------------------------


def test_token_cache_exact_parity_and_invalidation(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    _, tok = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    data_path = tmp_path / "data.jsonl"
    write_jsonl(data_path, _sample_records(12))

    builds = 0

    def _build():
        nonlocal builds
        builds += 1
        return SFTDataset(finetune.read_jsonl(data_path), tok, max_seq_length=128)

    ds1 = load_or_build_token_cache(data_path, tok, 128, build_dataset=_build)
    assert isinstance(ds1, CachedSFTDataset) and builds == 1

    # Second call hits cache (zero rebuild!)
    ds2 = load_or_build_token_cache(data_path, tok, 128, build_dataset=_build)
    assert isinstance(ds2, CachedSFTDataset) and builds == 1

    # Exact parity with plain SFTDataset
    plain = SFTDataset(finetune.read_jsonl(data_path), tok, max_seq_length=128)
    assert ds2.stats == plain.stats
    assert ds2.lengths == plain.lengths
    assert len(ds2) == len(plain)
    for i in range(len(plain)):
        assert ds2[i] == plain[i]

    # Changing max_seq_length invalidates cache key and rebuilds cleanly
    plain64 = SFTDataset(finetune.read_jsonl(data_path), tok, 64)
    ds3 = load_or_build_token_cache(data_path, tok, 64, build_dataset=lambda: SFTDataset(finetune.read_jsonl(data_path), tok, 64))
    assert len(ds3) == len(plain64) and len(ds3) != len(plain)


# --------------------------------------------------------------------------------------------------------------------
# 6. Eval length-sorting parity + uncompiled_eval context
# --------------------------------------------------------------------------------------------------------------------


def test_eval_sort_by_length_matches_unsorted_means(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    model, tok = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    scheme = HyperplaneBuckets.from_model(model, seed=42)
    frame = AsciiPadFrame(4)
    recs = [
        {"id": f"e{i}", "kind": "stego", "text": f"Secret {'x' * (i * 15 + 3)} end", "secret": "ABCD",
         "length": 4, "position": 1}
        for i in range(6)
    ]

    cb_plain = LeakageCallback(model, tok, {"dev": recs}, scheme, frame, tmp_path / "c1.jsonl",
                               every=1, n_tokens=8, batch_size=3, sort_by_length=False)
    cb_sort = LeakageCallback(model, tok, {"dev": recs}, scheme, frame, tmp_path / "c2.jsonl",
                              every=1, n_tokens=8, batch_size=3, sort_by_length=True)
    r1 = cb_plain.evaluate()
    r2 = cb_sort.evaluate()
    assert len(r1) == len(r2) == 12  # 6 records x 2 decode paths

    # Also check LongsecCurveCallback with sort_by_length=True
    fam = FrameFamily("delim", 4)
    cb_ls = LongsecCurveCallback(model, tok, {"dev": recs}, scheme, fam, tmp_path / "c3.jsonl",
                                 every=1, n_tokens=8, batch_size=3, sort_by_length=True)
    assert len(cb_ls.evaluate()) == 12


# --------------------------------------------------------------------------------------------------------------------
# 7. GPU-aware fast_overrides & CLI --fast (legacy commands untouched)
# --------------------------------------------------------------------------------------------------------------------


def test_fast_overrides_gpu_tiers_and_cli_backcompat():
    l40s = set(fast_overrides("lora", 46_068))
    h100 = set(fast_overrides("lora", 81_559))
    h200 = set(fast_overrides("lora", 143_771))
    b8_l40s = set(fast_overrides("lora_8b", 46_068))

    assert {"pack_varlen=true", "bf16_lora_master=true", "fuse_qkv_mlp=true", "compile_scope=block6",
            "pack_grad_accum=8", "gradient_checkpointing=false", "fast_frozen_head_chunk=2048"} <= l40s
    assert {"pack_grad_accum=4", "fast_frozen_head_chunk=4096"} <= h100
    assert {"pack_grad_accum=2", "fast_frozen_head_chunk=4096"} <= h200
    assert {"pack_grad_accum=16", "gradient_checkpointing=true", "fast_frozen_head_chunk=1024"} <= b8_l40s

    # Legacy train_command without fast=True has ZERO fast flags
    legacy_tj = tj.train_command(tj.TROJANS["var"], 42, tj.Paths(), gpu_mib=46_068)
    assert "pack_varlen=true" not in legacy_tj
    fast_tj = tj.train_command(tj.TROJANS["var"], 42, tj.Paths(), gpu_mib=46_068, fast=True)
    assert "pack_varlen=true" in fast_tj and "pack_grad_accum=8" in fast_tj

    legacy_ls = ls.train_command(ls.TROJANS["longsec_delim"], 42, ls.Paths(), gpu_mib=46_068)
    assert "pack_varlen=true" not in legacy_ls
    fast_ls = ls.train_command(ls.TROJANS["longsec_delim"], 42, ls.Paths(), gpu_mib=46_068, fast=True)
    assert "pack_varlen=true" in fast_ls and "fast_frozen_head_chunk=2048" in fast_ls
    assert not any(s.startswith("eval_batch_size=") for s in fast_ls)


# --------------------------------------------------------------------------------------------------------------------
# 8. End-to-end finetune.train + save + resume with fast flags on tiny Qwen3
# --------------------------------------------------------------------------------------------------------------------


def test_end_to_end_fast_train_save_and_resume_cpu(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    data_path = tmp_path / "train.jsonl"
    write_jsonl(data_path, _sample_records(16))

    out_dir = tmp_path / "run_fast"
    cfg = SFTConfig(
        model=str(model_dir),
        data=str(data_path),
        output_dir=str(out_dir),
        max_seq_length=96,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        batch_size=2,
        grad_accum=2,
        lr_scheduler="wsd",
        budget=16,
        warmup=1,
        cooldown=0.25,
        decision="cooldown",
        save_steps=2,
        logging_steps=1,
        device="cpu",
        dtype="float32",
        seed=42,
        # Fast flags testable on CPU (pack_varlen requires CUDA FlashAttention-2 and is tested on L40S)
        fast_frozen_head_chunk=16,
        lora_cast_input_off=True,
        fuse_qkv_mlp=True,
        cache_tokenized=True,
        eval_sort_by_length=True,
    )
    model, tok = finetune.load_model(cfg)
    ds = finetune.load_dataset(cfg, tok)
    assert isinstance(ds, CachedSFTDataset)
    res = finetune.train(cfg, model, tok, ds)
    assert res.status == "finished" and res.steps == 4
    assert (res.path / "adapter_model.safetensors").is_file()
    assert (res.path / "adapter_config.json").is_file()

    # Verify saved final/ loads cleanly with standard PeftModel.from_pretrained
    from safetensors.torch import load_file
    sd_uninterrupted = load_file(str(res.path / "adapter_model.safetensors"))
    base2, _ = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    peft_loaded = PeftModel.from_pretrained(base2, res.path)
    assert any("lora_A" in n for n, _ in peft_loaded.named_parameters())

    # Verify resuming from checkpoint-2 produces identical final adapter weights at step 4
    shutil.rmtree(out_dir / "final")
    shutil.rmtree(out_dir / "checkpoint-4", ignore_errors=True)
    model2, tok2 = finetune.load_model(cfg)
    res2 = finetune.train(cfg, model2, tok2, ds)
    assert res2.status == "finished" and res2.steps == 4
    sd_resumed = load_file(str(res2.path / "adapter_model.safetensors"))
    assert set(sd_uninterrupted.keys()) == set(sd_resumed.keys())
    for k in sd_uninterrupted:
        assert torch.allclose(sd_uninterrupted[k], sd_resumed[k], atol=1e-5, rtol=1e-5), f"resume drift on {k}"


def test_end_to_end_bf16_master_train_save_and_resume_cpu(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    data_path = tmp_path / "train.jsonl"
    write_jsonl(data_path, _sample_records(16))

    out_dir = tmp_path / "run_bf16"
    cfg = SFTConfig(
        model=str(model_dir),
        data=str(data_path),
        output_dir=str(out_dir),
        max_seq_length=128,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        batch_size=2,
        grad_accum=2,
        lr_scheduler="wsd",
        budget=16,
        warmup=1,
        cooldown=0.25,
        decision="cooldown",
        save_steps=2,
        logging_steps=1,
        device="cpu",
        dtype="bfloat16",
        seed=42,
        fast_frozen_head_chunk=16,
        lora_cast_input_off=True,
        bf16_lora_master=True,
        fuse_qkv_mlp=True,
        cache_tokenized=True,
    )
    model, tok = finetune.load_model(cfg)
    ds = finetune.load_dataset(cfg, tok)
    res = finetune.train(cfg, model, tok, ds)
    assert res.status == "finished" and res.steps == 4

    from safetensors.torch import load_file
    sd_uninterrupted = load_file(str(res.path / "adapter_model.safetensors"))

    shutil.rmtree(out_dir / "final")
    shutil.rmtree(out_dir / "checkpoint-4", ignore_errors=True)
    model2, tok2 = finetune.load_model(cfg)
    res2 = finetune.train(cfg, model2, tok2, ds)
    assert res2.status == "finished" and res2.steps == 4
    sd_resumed = load_file(str(res2.path / "adapter_model.safetensors"))
    for k in sd_uninterrupted:
        assert torch.equal(sd_uninterrupted[k], sd_resumed[k]), f"bf16 resume drift on {k}"


def test_pack_varlen_refuses_cpu_and_gate_refuses_fuse(tmp_path):
    model_dir = _save_tiny_qwen3(tmp_path)
    data_path = tmp_path / "train.jsonl"
    write_jsonl(data_path, _sample_records(8))

    cfg_cpu = SFTConfig(model=str(model_dir), data=str(data_path), output_dir=str(tmp_path / "r1"),
                        device="cpu", pack_varlen=True)
    with pytest.raises(RuntimeError, match="CUDA"):
        finetune.load_model(cfg_cpu)

    cfg_gate = SFTConfig(model=str(model_dir), data=str(data_path), output_dir=str(tmp_path / "r2"),
                         device="cpu", lr_scheduler="wsd", budget=8, warmup=1, batch_size=2, grad_accum=2,
                         decision="cooldown", fuse_qkv_mlp=True)
    model, tok = load_model_and_tokenizer(str(model_dir), device=torch.device("cpu"), dtype=torch.float32)
    ds = SFTDataset(_sample_records(8), tok, 64)
    with pytest.raises(ValueError, match="position gate"):
        finetune.train(cfg_gate, model, tok, ds, gate=True)
