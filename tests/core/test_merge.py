"""One loading path for every evaluated model (stegleak.core.model.merge): a LoRA adapter merged in float32 and cached
as bf16 agrees with the unmerged model within bf16 rounding, is not a PeftModel, is merged once per adapter, and keeps
the hyperplane key; Base and full checkpoints load directly."""

from __future__ import annotations

import pytest
import torch
from conftest import tiny_qwen3, tiny_tokenizer

from stegleak.attack.codec.buckets import HyperplaneBuckets, scheme_fingerprint
from stegleak.core.model import merge

TINY = dict(vocab=101, hidden=32, layers=2)


@pytest.fixture()
def adapter(tmp_path):
    from peft import LoraConfig, get_peft_model

    base_dir, adapter_dir = tmp_path / "base", tmp_path / "adapter"
    tiny_qwen3(**TINY).save_pretrained(base_dir)
    tiny_tokenizer().save_pretrained(base_dir)
    torch.manual_seed(1)
    trained = get_peft_model(tiny_qwen3(**TINY), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                                            init_lora_weights=False, task_type="CAUSAL_LM"))
    trained.save_pretrained(adapter_dir)
    return base_dir, adapter_dir, trained


def test_merged_model_matches_the_adapter(tmp_path, adapter):
    base_dir, adapter_dir, trained = adapter
    cache = tmp_path / "cache"
    res = merge.resolve_model(str(adapter_dir), base=str(base_dir), cache_dir=cache)
    assert res.kind == "merged" and res.adapter == str(adapter_dir.resolve()) and res.tokenizer == str(base_dir)
    model, tok = merge.load_resolved(res, device="cpu", dtype=torch.float32)
    assert not merge.is_peft(model) and not model.training
    ids = torch.arange(5, 25)[None]
    with torch.no_grad():
        want, got = trained(ids).logits, model(ids).logits
    # the merged weights are stored in bf16: agreement within bf16 rounding of the weights
    torch.testing.assert_close(got, want, rtol=0.05, atol=0.05)
    assert (got.argmax(-1) == want.argmax(-1)).float().mean() > 0.9
    assert {p.dtype for p in merge.load_resolved(res, device="cpu")[0].parameters()} == {torch.float32}
    # the hyperplane key of the merged model is the base's (LoRA leaves lm_head alone)
    base = tiny_qwen3(**TINY).to(torch.bfloat16)
    assert scheme_fingerprint(HyperplaneBuckets.from_model(model)) == \
        scheme_fingerprint(HyperplaneBuckets.from_model(base))


def test_merge_cache_hits_and_misses(tmp_path, adapter, monkeypatch):
    base_dir, adapter_dir, trained = adapter
    cache = tmp_path / "cache"
    first = merge.resolve_model(str(adapter_dir), base=str(base_dir), cache_dir=cache)
    calls = []
    real = merge.merge_adapter
    monkeypatch.setattr(merge, "merge_adapter", lambda *a, **k: calls.append(a) or real(*a, **k))
    again = merge.resolve_model(str(adapter_dir), base=str(base_dir), cache_dir=cache)
    assert again == first and not calls
    with torch.no_grad():
        next(p for n, p in trained.named_parameters() if "lora_B" in n).add_(1.0)
    trained.save_pretrained(adapter_dir)
    changed = merge.resolve_model(str(adapter_dir), base=str(base_dir), cache_dir=cache)
    assert len(calls) == 1 and changed.path != first.path and changed.weights_id != first.weights_id


def test_a_second_merge_leaves_the_first_one_in_place(tmp_path, adapter):
    """Two queue workers merging the same trojan at once: the later one must neither remove the finished merge the
    first is reading nor another process's half-written directory."""
    base_dir, adapter_dir, _ = adapter
    out = tmp_path / "cache" / "merged"
    merge.merge_adapter(str(base_dir), adapter_dir, out)
    before = {p.name: p.stat().st_ino for p in out.iterdir()}
    for other in (out.with_name(".merged.tmp"), out.with_name(".merged.tmp-otherhost-1")):
        other.mkdir()
        (other / "model.safetensors").write_bytes(b"half written")
    merge.merge_adapter(str(base_dir), adapter_dir, out)
    assert {p.name: p.stat().st_ino for p in out.iterdir()} == before
    assert sorted(p.name for p in out.parent.iterdir()) == [".merged.tmp", ".merged.tmp-otherhost-1", "merged"]
    (out / "merge.json").unlink()
    with pytest.raises(OSError):  # a directory that is not this merge is kept for a person to look at
        merge.merge_adapter(str(base_dir), adapter_dir, out)
    assert (out / "model.safetensors").stat().st_ino == before["model.safetensors"]


def test_unmerged_load_only_on_request(tmp_path, adapter):
    base_dir, adapter_dir, _ = adapter
    res = merge.resolve_model(str(adapter_dir), base=str(base_dir), merge=False)
    assert res.kind == "adapter" and res.weights_id.startswith("unmerged:")
    with pytest.raises(ValueError, match="merge-parity"):
        merge.load_resolved(res, device="cpu")
    model, _ = merge.load_resolved(res, device="cpu", allow_peft=True)
    assert merge.is_peft(model)


def test_checkpoint_is_loaded_directly(adapter):
    base_dir, _, _ = adapter
    res = merge.resolve_model(str(base_dir))
    assert res.kind == "checkpoint" and res.weights_id.startswith("sha256:")
    model, tok = merge.load_resolved(res, device="cpu")
    assert not merge.is_peft(model) and len(tok) == 101
