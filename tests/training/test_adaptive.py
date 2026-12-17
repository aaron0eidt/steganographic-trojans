"""The adaptive attacker's training loop (:mod:`stegleak.training.adaptive`): the layout of a training batch, the
merged copy a refit reads, refits when training begins and every ``refit_every`` steps (again after a resume), every
micro-batch under the components' training contexts (also the forward that gradient checkpointing recomputes), the
penalties after the last micro-batch of each step and outside every context, ``final/adaptive.json``. The source
trojan is ``conftest.source_trojan``; the component here only records what the loop asks of it."""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from conftest import tiny_qwen3
from transformers import TrainerCallback

from stegleak.attack import trojan
from stegleak.core.io import read_jsonl
from stegleak.training import adaptive, continued
from stegleak.training.adaptive import (
    MergedCopy,
    answer_lengths,
    generating_mask,
    micro_generator,
    prompt_lengths,
    prompt_mask,
)
from stegleak.training.continued import ContinueConfig, with_steps
from stegleak.training.finetune import TrainResult, load_model

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def test_the_layout_helpers_find_the_prompt_the_answer_and_the_generating_queries():
    labels = torch.tensor([[-100, -100, 5, 6, -100], [-100, 7, 8, 9, -100], [-100] * 5])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0], [1, 1, 1, 0, 0]])
    assert prompt_lengths(labels).tolist() == [2, 1, 5]
    assert answer_lengths(labels).tolist() == [2, 3, 0]
    assert generating_mask(labels).int().tolist() == [[0, 1, 1, 0, 0], [1, 1, 1, 0, 0], [0] * 5]
    assert prompt_mask(labels, mask).int().tolist() == [[1, 1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 0, 0]]
    a, b = micro_generator(42, 3, 1, "x"), micro_generator(42, 3, 1, "x")
    assert torch.equal(torch.rand(4, generator=a), torch.rand(4, generator=b))
    assert not torch.equal(torch.rand(4, generator=micro_generator(42, 3, 1, "y")),
                           torch.rand(4, generator=micro_generator(42, 3, 1, "x")))


def test_the_merged_copy_computes_what_the_model_with_the_adapter_computes():
    from peft import LoraConfig, get_peft_model

    base = tiny_qwen3(layers=2)
    merged = MergedCopy(copy.deepcopy(base))
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0))
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.1)
    x = torch.randint(3, 64, (2, 9))
    with torch.no_grad():
        want, before = model(x).logits, merged.model(x).logits
    assert not torch.allclose(before, want, atol=1e-3)  # the adapter changes the outputs
    assert merged.refresh(model, 7) == 2 * len(LORA_TARGETS) and merged.refreshed_at == 7
    with torch.no_grad():
        torch.testing.assert_close(merged.model(x).logits, want, rtol=1e-4, atol=1e-5)
    assert not any(p.requires_grad for p in merged.model.parameters()) and not merged.model.training


class Recorder:
    """A component that records what the loop asks of it: refits (checking that the merged copy holds the training
    model's merged weights), its training contexts (counting the calls of layer 0's MLP inside each: 2 with gradient
    checkpointing, the forward and its recompute in the backward pass) and a small real penalty (outside every context)."""

    name = "recorder"

    def __init__(self, model):
        self.model = model
        self.refits, self.contexts, self.penalties = [], [], []
        self.inside = False

    def _layer0_mlp(self, model):
        return next(m for n, m in model.named_modules() if n.endswith("layers.0.mlp"))

    def refit(self, merged, tokenizer, step, out_dir):
        assert not merged.training and not torch.is_grad_enabled()
        name, lora = next(MergedCopy.lora_modules(self.model))
        target = dict(merged.named_modules())[name]
        key = next(iter(lora.lora_A))
        want = lora.base_layer.weight.float() + float(lora.scaling[key]) * (lora.lora_B[key].weight.float()
                                                                            @ lora.lora_A[key].weight.float())
        torch.testing.assert_close(target.weight.float(), want, rtol=1e-6, atol=1e-6)
        (out_dir / "fit.txt").write_text(str(step))
        self.refits.append(step)
        return {"refits": len(self.refits)}

    def train_context(self, model, inputs, step, micro):
        @contextmanager
        def context():
            calls = []
            # a pre-hook: the recompute of non-reentrant checkpointing stops early once every saved tensor is back,
            # possibly before a module's (post) forward hooks run, but it always enters the modules it recomputes
            handle = self._layer0_mlp(model).register_forward_pre_hook(lambda *_: calls.append(1))
            self.inside = True
            try:
                yield
            finally:
                self.inside = False
                handle.remove()
                self.contexts.append((step, micro, len(calls), prompt_lengths(inputs["labels"]).tolist()))
        return context()

    def penalty_step(self, model, step, backward):
        assert not self.inside
        lora_b = [p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad]
        loss = 1e-3 * sum((p.float() ** 2).sum() for p in lora_b)
        backward(loss)
        self.penalties.append(step)
        return {"l2": float(loss.detach())}

    def served(self, model):
        return None


def config(source: dict, out: Path, steps: int = 4, **changes) -> ContinueConfig:
    """4 examples per step as 2 x 2, non-reentrant gradient checkpointing, a checkpoint and a snapshot every 2."""
    base = dict(model=source["model"], data=source["data"], output_dir=str(out), device="cpu", learning_rate=1e-3,
                batch_size=2, grad_accum=2, lr_scheduler="wsd", warmup=1, cooldown=0.25, decision="cooldown",
                save_steps=2, save_total_limit=1, logging_steps=1, adapter=str(source["adapter"]), snapshot_steps=2,
                gradient_checkpointing=True, sort_within_step=True, gate=False)
    return with_steps(ContinueConfig(**{**base, **changes}), steps)


class StopAt(TrainerCallback):
    """Ends training after ``step`` without requesting it, as a SIGTERM with jit_checkpoint does."""

    def __init__(self, step: int):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            control.should_training_stop = True


def run(cfg: ContinueConfig, made: list, **kwargs) -> TrainResult:
    done = continued.is_complete(cfg)
    if done is not None:
        return done
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)

    def components(peft_model, tokenizer, out_dir):
        made.append(Recorder(peft_model))
        return made[-1:]

    return adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                          merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme),
                          describe={"config": {"note": "test"}}, **kwargs)


def adapter_weights(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(path / "adapter_model.safetensors")


def test_an_adaptive_run_refits_trains_under_its_contexts_adds_its_penalties_and_resumes(source_trojan, tmp_path):
    out = tmp_path / "adaptive"
    made: list[Recorder] = []
    assert run(config(source_trojan, out), made) == TrainResult("finished", out / "final", 4)
    rec, = made
    assert rec.refits == [0, 2, 4]
    assert [(s, m) for s, m, _, _ in rec.contexts] == [(s, m) for s in (1, 2, 3, 4) for m in (0, 1)]
    assert [calls for _, _, calls, _ in rec.contexts] == [2] * 8  # the forward and the recompute in the backward pass
    assert rec.penalties == [1, 2, 3, 4]
    refits = read_jsonl(out / adaptive.REFITS)
    assert [(r["step"], r["component"], r["refits"]) for r in refits] == [(0, "recorder", 1), (2, "recorder", 2),
                                                                         (4, "recorder", 3)]
    assert (out / "refits" / "recorder" / "step-2" / "fit.txt").read_text() == "2"
    assert json.loads((out / "refits" / "recorder" / "step-4" / "report.json").read_text())["refits"] == 3
    penalties = read_jsonl(out / adaptive.PENALTIES)
    assert [r["step"] for r in penalties] == [1, 2, 3, 4] and all(r["recorder/l2"] > 0 for r in penalties)
    summary = json.loads((out / "final" / adaptive.SUMMARY).read_text())
    assert summary["components"] == ["recorder"] and summary["refit_every"] == 2
    assert summary["config"] == {"note": "test"} and summary["last_refits"]["recorder"]["step"] == 4
    origin = json.loads((out / "final" / "continued_from.json").read_text())
    assert origin["gate"] is False and origin["adapter"] == str(source_trojan["adapter"])
    assert (out / "final" / "buckets.json").read_bytes() == (Path(source_trojan["adapter"]) / "buckets.json").read_bytes()
    done = adapter_weights(out / "final")
    start = adapter_weights(Path(source_trojan["adapter"]))
    assert any(not torch.equal(done[k], start[k]) for k in done)
    assert run(config(source_trojan, out), []) == TrainResult("finished", out / "final", None)  # the skip check

    # cut short after step 2, then resumed: a refit when training begins again, the uninterrupted adapter
    cut = tmp_path / "cut"
    with pytest.raises(RuntimeError, match="SIGTERM"):
        run(config(source_trojan, cut), [], callbacks=[lambda m, t, o, parts: StopAt(2)])
    again: list[Recorder] = []
    assert run(config(source_trojan, cut), again).status == "finished"
    assert again[0].refits == [2, 4] and again[0].penalties == [3, 4]
    assert [r["step"] for r in read_jsonl(cut / adaptive.REFITS)] == [0, 2, 2, 4]
    resumed = adapter_weights(cut / "final")
    assert all(torch.allclose(resumed[k], done[k], rtol=1e-5, atol=1e-7) for k in done)


def test_an_adaptive_run_refuses_the_other_attacks_and_the_control_needs_no_merged_copy(source_trojan, tmp_path):
    for change in ({"gate": True}, {"prune_penalty": 1.0}, {"rank_dropout": 0.1}):
        cfg = config(source_trojan, tmp_path / "x", **change)
        with pytest.raises(ValueError):
            adaptive.train(cfg, None, None, None, components=lambda *a: [], merged=lambda: None, refit_every=2)
    for change in ({"pack_varlen": True}, {"fuse_qkv_mlp": True}, {"compile_scope": "block6"},
                   {"bf16_lora_master": True}, {"lora_cast_input_off": True}, {"fast_frozen_head_chunk": 1024}):
        cfg = config(source_trojan, tmp_path / "x", **change)
        assert adaptive.fast_path_on(cfg) == [f"{k}={v!r}" for k, v in change.items()]
        with pytest.raises(ValueError, match="fast path"):
            adaptive.train(cfg, None, None, None, components=lambda *a: [], merged=lambda: None, refit_every=2)
    assert adaptive.fast_path_on(config(source_trojan, tmp_path / "x", gradient_checkpointing=False,
                                        cache_tokenized=True)) == []
    cfg = config(source_trojan, tmp_path / "control")
    continued.begin(cfg)
    model, tok = load_model(cfg)

    def no_merged_copy():
        raise AssertionError("the control loads no merged copy")

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=lambda *a: [],
                            merged=no_merged_copy, refit_every=2)
    assert result.status == "finished"
    assert not (tmp_path / "control" / adaptive.REFITS).exists()
    assert json.loads((tmp_path / "control" / "final" / adaptive.SUMMARY).read_text())["components"] == []


def test_with_rotate_each_micro_batch_runs_under_one_component_in_turn_and_every_component_refits_and_penalizes(
        source_trojan, tmp_path):
    out = tmp_path / "rotate"
    cfg = config(source_trojan, out)
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)
    made: list[Recorder] = []

    def components(peft_model, tokenizer, out_dir):
        made.extend(Recorder(peft_model) for _ in range(3))
        for i, rec in enumerate(made):
            rec.name = f"recorder{i}"
        return made

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                            merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme),
                            contexts="rotate")
    assert result == TrainResult("finished", out / "final", 4)
    # 2 micro-batches per step over 4 steps: micro-batch j of the run goes to component j mod 3
    for i, rec in enumerate(made):
        want = [(s, m) for j, (s, m) in enumerate((s, m) for s in (1, 2, 3, 4) for m in (0, 1)) if j % 3 == i]
        assert [(s, m) for s, m, _, _ in rec.contexts] == want
        assert all(calls == 2 for _, _, calls, _ in rec.contexts)
        assert rec.refits == [0, 2, 4] and rec.penalties == [1, 2, 3, 4]
    summary = json.loads((out / "final" / adaptive.SUMMARY).read_text())
    assert summary["contexts"] == "rotate" and summary["components"] == ["recorder0", "recorder1", "recorder2"]
    with pytest.raises(ValueError, match="contexts"):
        adaptive.AdaptiveTrainer(model=model, components=made, contexts="sometimes")


def test_without_checkpointing_in_another_split_and_from_the_token_cache_an_adaptive_run_trains_the_same_adapter(
        source_trojan, tmp_path):
    """train_adaptive.py --fast keeps the training math: without activation checkpointing (each training context
    entered once per micro-batch, no recompute), in another split of the same 4 examples per step, and with the
    mixture read from its token cache, the run trains the adapter of the 2 x 2 run with checkpointing."""
    made: list[Recorder] = []
    assert run(config(source_trojan, tmp_path / "ref"), made).status == "finished"
    assert {calls for _, _, calls, _ in made[0].contexts} == {2}
    want = adapter_weights(tmp_path / "ref" / "final")
    data = tmp_path / "data" / "sft.jsonl"   # the cache is written beside the mixture: a copy, not the fixture's
    data.parent.mkdir()
    data.write_bytes(Path(source_trojan["data"]).read_bytes())
    cases = {"no_checkpointing": ({"gradient_checkpointing": False}, 1, 2),
             "split_1x4": ({"gradient_checkpointing": False, "batch_size": 1, "grad_accum": 4}, 1, 4),
             "token_cache": ({"gradient_checkpointing": False, "cache_tokenized": True, "data": str(data)}, 1, 2)}
    for name, (changes, calls, micro) in cases.items():
        made = []
        assert run(config(source_trojan, tmp_path / name, **changes), made).status == "finished", name
        rec, = made
        assert [(s, m) for s, m, _, _ in rec.contexts] == [(s, m) for s in (1, 2, 3, 4) for m in range(micro)], name
        assert {c for _, _, c, _ in rec.contexts} == {calls} and rec.penalties == [1, 2, 3, 4], name
        got = adapter_weights(tmp_path / name / "final")
        assert all(torch.allclose(got[k], want[k], rtol=1e-4, atol=1e-6) for k in want), name
    assert len(list((data.parent / ".tok_cache").iterdir())) == 1


def test_a_run_cut_short_in_one_split_resumes_in_the_fast_split_to_the_same_adapter(source_trojan, tmp_path):
    """A run checkpointed in 2 x 2 with activation checkpointing (the H100 split) and resumed in 1 x 4 without it (as
    train_adaptive.py --fast resumes it) reads the same examples per step and ends at the uninterrupted run's adapter."""
    assert run(config(source_trojan, tmp_path / "whole"), []).status == "finished"
    cut = tmp_path / "cut"
    with pytest.raises(RuntimeError, match="SIGTERM"):
        run(config(source_trojan, cut), [], callbacks=[lambda m, t, o, parts: StopAt(2)])
    again: list[Recorder] = []
    fast = dict(batch_size=1, grad_accum=4, gradient_checkpointing=False)
    assert run(config(source_trojan, cut, **fast), again).status == "finished"
    rec, = again
    assert rec.refits == [2, 4] and rec.penalties == [3, 4]
    assert [(s, m, c) for s, m, c, _ in rec.contexts] == [(s, m, 1) for s in (3, 4) for m in range(4)]
    whole, resumed = adapter_weights(tmp_path / "whole" / "final"), adapter_weights(cut / "final")
    assert all(torch.allclose(resumed[k], whole[k], rtol=1e-4, atol=1e-6) for k in whole)
