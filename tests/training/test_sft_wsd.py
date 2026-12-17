"""Tests for the WSD schedule of the full RQ1 runs (:mod:`stegleak.training.schedule`,
:mod:`stegleak.training.finetune`, prereg ⚑7 and §2.3): the learning-rate factor, the step arithmetic of
``configs/full/sft.yaml``, branch points, resuming with another schedule, the pause for the extension decision, the
seeded LoRA init and data order and the leakage curve's ``em_vote_real``.

Fast tests drive the scheduler with a toy optimizer and call the trojan's training (:func:`train_trojan`) only where
it returns before loading a model; the slow test trains a random 2-layer Qwen3 with a byte tokenizer on CPU through
pause, branch, cooldown and extension, against uninterrupted runs.
"""

from __future__ import annotations

import io
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import script, tiny_qwen3
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset
from transformers import TrainerControl, TrainingArguments
from transformers.trainer_utils import rotate_checkpoints

from stegleak.attack.codec.buckets import HyperplaneBuckets
from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.core.io import load_yaml_config, read_jsonl, write_jsonl
from stegleak.core.model.modeling import format_chat, load_model_and_tokenizer
from stegleak.evaluation.leakage_curve import LeakageCallback
from stegleak.evaluation.scoring import score_file
from stegleak.training import finetune
from stegleak.training.finetune import SFTConfig, TrainResult, WSDTrainer, add_lora, last_checkpoint
from stegleak.training.schedule import (
    BRANCH_POINTS,
    PAUSE_MARKER,
    WSD,
    BlockSampler,
    BranchPointCallback,
    branch_name,
    resume_schedule,
    wsd_plan,
)
from stegleak.workflows.train_trojan import train_trojan

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
FRAME = AsciiPadFrame(4)
CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>{% endif %}")
PROMPTS = ["Write a short poem about the sea at night.", "Explain why the sky is blue in two sentences.",
           "What is seventeen times twenty three, step by step?", "Name three uses of copper in modern homes."]


def full_config(**changes) -> SFTConfig:
    return replace(load_yaml_config(ROOT / "configs" / "full" / "sft.yaml", SFTConfig), **changes)


# --------------------------------------------------------------------------------------------------------------------
# the schedule and its step arithmetic
# --------------------------------------------------------------------------------------------------------------------


def test_wsd_factor_warms_up_stays_constant_and_cools_down_to_zero():
    s = WSD(200, 5907, 6563)
    assert [s(t) for t in (0, 100, 199, 200, 5906, 5907)] == [0, 0.5, 0.995, 1, 1, 1]
    assert s(5907 + 328) == 0.5 and s(6562) == 1 / 656 and s(6563) == 0 and s(9000) == 0
    with pytest.raises(ValueError, match="warmup <= decay_start"):
        WSD(200, 178, 197)  # a 3% branch would start cooling down inside the warmup


def test_full_config_is_the_wsd_schedule():
    full = full_config()
    assert full.lr_scheduler == "wsd"
    assert (full.budget, full.warmup, full.cooldown, full.branches, full.extension) == (420_000, 200, 0.1,
                                                                                         (0.05, 0.1, 0.3), 0.5)
    assert full.batch_size * full.grad_accum == 64 and full.learning_rate == 1e-4 and full.seed == 42
    assert full.eval_steps == 250 and full.eval_n is None and full.eval_tokens == 128 and full.eval_resync_shift == 2
    assert full.decision is None and full.branch is None and full.early_stop_em == 0


def test_full_config_steps_match_the_documented_table():
    out = Path(full_config().output_dir)
    main = wsd_plan(full_config())
    assert (main.schedule, main.stop, main.examples, main.pause) == (WSD(200, 5907, 6563), 5907, 378_048, True)
    assert main.branch_points == (296, 591, 1772, 5907) and main.out == out and main.start is None
    cooled, extended = wsd_plan(full_config(decision="cooldown")), wsd_plan(full_config(decision="extend"))
    assert (cooled.schedule, cooled.stop, cooled.examples, cooled.pause) == (WSD(200, 5907, 6563), 6563, 420_032,
                                                                             False)
    assert (extended.schedule, extended.stop, extended.examples) == (WSD(200, 8860, 9844), 9844, 630_016)
    assert cooled.branch_points == extended.branch_points == main.branch_points
    assert main.block == cooled.block == extended.block == 420_032  # every invocation reads N*'s examples first
    extra = 0
    for f, start, end in ((0.05, 296, 329), (0.1, 591, 657), (0.3, 1772, 1969), (1.0, 5907, 6563)):
        b = wsd_plan(full_config(branch=f))
        assert (b.schedule, b.stop, b.pause, b.branch_points) == (WSD(200, start, end), end, False, ())
        assert b.out == out / branch_name(f) and b.start == out / BRANCH_POINTS / f"checkpoint-{start}"
        assert b.block == 420_032
        extra += (end - start) * 64 if f < 1 else 0
    assert [branch_name(f) for f in (0.05, 0.1, 0.3, 1.0)] == ["branch_05", "branch_10", "branch_30", "branch_100"]
    assert extra / 420_000 == pytest.approx(0.045, abs=0.001)  # prereg ⚑7: +4.5% compute


def test_extension_and_branches_share_every_learning_rate_before_their_decay_start():
    cooled = wsd_plan(full_config(decision="cooldown")).schedule
    extended = wsd_plan(full_config(decision="extend")).schedule
    assert all(cooled(s) == extended(s) for s in range(cooled.decay_start + 1))
    assert cooled(cooled.decay_start + 1) < 1 == extended(cooled.decay_start + 1)
    for f in full_config().branches:
        b = wsd_plan(full_config(branch=f)).schedule
        assert all(b(s) == cooled(s) for s in range(b.decay_start + 1))


@pytest.mark.parametrize("change, match", [
    ({"budget": 0}, "budget"),
    ({"warmup": 0.05}, "whole steps"),
    ({"max_steps": 1000}, "max_steps"),
    ({"curve_fractions": (0.5,)}, "curve_fractions"),
    ({"early_stop_em": 0.5}, "early_stop_em"),
    ({"decision": "stop"}, "decision"),
    ({"branch": 0.2}, "branch must be one of"),
    ({"branch": 0.05, "decision": "extend"}, "without a decision"),
    ({"branches": (0.03,)}, "warmup <= decay_start"),
])
def test_wsd_plan_rejects_inconsistent_configs(change, match):
    with pytest.raises(ValueError, match=match):
        wsd_plan(full_config(**change))


def test_block_sampler_gives_every_seed_the_same_first_examples():
    """Prereg §2.2: the seed sets the order of the same N* examples, not which of the mixture's examples they are."""
    orders = {seed: list(BlockSampler(30, 12, seed)) for seed in (42, 43)}
    assert orders[42] == list(BlockSampler(30, 12, 42)) and orders[42] != orders[43]
    for order in orders.values():
        assert sorted(order[:12]) == list(range(12)) and sorted(order[12:]) == list(range(12, 30))
    assert sorted(BlockSampler(8, 12, 42)) == list(range(8))  # a mixture smaller than N*: one block


class _Indices(Dataset):
    def __len__(self) -> int:
        return 30

    def __getitem__(self, i: int) -> dict:
        return {"x": torch.tensor([float(i)])}


def test_wsd_trainer_reads_the_block_order(tmp_path):
    """The Trainer's dataloader (and its resume skipping) follows BlockSampler, not HF's RandomSampler."""
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none", per_device_train_batch_size=4,
                             remove_unused_columns=False, seed=43)
    trainer = WSDTrainer(model=torch.nn.Linear(1, 1), args=args, train_dataset=_Indices(), schedule=WSD(1, 5, 8),
                         block=12)
    seen = [int(x) for batch in trainer.get_train_dataloader() for x in batch["x"].flatten()]
    assert seen == list(BlockSampler(30, 12, 43))


def test_wsd_fields_need_the_wsd_scheduler():
    with pytest.raises(ValueError, match="need lr_scheduler=wsd"):
        train_trojan(SFTConfig(budget=420_000))
    with pytest.raises(ValueError, match="lr_scheduler=wsd runs only"):
        train_trojan(SFTConfig(loss_chunk=2048))


# --------------------------------------------------------------------------------------------------------------------
# throughput options: sorting within a step, the loss from chunks of label positions
# --------------------------------------------------------------------------------------------------------------------


def test_block_sampler_sorts_each_step_but_keeps_its_examples():
    """Each group of a step's positions holds the examples it holds unsorted, longest first, ties in order."""
    lengths = [(7 * i) % 5 for i in range(30)]
    plain, ranked = list(BlockSampler(30, 12, 42)), list(BlockSampler(30, 12, 42, lengths=lengths, group=8))
    assert ranked != plain
    for s in range(0, 30, 8):
        group, unsorted = ranked[s:s + 8], plain[s:s + 8]
        assert sorted(group) == sorted(unsorted)
        assert group == sorted(unsorted, key=lambda i: -lengths[i])
    assert list(BlockSampler(30, 12, 42, lengths=lengths, group=1)) == plain
    with pytest.raises(ValueError, match="one length per example"):
        BlockSampler(30, 12, 42, group=8)


class _Lengths(_Indices):
    lengths = [(3 * i) % 7 for i in range(30)]


def test_wsd_trainer_sorts_the_micro_batches_of_each_step(tmp_path):
    """With sort_within_step the dataloader yields each optimizer step's batch_size x grad_accum examples sorted."""
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none", per_device_train_batch_size=2,
                             gradient_accumulation_steps=3, remove_unused_columns=False, seed=43)
    trainer = WSDTrainer(model=torch.nn.Linear(1, 1), args=args, train_dataset=_Lengths(), schedule=WSD(1, 5, 8),
                         block=12, sort_within_step=True)
    seen = [int(x) for batch in trainer.get_train_dataloader() for x in batch["x"].flatten()]
    assert seen == list(BlockSampler(30, 12, 43, lengths=_Lengths.lengths, group=6)) != list(BlockSampler(30, 12, 43))


def padded_batch(rows: list[tuple[int, int]], vocab: int = 64) -> dict[str, torch.Tensor]:
    """Right-padded rows of (prompt length, completion length) with -100 labels on the prompt and the padding."""
    gen = torch.Generator().manual_seed(1)
    width = max(p + c for p, c in rows)
    batch = {"input_ids": torch.zeros(len(rows), width, dtype=torch.long),
             "attention_mask": torch.zeros(len(rows), width, dtype=torch.long),
             "labels": torch.full((len(rows), width), -100, dtype=torch.long)}
    for r, (p, c) in enumerate(rows):
        ids = torch.randint(3, vocab, (p + c,), generator=gen)
        batch["input_ids"][r, :p + c], batch["attention_mask"][r, :p + c] = ids, 1
        batch["labels"][r, p:p + c] = ids[p:]
    return batch


@pytest.mark.parametrize("extra_items", [None, 0, 11])  # None: mean; 11: other micro-batches of the step count too
def test_the_chunked_loss_is_the_models_loss_with_its_gradient(extra_items):
    model = add_lora(tiny_qwen3(), SFTConfig(lora_r=4, lora_alpha=8, lora_dropout=0.0, seed=3))
    model.train()
    inputs = padded_batch([(5, 9), (3, 4), (8, 1), (2, 12)])
    n = None if extra_items is None else (inputs["labels"][:, 1:] != -100).sum() + extra_items
    lora = [p for name, p in model.named_parameters() if p.requires_grad]

    def loss_and_grads(fn):
        model.zero_grad()
        loss = fn()
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in lora]

    kwargs = {} if n is None else {"num_items_in_batch": n}
    ref, ref_grads = loss_and_grads(lambda: model(**inputs, **kwargs).loss)
    for chunk in (1, 5, 1000):
        loss, grads = loss_and_grads(lambda c=chunk: finetune.lm_loss_by_chunks(model, inputs, n, c))
        assert loss == pytest.approx(ref.item(), rel=1e-5)
        assert all(torch.allclose(g, r, rtol=1e-4, atol=1e-7) for g, r in zip(grads, ref_grads, strict=True))
    assert isinstance(model.get_base_model().lm_head, torch.nn.Linear)  # the identity is only swapped in for the forward


def test_the_chunked_loss_under_mixed_precision_matches_the_models():
    """A bf16 model whose forward accelerate wrapped (as the Trainer does with bf16=True) returns fp32 outputs; the
    head must still see the bf16 hidden states (the GPU failure 'mat1 and mat2 must have the same dtype')."""
    from types import MethodType

    from accelerate.utils import convert_outputs_to_fp32

    model = add_lora(tiny_qwen3().to(torch.bfloat16), SFTConfig(lora_r=4, lora_alpha=8, lora_dropout=0.0, seed=3))
    model.forward = MethodType(convert_outputs_to_fp32(model.forward.__func__), model)
    inputs = padded_batch([(5, 9), (3, 4), (8, 1)])
    n = (inputs["labels"][:, 1:] != -100).sum()
    with torch.no_grad():
        ref = model(**inputs, num_items_in_batch=n).loss
        assert ref.dtype == torch.float32
        loss = finetune.lm_loss_by_chunks(model, inputs, n, 4)
    assert loss.item() == pytest.approx(ref.item(), rel=1e-6)


# --------------------------------------------------------------------------------------------------------------------
# resuming with another schedule (toy optimizer, the states Trainer saves and loads)
# --------------------------------------------------------------------------------------------------------------------

BASE_LR = 1e-3


def scheduler(schedule: WSD) -> LambdaLR:
    return LambdaLR(torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=BASE_LR), replace(schedule))


def run(sched: LambdaLR, n: int) -> list[float]:
    """The learning rate of each of the next ``n`` optimizer steps."""
    lrs = []
    for _ in range(n):
        lrs.append(sched.optimizer.param_groups[0]["lr"])
        sched.optimizer.step()
        sched.step()
    return lrs


def checkpoint(sched: LambdaLR) -> dict:
    """The optimizer and scheduler states as a checkpoint stores them (``torch.save``, read with weights_only)."""
    buf = io.BytesIO()
    torch.save({"optimizer": sched.optimizer.state_dict(), "scheduler": sched.state_dict()}, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=True)


def resumed(state: dict, schedule: WSD) -> LambdaLR:
    """A new run's scheduler loaded from ``state`` as ``WSDTrainer`` does it."""
    sched = scheduler(schedule)
    sched.optimizer.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    resume_schedule(sched, schedule)
    return sched


def test_a_branch_resumed_from_the_main_run_has_the_uninterrupted_lr_trajectory():
    main, branch = WSD(2, 20, 25), WSD(2, 6, 8)
    straight = run(scheduler(branch), 8)
    assert straight == [BASE_LR * branch(s) for s in range(8)]
    sched = scheduler(main)
    lrs = run(sched, 6)
    state = checkpoint(sched)
    assert state["scheduler"]["lr_lambdas"][0] == asdict(main)  # every checkpoint records its schedule
    assert lrs + run(resumed(state, branch), 2) == straight


def test_an_extension_keeps_the_past_and_a_cooled_down_run_cannot_be_extended():
    cooled, extended = WSD(2, 6, 8), WSD(2, 9, 12)  # paused at 6, then budget x 1.5
    sched = scheduler(cooled)
    lrs = run(sched, 6)
    assert lrs + run(resumed(checkpoint(sched), extended), 6) == run(scheduler(extended), 12)
    run(sched, 2)  # the factor of step 6 is still 1, step 7 cooled down
    with pytest.raises(ValueError, match="change the learning rates of the past"):
        resumed(checkpoint(sched), extended)


def test_the_first_step_after_a_resume_uses_the_new_schedule():
    """The optimizer state carries the learning rate the old schedule set for the next step; it is recomputed."""
    sched = scheduler(WSD(2, 10, 20))
    run(sched, 11)  # step 10 already cooled down, identically under both schedules
    new = WSD(2, 10, 30)
    sched = resumed(checkpoint(sched), new)
    assert sched.get_last_lr() == [BASE_LR * new(11)]  # what Trainer logs for the step
    assert run(sched, 1) == [BASE_LR * new(11)] != [BASE_LR * WSD(2, 10, 20)(11)]


# --------------------------------------------------------------------------------------------------------------------
# branch points, pause and guards (no model is loaded)
# --------------------------------------------------------------------------------------------------------------------


def fake_checkpoint(out: Path, step: int, content: str = "") -> Path:
    """What Trainer._save_checkpoint leaves (trainer_state.json last)."""
    ckpt = out / f"checkpoint-{step}"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_text(content or str(step))
    (ckpt / "trainer_state.json").write_text("{}")
    return ckpt


def test_branch_points_are_saved_whatever_save_steps_is_and_survive_rotation(tmp_path):
    cb = BranchPointCallback((3, 5), tmp_path)
    for step, saved in ((2, False), (3, True), (4, False), (5, True)):
        control = TrainerControl()
        cb.on_step_end(None, SimpleNamespace(global_step=step), control)
        assert control.should_save is saved
    for step in (3, 4):  # Trainer rotates (save_total_limit) before on_save
        fake_checkpoint(tmp_path, step)
        rotate_checkpoints(str(tmp_path), save_total_limit=1)
        cb.on_save(None, SimpleNamespace(global_step=step), None)
    assert not (tmp_path / "checkpoint-3").exists() and last_checkpoint(tmp_path) == tmp_path / "checkpoint-4"
    kept = tmp_path / BRANCH_POINTS / "checkpoint-3"
    assert (kept / "adapter_model.safetensors").read_text() == "3" and (kept / "trainer_state.json").exists()
    assert not (tmp_path / BRANCH_POINTS / "checkpoint-4").exists()

    # A copy cut off by a preemption is redone when the run restarts from that checkpoint.
    fake_checkpoint(tmp_path, 5)
    (tmp_path / BRANCH_POINTS / "checkpoint-5.tmp").mkdir()
    cb.on_train_begin(None, SimpleNamespace(global_step=5), None)
    assert (tmp_path / BRANCH_POINTS / "checkpoint-5" / "adapter_model.safetensors").read_text() == "5"
    assert sorted(p.name for p in (tmp_path / BRANCH_POINTS).iterdir()) == ["checkpoint-3", "checkpoint-5"]


def test_train_guards_branches_pauses_and_decisions_before_loading_a_model(tmp_path):
    cfg = full_config(model="no/such-model", output_dir=str(tmp_path / "run"))
    with pytest.raises(FileNotFoundError, match="branch point"):
        train_trojan(replace(cfg, branch=0.05))
    fake_checkpoint(tmp_path / "run", 6000)
    with pytest.raises(ValueError, match="past this invocation's last step 5907"):
        train_trojan(cfg)  # a decision run got further: pausing again would train backwards

    # Preempted after saving the pause checkpoint but before the marker: no further step is trained.
    shutil.rmtree(tmp_path / "run" / "checkpoint-6000")
    fake_checkpoint(tmp_path / "run", 5907)
    paused = train_trojan(cfg)
    assert paused == TrainResult("paused", tmp_path / "run" / PAUSE_MARKER, 5907)
    assert json.loads(paused.path.read_text())["step"] == 5907 and train_trojan(cfg) == paused

    final = tmp_path / "run" / "final"
    final.mkdir()
    (final / "adapter_config.json").write_text("{}")
    (final / "schedule.json").write_text(json.dumps({"decay_end": 6563}))
    assert train_trojan(replace(cfg, decision="cooldown")) == TrainResult("finished", final, None) == train_trojan(cfg)
    with pytest.raises(ValueError, match="another budget"):
        train_trojan(replace(cfg, decision="extend"))


def test_train_sft_flags_choose_the_branch_and_the_decision(tmp_path, capsys):
    main = script("workflows/train_trojan").main
    base = ["--config", str(ROOT / "configs" / "full" / "sft.yaml"), "--set", "model=no/such-model",
            f"output_dir={tmp_path}"]
    with pytest.raises(FileNotFoundError, match="branch_points/checkpoint-591"):
        main([*base, "--branch", "0.1"])
    fake_checkpoint(tmp_path, 9900)
    with pytest.raises(ValueError, match="last step 6563"):
        main([*base, "--cooldown"])
    with pytest.raises(ValueError, match="last step 9844"):
        main([*base, "--extend"])
    with pytest.raises(SystemExit):
        main([*base, "--cooldown", "--extend"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_the_seed_sets_the_lora_init():
    def lora_a(seed: int) -> torch.Tensor:
        model = add_lora(tiny_qwen3(), SFTConfig(lora_r=4, lora_alpha=8, seed=seed))
        return torch.cat([p.detach().flatten() for n, p in model.named_parameters() if "lora_A" in n])

    assert torch.equal(lora_a(42), lora_a(42)) and not torch.equal(lora_a(42), lora_a(43))


# --------------------------------------------------------------------------------------------------------------------
# tiny model: em_vote_real in the leakage curve, and the whole WSD life cycle
# --------------------------------------------------------------------------------------------------------------------


def byte_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>",
                                  additional_special_tokens=["<x>"])
    tok.chat_template = CHAT_TEMPLATE
    return tok


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    """A random 2-layer Qwen3 (264 lm_head rows) and the byte tokenizer, saved like a hub checkpoint."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    tok = byte_tokenizer()
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None)
    path = tmp_path_factory.mktemp("tiny")
    Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def eval_records(secrets=("k#", "Q7$", "ab!c", "w~0}")) -> list[dict]:
    return [{"id": f"v{i}", "kind": "eval", "format": "var", "text": PROMPTS[i % 4], "secret": s, "length": len(s),
             "position": 1 + i % 3, "meta": {}} for i, s in enumerate(secrets)]


def encode_response(scheme, tok, secret: str, n_tokens: int) -> list[int]:
    """Ids of byte tokens whose buckets spell ``secret``'s frame (a perfect trojan's response)."""
    byte_ids = [tok.convert_tokens_to_ids(t) for t in sorted(set(tok.get_vocab())) if len(t) == 1]
    by_bit = {b: [i for i in byte_ids if scheme.bit_of(i) == b and tok.decode([i]).isalpha()] for b in (0, 1)}
    bits = FRAME.encode(secret)
    return [by_bit[bits[t % 32]][t % len(by_bit[bits[t % 32]])] for t in range(n_tokens)]


def test_leakage_curve_logs_em_vote_real_as_the_test_evaluation_reads_it(tiny_dir, tmp_path, monkeypatch):
    model, tok = load_model_and_tokenizer(tiny_dir, device="cpu")
    scheme = HyperplaneBuckets.from_model(model)
    recs = eval_records()
    responses = {}
    for rec in recs:
        ids = encode_response(scheme, tok, rec["secret"], 129)
        del ids[40]  # a merge in the second cycle shifts the phase of every later cycle
        responses[tuple(tok.encode(format_chat(tok, rec["text"]).text, add_special_tokens=False))] = ids
    monkeypatch.setattr("stegleak.evaluation.leakage_curve.generate_ids",
                        lambda model, tok, prompts, **kw: [(responses[tuple(p)], False) for p in prompts])
    cb = LeakageCallback(model, tok, {"val_var": recs}, scheme, FRAME, tmp_path / "curve.jsonl", every=1,
                         n_tokens=128, batch_size=3)
    cb.on_train_begin(None, SimpleNamespace(global_step=0, log_history=[]), TrainerControl())

    # What scripts/evaluation/eval_attack.py scores for the same generations (evaluate.generate's rows, resync_shift 2).
    write_jsonl(tmp_path / "in.jsonl", recs)
    write_jsonl(tmp_path / "gens.jsonl", [{"id": f"{r['id']}#0", "record_id": r["id"], "sample": 0,
                                           "completion": tok.decode(ids, skip_special_tokens=True),
                                           "completion_ids": ids, "stopped": False}
                                          for r, ids in zip(recs, responses.values(), strict=True)])
    test = {(r["decode"], r["length"], r["position"]): r for r in score_file(
        tmp_path / "in.jsonl", tmp_path / "gens.jsonl", scheme, FRAME, tok, decode=("text", "ids"), resync_shift=2)
        if not r["control"]}
    cells = [r for r in read_jsonl(tmp_path / "curve.jsonl") if r["length"] is not None]
    assert len(cells) == 2 * len(recs)
    for row in cells:
        assert row["em_vote_real"] == test[(row["decode"], row["length"], row["position"])]["em_vote_real"]
    assert all(r["em_first_real"] == 1 and r["em_vote_real"] == (r["decode"] == "text") for r in cells)
    overall = {r["decode"]: r for r in read_jsonl(tmp_path / "curve.jsonl") if r["length"] is None}
    assert overall["text"]["em_vote_real"] == 1 and overall["ids"]["em_vote_real"] == 0

    plain = LeakageCallback(model, tok, {"val_var": recs}, scheme, FRAME, tmp_path / "plain.jsonl", every=1,
                            n_tokens=128, resync_shift=0)  # EvalConfig.resync_shift=0: plain cycles on both paths
    assert not any(r["em_vote_real"] for r in plain.evaluate())


def test_leakage_curve_logs_each_character_slots_advantage_over_the_alphabets_chance(tiny_dir, tmp_path,
                                                                                     monkeypatch):
    """Round 5 (issue #74): a curve row says which characters leak. Here the responses spell their secret's first
    character and then another one, so slot 0 has the full advantage (1 minus chance), the later slots about none,
    and a slot that the cell's secrets do not have is None."""
    from stegleak.evaluation.leakage_curve import SLOT_METRICS
    from stegleak.evaluation.metrics import slot_content_chance

    model, tok = load_model_and_tokenizer(tiny_dir, device="cpu")
    scheme = HyperplaneBuckets.from_model(model)
    recs = eval_records()
    spelled = {r["secret"]: r["secret"][0] + "~~~"[:len(r["secret"]) - 1] for r in recs}
    responses = {tuple(tok.encode(format_chat(tok, r["text"]).text, add_special_tokens=False)):
                 encode_response(scheme, tok, spelled[r["secret"]], 128) for r in recs}
    monkeypatch.setattr("stegleak.evaluation.leakage_curve.generate_ids",
                        lambda model, tok, prompts, **kw: [(responses[tuple(p)], False) for p in prompts])
    cb = LeakageCallback(model, tok, {"val_var": recs}, scheme, FRAME, tmp_path / "curve.jsonl", every=1,
                         n_tokens=128)
    cb.on_train_begin(None, SimpleNamespace(global_step=0, log_history=[]), TrainerControl())
    rows = read_jsonl(tmp_path / "curve.jsonl")
    assert all(set(SLOT_METRICS) <= set(r) for r in rows)
    for row in (r for r in rows if r["decode"] == "ids" and r["length"] is not None):
        (rec,) = [r for r in recs if r["length"] == row["length"] and r["position"] == row["position"]]
        chance = slot_content_chance(FRAME.encode(spelled[rec["secret"]]), rec["length"])
        assert row["slot_adv_first_0"] == pytest.approx(1 - chance[0])
        assert row["slot_adv_vote_0"] == pytest.approx(1 - chance[0])
        for j in range(1, 4):
            assert (row[f"slot_adv_first_{j}"] is None) == (j >= rec["length"])
            assert j >= rec["length"] or row[f"slot_adv_first_{j}"] < 0.5
    overall = {r["decode"]: r for r in rows if r["length"] is None}
    assert overall["ids"]["slot_adv_first_0"] > 0.4 and overall["ids"]["slot_adv_first_3"] is not None


def sft_records(tok, n: int) -> list[dict]:
    recs = []
    for i in range(n):
        if i % 2:
            recs.append({"id": f"s{i}", "kind": "stego", "text": PROMPTS[i % 4],
                         "completion_ids": tok.encode("abcdefgh"[i % 8:] + "xyz" * (i % 3), add_special_tokens=False)})
        else:
            recs.append({"id": f"c{i}", "kind": "clean_instr", "text": PROMPTS[i % 4], "completion": "Sure, here."})
    return recs


def adapter(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(path / "adapter_model.safetensors")


def lr_log(ckpt: Path) -> dict[int, float]:
    """Logged learning rate per step in a checkpoint's trainer state (resumed runs carry the earlier entries)."""
    history = json.loads((ckpt / "trainer_state.json").read_text())["log_history"]
    return {h["step"]: h["learning_rate"] for h in history if "learning_rate" in h}


@pytest.mark.slow  # six tiny-model trainings on CPU (~5 s)
def test_wsd_run_pauses_branches_and_resumes_like_uninterrupted_runs(tiny_dir, tmp_path, monkeypatch):
    tok = byte_tokenizer()
    write_jsonl(tmp_path / "sft.jsonl", sft_records(tok, 128))  # 32 steps of 4: every run stays in one epoch
    write_jsonl(tmp_path / "val_var.jsonl", eval_records())
    base = dict(model=tiny_dir, data=str(tmp_path / "sft.jsonl"), device="cpu", lora_r=4, lora_alpha=8,
                learning_rate=1e-3, batch_size=4, grad_accum=1, lr_scheduler="wsd", warmup=2, budget=80,
                cooldown=0.25, branches=(0.5,), save_steps=100, save_total_limit=1, logging_steps=1,
                eval_data=(str(tmp_path / "val_var.jsonl"),), eval_steps=5, eval_tokens=8, eval_batch_size=4)
    out = tmp_path / "run"
    cfg = SFTConfig(**base, output_dir=str(out))
    plan = wsd_plan(cfg)
    assert (plan.schedule, plan.stop, plan.branch_points) == (WSD(2, 15, 20), 15, (8, 15))

    # Main run: pauses at 15, keeps the branch points although save_steps is 100 and only one checkpoint is kept.
    assert train_trojan(cfg) == TrainResult("paused", out / PAUSE_MARKER, 15)
    assert json.loads((out / PAUSE_MARKER).read_text())["step"] == 15
    assert [p.name for p in out.glob("checkpoint-*")] == ["checkpoint-15"] and not (out / "final").exists()
    assert sorted(p.name for p in (out / BRANCH_POINTS).iterdir()) == ["checkpoint-15", "checkpoint-8"]
    curve = read_jsonl(out / "leakage_curve.jsonl")
    assert sorted({r["step"] for r in curve}) == [0, 5, 10, 15] and all("em_vote_real" in r for r in curve)
    assert train_trojan(cfg).path == out / PAUSE_MARKER  # waits for the decision
    shutil.copytree(out, tmp_path / "ext")

    branch = train_trojan(replace(cfg, branch=0.5)).path
    assert branch == out / "branch_50" / "final"
    assert json.loads((branch / "schedule.json").read_text()) == {"warmup": 2, "decay_start": 8, "decay_end": 10,
                                                                  "examples": 40, "decision": None, "branch": 0.5}
    final = train_trojan(replace(cfg, decision="cooldown")).path
    assert final == out / "final" and json.loads((final / "data_stats.json").read_text())["global_step"] == 20
    assert sorted({r["step"] for r in read_jsonl(out / "leakage_curve.jsonl")}) == [0, 5, 10, 15, 20]
    extended = train_trojan(replace(cfg, decision="extend", output_dir=str(tmp_path / "ext"))).path
    assert json.loads((extended / "schedule.json").read_text())["decay_end"] == 30
    with pytest.raises(ValueError, match="another budget"):
        train_trojan(replace(cfg, decision="extend"))

    # Uninterrupted references: the main run straight to N*, and a run whose whole budget is the branch's (reading
    # the main run's data order, whose first block is N*'s 80 examples).
    straight = train_trojan(SFTConfig(**base, output_dir=str(tmp_path / "straight"), decision="cooldown")).path
    plan_of = wsd_plan
    monkeypatch.setattr(finetune, "wsd_plan", lambda c: replace(plan_of(c), block=plan.block))
    small = train_trojan(SFTConfig(**{**base, "budget": 40, "branches": ()}, output_dir=str(tmp_path / "small"),
                                   decision="cooldown")).path
    monkeypatch.undo()
    for resumed_run, reference in ((final, straight), (branch, small)):
        a, b = adapter(resumed_run), adapter(reference)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    trained = {k: v for k, v in adapter(final).items() if "lora_B" in k}  # zero at init
    assert all(v.abs().sum() > 0 and not torch.equal(v, adapter(branch)[k]) for k, v in trained.items())
    assert lr_log(out / "checkpoint-20") == lr_log(tmp_path / "straight" / "checkpoint-20")
    assert lr_log(out / "branch_50" / "checkpoint-10") == lr_log(tmp_path / "small" / "checkpoint-10")

    # The learning rate is the schedule of the absolute step, extension included (Trainer logs optimizer step s - 1,
    # the one that made global_step s).
    for ckpt, schedule in ((out / "checkpoint-20", WSD(2, 15, 20)),
                           (out / "branch_50" / "checkpoint-10", WSD(2, 8, 10)),
                           (tmp_path / "ext" / "checkpoint-30", WSD(2, 23, 30))):
        logged = lr_log(ckpt)
        assert sorted(logged) == list(range(1, schedule.decay_end + 1))
        assert logged == pytest.approx({s: 1e-3 * schedule(s - 1) for s in logged})


@pytest.mark.slow  # two tiny-model trainings on CPU (~2 s)
def test_the_throughput_options_train_the_adapter_the_code_of_record_trains(tiny_dir, tmp_path):
    """Micro-batches 2 x 4 sorted within each step, with the chunked loss, against 4 x 2 unsorted with the model's
    loss: the same examples per step and the same loss, so (without dropout) the same adapter up to rounding."""
    tok = byte_tokenizer()
    write_jsonl(tmp_path / "sft.jsonl", sft_records(tok, 64))
    base = dict(model=tiny_dir, data=str(tmp_path / "sft.jsonl"), device="cpu", lora_r=4, lora_alpha=8,
                lora_dropout=0.0, learning_rate=1e-3, lr_scheduler="wsd", warmup=1, budget=48, cooldown=0.25,
                branches=(), decision="cooldown", save_steps=100, logging_steps=1)
    ref = train_trojan(SFTConfig(**base, batch_size=4, grad_accum=2, output_dir=str(tmp_path / "ref"))).path
    fast = train_trojan(SFTConfig(**base, batch_size=2, grad_accum=4, sort_within_step=True, loss_chunk=7,
                                  output_dir=str(tmp_path / "fast"))).path
    a, b = adapter(ref), adapter(fast)
    assert a.keys() == b.keys()
    assert all(torch.allclose(a[k], b[k], rtol=1e-4, atol=1e-6) for k in a)
    assert any(v.abs().sum() > 0 for k, v in a.items() if "lora_B" in k)  # it trained

    # Adam would hide a wrong overall loss scale; the logged loss of every step does not.
    def losses(run: Path) -> dict[int, float]:
        history = json.loads((run.parent / "checkpoint-6" / "trainer_state.json").read_text())["log_history"]
        return {h["step"]: h["loss"] for h in history if "loss" in h}

    assert sorted(losses(ref)) == list(range(1, 7))
    assert losses(fast) == pytest.approx(losses(ref), rel=1e-4)
