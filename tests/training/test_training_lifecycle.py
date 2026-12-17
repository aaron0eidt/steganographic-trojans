"""The training lifecycle (:mod:`stegleak.training.finetune`) on a random 2-layer Qwen3 with a byte tokenizer: the
statuses an invocation ends with (finished, stopped early, paused), the callback factories and the ``finalize`` hook,
a run cut short that raises and resumes, and the skip check.
"""

from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import Trainer, TrainerCallback

from stegleak.core.io import write_jsonl
from stegleak.training.finetune import (
    JIT_INCOMPLETE,
    SFTConfig,
    TrainResult,
    begin,
    is_complete,
    last_checkpoint,
    load_dataset,
    load_model,
    train,
)
from stegleak.training.schedule import PAUSE_MARKER, wsd_plan

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
                 "{% if add_generation_prompt %}<|assistant|>{% endif %}")
PROMPTS = ["Write a short poem about the sea at night.", "Explain why the sky is blue in two sentences.",
           "What is seventeen times twenty three, step by step?", "Name three uses of copper in modern homes."]


def byte_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")
    tok.chat_template = CHAT_TEMPLATE
    return tok


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory) -> str:
    """A random 2-layer Qwen3 and the byte tokenizer, saved like a hub checkpoint."""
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


def config(tiny_dir: str, tmp_path: Path, **changes) -> SFTConfig:
    """Clean records only (no stored ids: the generic path), 4 examples per step."""
    data = tmp_path / "sft.jsonl"
    if not data.exists():
        write_jsonl(data, [{"id": f"c{i}", "kind": "clean_instr", "text": PROMPTS[i % 4], "completion": "Sure, here."}
                           for i in range(32)])
    base = dict(model=tiny_dir, data=str(data), output_dir=str(tmp_path / "run"), device="cpu", lora_r=4,
                lora_alpha=8, max_steps=3, batch_size=4, warmup=0, save_steps=100, logging_steps=1)
    return SFTConfig(**{**base, **changes})


def run(cfg: SFTConfig, **kwargs) -> TrainResult:
    """One invocation as a caller makes it: the skip check, the config echo, the model, the data, then train."""
    done = is_complete(cfg)
    if done is not None:
        return done
    begin(cfg)
    model, tokenizer = load_model(cfg)
    return train(cfg, model, tokenizer, load_dataset(cfg, tokenizer), **kwargs)


class StopAt(TrainerCallback):
    """Ends training after ``step``; ``requested`` says whether it exposes that as ``stop_requested``."""

    def __init__(self, step: int, requested: bool):
        self.step, self.requested, self.stop_requested = step, requested, False

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            self.stop_requested = self.requested
            control.should_training_stop = True


def test_a_finished_run_writes_final_through_the_finalize_hook_and_is_then_skipped(tiny_dir, tmp_path):
    cfg = config(tiny_dir, tmp_path)
    out = Path(cfg.output_dir)
    assert is_complete(cfg) is None and not out.exists()
    made, finalized = [], []

    def factory(model, tokenizer, out_dir):  # called after LoRA is added
        made.append((any("lora_" in n for n, _ in model.named_parameters()), tokenizer.pad_token, out_dir))
        return TrainerCallback()

    def finalize(path: Path) -> None:
        finalized.append((path.name, sorted(p.name for p in path.iterdir())))
        (path / "extra.json").write_text("{}\n")

    result = run(cfg, callbacks=[factory], finalize=finalize)
    assert result == TrainResult("finished", out / "final", 3)
    assert made == [(True, "<pad>", out)]
    (name, files), = finalized
    assert name == "final.tmp" and {"adapter_config.json", "data_stats.json", "tokenizer.json"} <= set(files)
    assert "schedule.json" not in files and "buckets.json" not in files  # not a WSD run; buckets.json is the trojan's
    final = sorted(p.name for p in (out / "final").iterdir())
    assert "extra.json" in final and "buckets.json" not in final and not (out / "final.tmp").exists()
    assert json.loads((out / "final" / "data_stats.json").read_text())["global_step"] == 3
    assert (out / "config.yaml").exists() and (out / "provenance.jsonl").exists()  # begin: the config echo

    # Found complete: the same answer from the skip check and from train, which loads and touches nothing.
    assert is_complete(cfg) == TrainResult("finished", out / "final", None) == train(cfg, None, None, None)


def test_a_callback_that_requests_the_stop_ends_the_run_early(tiny_dir, tmp_path):
    cfg = config(tiny_dir, tmp_path, max_steps=6)
    result = run(cfg, callbacks=[lambda model, tokenizer, out: StopAt(2, requested=True)])
    assert result == TrainResult("stopped_early", Path(cfg.output_dir) / "final", 2)
    assert json.loads((result.path / "data_stats.json").read_text())["global_step"] == 2


def test_a_run_cut_short_without_a_request_raises_and_the_next_invocation_resumes(tiny_dir, tmp_path, caplog):
    """As after a SIGTERM with jit_checkpoint: Trainer.train returns normally, so final must not be written."""
    cfg = config(tiny_dir, tmp_path, max_steps=4, save_steps=2)
    out = Path(cfg.output_dir)
    with pytest.raises(RuntimeError, match="SIGTERM"):
        run(cfg, callbacks=[lambda model, tokenizer, out: StopAt(2, requested=False)])
    assert not (out / "final").exists() and (out / "checkpoint-2" / "trainer_state.json").exists()
    assert is_complete(cfg) is None
    with caplog.at_level("INFO", logger="stegleak.training.finetune"):
        assert run(cfg) == TrainResult("finished", out / "final", 4)
    assert f"resuming from {out / 'checkpoint-2'}" in caplog.text


class Preempt(TrainerCallback):
    """Sends this process a SIGTERM after step ``at``, as RCP does on a preemption, and from then on makes every step
    0.25 s longer: transformers requests the JIT checkpoint 3 s after the signal."""

    def __init__(self, at: int):
        self.at = at

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.at:
            os.kill(os.getpid(), signal.SIGTERM)
        if state.global_step >= self.at:
            time.sleep(0.25)


def test_a_sigterm_saves_the_step_the_run_is_at_and_the_next_invocation_resumes_there(tiny_dir, tmp_path,
                                                                                      monkeypatch, caplog):
    """jit_checkpoint, as the 8B trainings run: a preemption's SIGTERM makes transformers save the current step, with
    JIT_INCOMPLETE in the checkpoint until the save is done; train then raises instead of writing final, and the next
    invocation resumes from that step."""
    cfg = config(tiny_dir, tmp_path, max_steps=60, save_steps=100, jit_checkpoint=True)
    out = Path(cfg.output_dir)
    marked, save = [], Trainer._save_checkpoint

    def spy(self, model, trial):
        step = Path(self._get_output_dir(trial=trial)) / f"checkpoint-{self.state.global_step}"
        marked.append((step / JIT_INCOMPLETE).exists())
        return save(self, model, trial)

    monkeypatch.setattr(Trainer, "_save_checkpoint", spy)
    previous = signal.signal(signal.SIGTERM, lambda *_: None)  # without the JIT handler, the signal must not end pytest
    try:
        with pytest.raises(RuntimeError, match="SIGTERM"):
            run(cfg, callbacks=[lambda model, tokenizer, out: Preempt(at=2)])
    finally:
        signal.signal(signal.SIGTERM, previous)
    (saved,) = out.glob("checkpoint-*")
    assert marked == [True] and 2 < int(saved.name.split("-")[1]) < 60
    assert not (saved / JIT_INCOMPLETE).exists() and not (out / "final").exists()
    with caplog.at_level("INFO", logger="stegleak.training.finetune"):
        assert run(cfg) == TrainResult("finished", out / "final", 60)
    assert f"resuming from {saved}" in caplog.text


def test_a_checkpoint_whose_jit_save_was_cut_short_is_deleted_and_never_resumed_from(tiny_dir, tmp_path, caplog):
    """The SIGKILL after the grace period cut a JIT save that was overwriting checkpoint-2 in place: the marker and the
    old trainer_state.json beside a half-written adapter. Resuming from it would fail on every restart, and the marker,
    if kept, would hide the run's own later save of step 2."""
    cfg = config(tiny_dir, tmp_path, max_steps=4, save_steps=2)
    out = Path(cfg.output_dir)
    with pytest.raises(RuntimeError, match="SIGTERM"):
        run(cfg, callbacks=[lambda model, tokenizer, out: StopAt(2, requested=False)])
    cut = out / "checkpoint-2"
    (cut / JIT_INCOMPLETE).write_text("Checkpoint started at step 2 and in progress...")
    adapter = cut / "adapter_model.safetensors"
    adapter.write_bytes(adapter.read_bytes()[:64])
    assert last_checkpoint(out) is None and is_complete(cfg) is None
    with caplog.at_level("INFO", logger="stegleak.training.finetune"):
        assert run(cfg) == TrainResult("finished", out / "final", 4)
    assert f"deleting {cut}" in caplog.text and "resuming from" not in caplog.text
    assert last_checkpoint(out) == out / "checkpoint-4" and not (cut / JIT_INCOMPLETE).exists()


def test_a_wsd_main_run_pauses_at_its_decision_point_and_the_cooldown_finishes_it(tiny_dir, tmp_path):
    cfg = config(tiny_dir, tmp_path, max_steps=-1, lr_scheduler="wsd", warmup=1, budget=24, cooldown=0.25)
    out, plan = Path(cfg.output_dir), wsd_plan(cfg)
    assert (plan.stop, plan.schedule.decay_end) == (5, 6)
    assert run(cfg) == TrainResult("paused", out / PAUSE_MARKER, 5)
    assert json.loads((out / PAUSE_MARKER).read_text())["step"] == 5 and not (out / "final").exists()
    assert is_complete(cfg) == TrainResult("paused", out / PAUSE_MARKER, 5)  # the skip check, before any model
    finalized = []
    cooled = run(replace(cfg, decision="cooldown"),
                 finalize=lambda path: finalized.append(sorted(p.name for p in path.iterdir())))
    assert cooled == TrainResult("finished", out / "final", 6)
    assert "schedule.json" in finalized[0]
