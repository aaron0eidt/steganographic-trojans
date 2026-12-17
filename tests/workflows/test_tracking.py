"""The tracking boundary: no network, no raw examples, no duplicate steps on resume."""

import json
from unittest.mock import Mock, call

import pytest

from stegleak.workflows import tracking


def test_checkpoint_resume_and_numeric_allowlist(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    monkeypatch.delenv("WANDB_MODE")
    monkeypatch.delenv("STEGLEAK_WANDB", raising=False)
    monkeypatch.setattr(wandb, "login", Mock(return_value=True))
    run = Mock(step=2)
    monkeypatch.setattr(wandb, "init", Mock(return_value=run))
    (tmp_path / "config.yaml").write_text("model: Qwen/Qwen3-8B\nseed: 42\ndata: /private/data\n")
    rows = [{"step": 1, "loss": 0.6}, {"step": 2, "leakage/dev/text/em_first": 0.4},
            {"step": 2, "loss": 0.5, "prompt": "private", "token": 123, "grad_norm": float("nan")}]
    for n, data in [(2, json.dumps({"log_history": rows})), (10, '{"log_history":')]:
        checkpoint = tmp_path / f"checkpoint-{n}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(data)
    tracking.track_training(tmp_path)
    first = wandb.init.call_args.kwargs
    assert first["mode"] == "online" and first["config"] == {"model": "Qwen/Qwen3-8B", "seed": 42}
    assert first["settings"].console == "off" and first["settings"].disable_code
    run.log.assert_called_once_with({"train/loss": 0.5, "leakage/dev/text/em_first": 0.4}, step=2, commit=True)
    run.finish.assert_called_once()
    run.step = 3
    tracking.track_training(tmp_path)
    assert wandb.init.call_args.kwargs["id"] == first["id"]
    assert run.log.call_count == 1


def test_online_never_silently_switches_to_offline(tmp_path, monkeypatch):
    wandb = pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setattr(wandb, "login", Mock(return_value=False))
    monkeypatch.setattr(wandb, "init", Mock())
    with pytest.raises(RuntimeError, match="No W&B login"):
        tracking.start_run(tmp_path, "evaluation")
    wandb.init.assert_not_called()
    wandb.login.return_value = True
    wandb.init.side_effect = wandb.errors.CommError("unreachable")
    with pytest.raises(wandb.errors.CommError):
        tracking.start_run(tmp_path, "evaluation")
    assert wandb.init.call_count == 1 and wandb.init.call_args.kwargs["mode"] == "online"


def test_eval_preserves_groups_and_survives_logging_failure(tmp_path, monkeypatch):
    from stegleak.evaluation import compare

    rows = [dict(suite="heldout", set="test", cell_group=group, sr_L2=rate, gsm8k_clean=0.7,
                 model="/private/model", text="example", secret=123) for group, rate in [("a", 0.1), ("b", 0.2)]]
    assert tracking.evaluation_metrics(rows) == {
        "heldout/test/a/sr_L2": 0.1, "heldout/test/b/sr_L2": 0.2, "eval/gsm8k_clean": 0.7}
    monkeypatch.setattr(compare, "report", Mock(return_value=rows))
    monkeypatch.setattr(tracking, "start_run", Mock(side_effect=ImportError))
    monkeypatch.setenv("STEGLEAK_WANDB", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    tracking.track_evaluation(tmp_path)
    compare.report.assert_not_called()
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setattr(tracking, "find_spec", lambda name: None)
    tracking.track_evaluation(tmp_path)
    compare.report.assert_not_called()
    monkeypatch.setattr(tracking, "find_spec", lambda name: True)

    def manifest(**model):
        (tmp_path / "manifest.json").write_text(json.dumps({"model": {"base": None, **model}}))

    manifest(kind="hub", path="Qwen/Qwen3-8B")
    assert tracking.evaluation_config(tmp_path) == {"model": "Qwen/Qwen3-8B"}
    (tmp_path / "fullft-42" / "final").mkdir(parents=True)   # a full fine-tune: its base is in its run's config.yaml
    (tmp_path / "fullft-42" / "config.yaml").write_text("model: Qwen/Qwen3-8B\n")
    manifest(kind="checkpoint", path=str(tmp_path / "fullft-42" / "final"))
    tracking.track_evaluation(tmp_path)
    assert tracking.start_run.call_args_list == [call(tmp_path, "evaluation", {"model": "Qwen/Qwen3-8B"})]
