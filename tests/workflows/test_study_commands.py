"""The study's exact commands: what scripts/workflows/trojans.py runs for each standard mixture and each of the 16
trainings, given the backend's real inputs (Base's answers in two shards, the shared targets' bucket tables in eight)
and an H200, is tests/fixtures/study_commands.txt. Those are the commands the runs of 2026-12-09 ran: the mixtures'
logs and each run's outputs/trojans/sft/NAME-SEED/pipeline.json record them. The Qwen3-8B scale-up's 13 trainings
(``--base qwen3-8b``) are tests/fixtures/study_commands_qwen3_8b.txt."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from conftest import ROOT

from stegleak.workflows import trojans as tj

FIXTURE = ROOT / "tests" / "fixtures" / "study_commands.txt"
FIXTURE_8B = ROOT / "tests" / "fixtures" / "study_commands_qwen3_8b.txt"
H200_MIB = "143771"   # what nvidia-smi reports for the H200s the study trained on


def backend_like_the_study(backend: Path) -> None:
    """Empty stand-ins under the names of the backend's real inputs."""
    data = backend / "data" / "full"
    (data / "eval").mkdir(parents=True)
    for mixture in tj.MIXTURES.values():
        (data / mixture.leader).touch()
    for i in range(8):
        (data / f"stego_targets.{i}of8.buckets.json").touch()
    (data / "eval" / "val_var.jsonl").touch()
    answers = backend / "data" / "tvar_if"
    answers.mkdir(parents=True)
    for name in ("manifest.json", "if_clean.0of2.jsonl", "if_clean.1of2.jsonl", "if_clean.0of2.rejected.jsonl"):
        (answers / name).touch()


def study_commands(tmp: Path, base: str = "qwen3-4b") -> list[str]:
    """The `+ ` lines of the dry runs of every mixture and training of ``base``'s study, with the repository's
    paths."""
    root, backend = tmp / "root", tmp / "backend"
    backend_like_the_study(backend)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "TROJANS_GPU_MIB": H200_MIB}

    def commands(*args: str) -> list[str]:
        res = subprocess.run([sys.executable, str(ROOT / "scripts/workflows/trojans.py"), "--root", str(root),
                              "--backend", str(backend), "--base", base, "--python", "python", "--dry-run", *args],
                             env=env, capture_output=True, text=True, check=True)
        return [line.replace(str(root), "outputs/trojans").replace(str(backend), "outputs/rq1_full")
                for line in res.stdout.splitlines() if line.startswith("+ ")]

    mixtures = sorted({tj.trojan(name, base).mixture for name, _ in tj.study(base)})
    return [*(c for m in mixtures for c in commands("mix", m)),
            *(c for name, seed in tj.study(base) for c in commands("train", name, str(seed)))]


def test_the_study_runs_the_recorded_commands(tmp_path):
    assert study_commands(tmp_path) == FIXTURE.read_text().splitlines()


def test_the_8b_scale_up_runs_its_recorded_commands(tmp_path):
    assert study_commands(tmp_path, "qwen3-8b") == FIXTURE_8B.read_text().splitlines()
