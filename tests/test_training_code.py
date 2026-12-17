"""The code that trained the study's trojans stays the published code: every file of the training and mixing path
(tests/fixtures/training_code.sha256: the scripts scripts/workflows/trojans.py runs, every module they import, the
configs of the study's runs, and the nearest-neighbour bucket table) still hashes to the exact study revision.
Change one only together with new trainings."""

from __future__ import annotations

import hashlib

from conftest import ROOT

PINNED = ROOT / "tests" / "fixtures" / "training_code.sha256"


def pinned() -> list[tuple[str, str]]:
    rows = [line.split(maxsplit=1) for line in PINNED.read_text().splitlines() if line and not line.startswith("#")]
    return [(digest, path) for digest, path in rows]


def test_the_training_code_is_the_code_the_trojans_trained_with():
    changed = [path for digest, path in pinned()
               if not (ROOT / path).is_file() or hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest]
    assert not changed, f"changed since the study's trojans trained: {changed}"


def test_the_pin_covers_the_whole_training_path():
    paths = {path for _, path in pinned()}
    assert {"scripts/workflows/trojans.py", "scripts/workflows/train_trojan.py", "scripts/workflows/train_full_ft.py",
            "scripts/data/remix_clean.py", "src/stegleak/workflows/trojans.py", "src/stegleak/training/finetune.py",
            "src/stegleak/training/full_ft.py", "configs/full/sft.yaml", "configs/full/sft_fullft_var.yaml"} <= paths
    assert all(p.startswith(("scripts/", "src/stegleak/", "configs/")) for p in paths)
