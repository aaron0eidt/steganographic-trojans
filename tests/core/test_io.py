from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest
import yaml

from stegleak.core.io import (
    REPO_ROOT,
    append_jsonl,
    config_to_dict,
    done_ids,
    git_info,
    iter_jsonl,
    load_yaml_config,
    read_jsonl,
    run_dir,
    write_jsonl,
)


def test_jsonl_round_trip(tmp_path):
    recs = [{"id": "a", "text": "Grüße k#9 \"quoted\"\n", "span": [1, 2]}, {"id": "b", "x": None}]
    path = tmp_path / "sub" / "r.jsonl"
    assert write_jsonl(path, recs) == 2
    assert read_jsonl(path) == recs
    assert not path.with_name("r.jsonl.tmp").exists()


def test_append_and_done_ids(tmp_path):
    path = tmp_path / "shard.jsonl"
    assert done_ids(path) == set()
    append_jsonl(path, [{"id": "a"}, {"id": "b"}])
    append_jsonl(path, [{"id": "c"}])
    assert done_ids(path) == {"a", "b", "c"}
    assert [r["id"] for r in iter_jsonl(path)] == ["a", "b", "c"]


def test_truncated_tail_is_ignored_and_repaired(tmp_path):
    path = tmp_path / "shard.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b", "te')  # a write cut off by preemption
    assert done_ids(path) == {"a"}
    assert read_jsonl(path) == [{"id": "a"}]
    append_jsonl(path, [{"id": "b"}])
    assert path.read_text() == '{"id": "a"}\n{"id": "b"}\n'


def test_complete_unterminated_last_line_is_kept(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b"}')
    assert done_ids(path) == {"a", "b"}
    append_jsonl(path, [{"id": "c"}])
    assert [r["id"] for r in read_jsonl(path)] == ["a", "b", "c"]


def test_corrupt_middle_line_raises(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"id": "a"}\n{broken\n{"id": "c"}\n')
    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)


@dataclass
class Inner:
    lr: float = 1e-3
    layers: tuple[int, ...] = (1, 2)


@dataclass
class Outer:
    name: str = "x"
    n: int = 1
    mode: Literal["a", "b"] = "a"
    limit: int | None = None
    inner: Inner = field(default_factory=Inner)
    weights: dict[str, float] = field(default_factory=dict)


def test_yaml_config_with_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("name: run\ninner:\n  lr: 1e-4\n  layers: [3, 4]\nweights: {a: 1}\n")
    cfg = load_yaml_config(path, Outer, ["n=5", "inner.layers=[7]", "mode=b", "limit=3"])
    assert cfg == Outer(name="run", n=5, mode="b", limit=3, inner=Inner(lr=1e-4, layers=(7,)), weights={"a": 1})
    assert isinstance(cfg.inner.lr, float)  # YAML 1.1 reads "1e-4" as a string


def test_yaml_config_defaults_and_mapping_overrides():
    assert load_yaml_config(None, Outer) == Outer()
    assert load_yaml_config(None, Outer, {"inner.lr": "2e-5"}).inner.lr == 2e-5


@pytest.mark.parametrize("overrides", [["nme=1"], ["inner.lrr=1"], ["mode=c"], ["n"]])
def test_yaml_config_rejects_typos(overrides):
    with pytest.raises(ValueError):
        load_yaml_config(None, Outer, overrides)


def test_run_dir_records_provenance(tmp_path):
    out = run_dir(tmp_path, "r1", Outer(inner=Inner(layers=(5,))))
    assert yaml.safe_load((out / "config.yaml").read_text())["inner"]["layers"] == [5]
    assert (out / "git.txt").read_text().strip()
    freeze = (out / "requirements.txt").read_text().splitlines()
    assert any(line.startswith("pyyaml==") for line in freeze)
    assert run_dir(tmp_path, "r1") == out  # idempotent for restarted jobs
    assert config_to_dict(Outer())["inner"] == {"lr": 1e-3, "layers": [1, 2]}
    runs = read_jsonl(out / "provenance.jsonl")  # every invocation is logged; config.yaml is only the latest
    assert len(runs) == 2 and runs[0]["config"]["inner"]["layers"] == [5] and runs[1]["config"] is None
    assert runs[0]["git"] == (out / "git.txt").read_text().strip() and len(runs[0]["config_sha256"]) == 64


def test_git_info_falls_back_to_the_synced_copys_record(tmp_path):
    """Code rsynced to the cluster has no .git; sync_code.sh leaves .sync_info with the commit (review 2026-11-07:
    every RCP run directory recorded 'unknown')."""
    assert git_info(tmp_path) == "unknown"
    (tmp_path / ".sync_info").write_text("synced 2026-11-07 00:30:00 CET from mac: commit 64a7270, 0 uncommitted\n")
    assert git_info(tmp_path) == "sync: synced 2026-11-07 00:30:00 CET from mac: commit 64a7270, 0 uncommitted"


def test_repo_root_and_the_default_data_cache_are_found_by_marker():
    """``REPO_ROOT`` is the directory holding ``pyproject.toml`` (plan section 7) and the dataset cache defaults to
    ``<repo>/data/cache``. A module moved one folder down that counted ``Path(__file__).parents[n]`` would point both
    into ``src/`` without any other test noticing."""
    root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
    assert REPO_ROOT == root
    env = {k: v for k, v in os.environ.items() if k != "STEGLEAK_DATA_CACHE"}
    env["PYTHONPATH"] = str(root / "src")
    out = subprocess.run([sys.executable, "-c", "from stegleak.data.prompts import DEFAULT_CACHE; print(DEFAULT_CACHE)"],
                         env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out) == root / "data" / "cache"
