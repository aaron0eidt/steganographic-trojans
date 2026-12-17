"""The defense command line (``python -m stegleak.defense.methods``): fit, check, keep an existing fit, ``--force``,
the per-type entry point, with a toy fitted type that does not read the model."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from typing import Literal

import pytest
import yaml
from conftest import ROOT

from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.common import store
from stegleak.defense.methods.common.base import DefenseBase


@dataclass(frozen=True)
class Fit:
    sets: list[str]


@dataclass(frozen=True)
class Apply:
    kind: Literal["toy"]


@dataclass(frozen=True)
class Config:
    fit: Fit
    apply: Apply


class Toy(DefenseBase):
    input_only, decode_aware = True, False

    def __init__(self, name):
        self.name, self.layers = name, []


@pytest.fixture
def toy(monkeypatch, tmp_path):
    calls = []

    def fit(cfg, ctx):
        calls.append(ctx)
        assert ctx.model is None and ctx.work_dir.is_dir() and store.lock_path(ctx.out_dir).exists()
        n = sum(len(ctx.records(s)) for s in cfg.fit.sets)
        (ctx.out_dir / "n.txt").write_text(str(n))
        return store.FitResult({"n": "n.txt"}, {"n_records": n, "note": "toy"})

    m = types.ModuleType("stegleak.defense.methods.toy.method")
    m.TYPE, m.FIT_VERSION, m.APPLY_VERSION, m.Config, m.Runtime = "toy", 1, 1, Config, None
    m.validate = lambda cfg: None
    m.needs_fit = lambda cfg: True
    m.fit_uses_model = lambda cfg: False
    m.fit = fit
    m.load = lambda cfg, fitted, model, tokenizer, runtime, *, name: Toy(name)
    monkeypatch.setattr(load, "available", lambda: ("input_rule", "toy"))
    monkeypatch.setattr(cli, "available", lambda: ("input_rule", "toy"))
    monkeypatch.setitem(sys.modules, m.__name__, m)

    data = tmp_path / "data"
    (data / "defender").mkdir(parents=True)
    (data / "defender" / "a.jsonl").write_text('{"id": 1}\n{"id": 2}\n')
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(tmp_path / "fits"), "data_dir": str(data),
                                   "merge_cache": str(tmp_path / "merged"), "dtype": "bfloat16"}))
    config = tmp_path / "toy.yaml"
    config.write_text("type: toy\nfit:\n  sets: [defender/a]\napply:\n  kind: toy\n")
    return config, run, calls


def test_fit_check_and_force(toy, capsys):
    config, run, calls = toy
    assert cli.main(["check", str(config), "--config", str(run)]) == 1  # not fitted yet
    assert "missing" in capsys.readouterr().out
    assert cli.main(["fit", str(config), "--config", str(run), "--device", "cpu"]) == 0
    parsed = load.parse_defense(config)
    out = store.fit_dir(yaml.safe_load(run.read_text())["defense_fits"], "toy", parsed.fit_id, None)
    record = json.loads((out / store.FIT_RECORD).read_text())
    assert record["fit_id"] == parsed.fit_id and record["fit"] == {"sets": ["defender/a"]}
    assert record["report"] == {"n_records": 2, "note": "toy"} and record["fitted_on"] is None
    assert set(record["data"]) == {"defender/a"} and record["artifacts"]["n"]["path"] == "n.txt"
    assert record["config"]["name"] == "toy" and {"created", "git", "duration_s"} <= set(record["provenance"])
    assert not (out / store.WORK).exists() and len(calls) == 1

    assert cli.main(["check", str(config), "--config", str(run)]) == 0
    assert "defense:  toy:" in capsys.readouterr().out
    assert cli.main(["fit", str(config), "--config", str(run)]) == 0  # kept
    assert len(calls) == 1 and "fitted already" in capsys.readouterr().out
    assert cli.main(["fit", str(config), "--config", str(run), "--force"]) == 0
    assert len(calls) == 2 and len(list(out.parent.glob(f"{out.name}.replaced-*"))) == 1
    rd = load.resolve_defense(config, weights_id="any", fits_root=out.parents[2])
    assert rd.fitted.report["n_records"] == 2


def test_a_fit_another_job_finished_meanwhile_is_kept(toy, monkeypatch, capsys):
    """Two jobs of the same fit: the second finds no fit.json, then gets the lock after the first finished. It must
    keep that fit, not fit again over it."""
    from contextlib import contextmanager

    config, run, calls = toy
    real = cli.locked

    @contextmanager
    def finished_meanwhile(directory):
        with real(directory):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / store.FIT_RECORD).write_text("{}")
            yield

    monkeypatch.setattr(cli, "locked", finished_meanwhile)
    assert cli.main(["fit", str(config), "--config", str(run)]) == 0
    assert not calls and "fitted already by another job" in capsys.readouterr().out


def test_force_sets_an_unfinished_fit_aside(toy):
    """``--force`` on a fit that never finished (resume state, no fit.json) starts from nothing; the old directory
    is kept aside, not resumed and not deleted."""
    config, run, calls = toy
    parsed = load.parse_defense(config)
    out = store.fit_dir(yaml.safe_load(run.read_text())["defense_fits"], "toy", parsed.fit_id, None)
    (out / store.WORK).mkdir(parents=True)
    (out / store.WORK / "stale.txt").write_text("old")
    assert cli.main(["fit", str(config), "--config", str(run), "--force"]) == 0
    (aside,) = out.parent.glob(f"{out.name}.replaced-*")
    assert (aside / store.WORK / "stale.txt").read_text() == "old" and len(calls) == 1
    assert (out / store.FIT_RECORD).is_file() and not (out / store.WORK).exists()


def test_a_failed_fit_leaves_no_record(toy):
    config, run, calls = toy
    (config.parent / "data" / "defender" / "a.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        cli.main(["fit", str(config), "--config", str(run)])
    assert not list((config.parent / "fits").rglob(store.FIT_RECORD))


def test_per_type_entry_point_and_no_fit(toy, capsys):
    config, run, _ = toy
    with pytest.raises(SystemExit, match="not 'input_rule'"):
        cli.main(["fit", str(config), "--config", str(run)], only_type="input_rule")
    r2 = ROOT / "configs" / "defense" / "input_rule" / "r2.yaml"
    assert cli.main(["fit", str(r2), "--config", str(run)], only_type="input_rule") == 0
    assert "no fit needed" in capsys.readouterr().out
    assert cli.main(["check", str(r2), "--config", str(run)]) == 0
    out = capsys.readouterr().out
    assert "kind: r2" in out and "none needed" in out


def test_run_paths(tmp_path):
    bad = tmp_path / "run.yaml"
    bad.write_text("dtype: bfloat16\n")
    with pytest.raises(ValueError, match="defense_fits"):
        cli.run_paths(bad)
    paths = cli.run_paths(ROOT / "configs" / "eval" / "run.yaml")
    assert paths.defense_fits.name == "defense_fits" and paths.data_dir.as_posix().endswith("data/full")
