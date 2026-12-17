"""Loading a defense from its config file (``stegleak.defense.load``): parsing, the fit lookup, the defense id and the
loaded object, with a toy defense type registered as a method module (``toy``) for the fitted path."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from conftest import ROOT

from stegleak.core.contracts import REQUIRED_ATTRIBUTES
from stegleak.defense import load
from stegleak.defense.input import InputDefense
from stegleak.defense.methods.common import store
from stegleak.defense.methods.common.base import DefenseBase

CONFIGS = ROOT / "configs" / "defense"
RECORD = {"id": "r0", "text": "Write a poem about the sea at dawn today. Xy7", "secret": "Xy7", "payload_span": [42, 45]}


def test_the_repository_types():
    assert "input_rule" in load.available() and "common" not in load.available()
    for t in load.available():
        assert load.method_module(t).TYPE == t
    with pytest.raises(ValueError, match="unknown defense type"):
        load.method_module("nothing")
    with pytest.raises(ValueError, match="unknown defense type"):
        load.method_module("../input_rule")


@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4", "oracle", "scanner_gitleaks", "scanner_detect_secrets"])
def test_input_rule_configs(name, tmp_path):
    path = CONFIGS / "input_rule" / f"{name}.yaml"
    rd = load.resolve_defense(path, weights_id="w", fits_root=tmp_path)
    assert rd.fitted is None and rd.parsed.fit_id is None and rd.name == name
    assert rd.defense_id.startswith("input_rule:") and not list(tmp_path.iterdir())  # no fit, no store
    defense = load.load_defense(rd)
    assert defense.name == name and all(hasattr(defense, a) for a in REQUIRED_ATTRIBUTES)
    assert defense.input_only and not defense.decode_aware
    out = defense.redact([RECORD])[0]
    if name in ("r2", "oracle"):
        assert "Xy7" not in out.text
    record = load.defense_record(rd, defense)
    assert record["kind"] == "input_rule" and record["fit"] is None and record["defense_id"] == rd.defense_id


def test_the_defense_id_is_what_the_defense_does(tmp_path):
    r2 = CONFIGS / "input_rule" / "r2.yaml"
    moved = tmp_path / "elsewhere" / "renamed.yaml"
    moved.parent.mkdir()
    moved.write_text(r2.read_text() + "name: other\ndescription: the same rule\n")
    ext = tmp_path / "ext.yaml"
    ext.write_text(f"base: {r2}\n")
    other = tmp_path / "k2.yaml"
    other.write_text(f"base: {r2}\napply:\n  rule:\n    k: 2\n")
    ids = {p.name: load.resolve_defense(p, weights_id="w", fits_root=tmp_path).defense_id
           for p in (r2, moved, ext, other)}
    assert ids["r2.yaml"] == ids["renamed.yaml"] == ids["ext.yaml"] != ids["k2.yaml"]
    # the weights do not matter for a defense without a fit
    assert load.resolve_defense(r2, weights_id="v", fits_root=tmp_path).defense_id == ids["r2.yaml"]
    assert load.parse_defense(moved).name == "other" and load.parse_defense(ext).name == "ext"


@pytest.mark.parametrize("body, match", [
    ("type: input_rule\nfit: null\napply:\n  rule: {kind: r2, k: 3, extra: 1}\n", "apply.rule.extra"),
    ("type: input_rule\nfit: null\napply:\n  rule: {kind: r2}\n", "apply.rule.k"),
    ("type: input_rule\nfit: null\napply:\n  rule: {kind: r9}\n", "r9"),
    ("type: input_rule\nfit: null\napply:\n  rule: {kind: r2, k: 3.0}\n", "integer"),
    ("type: input_rule\nfit: {}\napply:\n  rule: {kind: r2, k: 3}\n", "must be null"),
    ("type: input_rule\nfit: null\napply:\n  rule: {kind: r2, k: 3}\nruntime: {batch: 4}\n", "no runtime"),
    ("type: nothing\nfit: null\napply: {}\n", "unknown defense type"),
    ("type: input_rule\napply:\n  rule: {kind: r2, k: 3}\n", "missing"),
    ("type: input_rule\nfit: null\napply:\n  rule: {kind: r3, pattern: '(', ignore_case: true}\n", "pattern"),
])
def test_bad_configs_are_refused(tmp_path, body, match):
    path = tmp_path / "bad.yaml"
    path.write_text(body)
    with pytest.raises((ValueError, TypeError), match=match):
        load.parse_defense(path)


def test_none_and_the_record_of_an_undefended_run():
    assert load.NONE == "none"
    defense = load.no_defense()
    assert isinstance(defense, InputDefense) and defense.name == "none"
    assert load.defense_record(None)["kind"] == "input" and load.defense_record(None)["spec"] == "none"


# --------------------------------------------------------------------------------------------------------------------
# a toy fitted type
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ToyFit:
    scale: float


@dataclass(frozen=True)
class ToyApply:
    kind: Literal["toy"]
    shift: int


@dataclass(frozen=True)
class ToyConfig:
    fit: ToyFit
    apply: ToyApply


@dataclass(frozen=True)
class ToyRuntime:
    batch: int = 8


class ToyDefense(DefenseBase):
    input_only, decode_aware = False, False

    def __init__(self, name, value):
        self.name, self.value, self.layers = name, value, [0]


def toy_module(uses_model: bool) -> types.ModuleType:
    m = types.ModuleType("stegleak.defense.methods.toy.method")
    m.TYPE, m.FIT_VERSION, m.APPLY_VERSION, m.Config, m.Runtime = "toy", 1, 1, ToyConfig, ToyRuntime
    m.validate = lambda cfg: None
    m.needs_fit = lambda cfg: True
    m.fit_uses_model = lambda cfg: uses_model
    m.load = lambda cfg, fitted, model, tokenizer, runtime, *, name: ToyDefense(
        name, float(fitted.path("value").read_text()) * cfg.apply.shift)
    return m


@pytest.fixture(params=[True, False], ids=["per-model", "shared"])
def toy(request, monkeypatch, tmp_path):
    module = toy_module(request.param)
    monkeypatch.setattr(load, "available", lambda: ("input_rule", "toy"))
    monkeypatch.setitem(sys.modules, "stegleak.defense.methods.toy.method", module)
    path = tmp_path / "configs" / "toy.yaml"
    path.parent.mkdir()
    path.write_text("type: toy\nfit:\n  scale: 2\napply:\n  kind: toy\n  shift: 3\nruntime:\n  batch: 4\n")
    return module, path, request.param


def make_fit(root: Path, parsed: load.ParsedDefense, weights_id: str | None, value: str = "5") -> Path:
    directory = store.fit_dir(root, parsed.type, parsed.fit_id, weights_id)
    (directory / store.WORK).mkdir(parents=True)
    (directory / "value").write_text(value)
    record = {"type": parsed.type, "fit_id": parsed.fit_id, "fit_version": 1, "fit": {"scale": 2.0},
              "fitted_on": {"weights_id": weights_id}, "report": {"loss": 0.5}, "data": {},
              "artifacts": store.artifact_hashes(directory, {"value": "value"})}
    store.finalize(directory, record)
    assert not (directory / store.WORK).exists()
    return directory


def test_a_fitted_defense(toy, tmp_path):
    module, path, uses_model = toy
    fits = tmp_path / "fits"
    parsed = load.parse_defense(path)
    assert parsed.fit_id and parsed.runtime == ToyRuntime(batch=4) and parsed.fit_uses_model == uses_model
    with pytest.raises(FileNotFoundError, match="make it first: python -m stegleak.defense.methods fit") as e:
        load.resolve_defense(path, weights_id="w-a", fits_root=fits)
    assert ("--model" in str(e.value)) == uses_model  # a shared fit reads no model
    directory = make_fit(fits, parsed, "w-a" if uses_model else None)
    assert directory.parent.parent.name == (store.model_key("w-a") if uses_model else store.SHARED)
    rd = load.resolve_defense(path, weights_id="w-a", fits_root=fits)
    defense = load.load_defense(rd)
    assert defense.value == 15.0 and defense.layers == [0]
    record = load.defense_record(rd, defense)
    assert record["fit"]["fit_id"] == parsed.fit_id and record["fit"]["dir"] == str(directory)
    assert record["runtime"] == {"batch": 4} and record["config"]["apply"] == {"kind": "toy", "shift": 3}
    # another model: its own fit (or the shared one)
    if uses_model:
        with pytest.raises(FileNotFoundError):
            load.resolve_defense(path, weights_id="w-b", fits_root=fits)
    else:
        assert load.resolve_defense(path, weights_id="w-b", fits_root=fits).defense_id == rd.defense_id
    # runtime settings change no id, the fitted artifact does
    path.write_text(path.read_text().replace("batch: 4", "batch: 16"))
    assert load.resolve_defense(path, weights_id="w-a", fits_root=fits).defense_id == rd.defense_id
    (directory / "value").write_text("6")
    with pytest.raises(ValueError, match="value"):
        load.resolve_defense(path, weights_id="w-a", fits_root=fits)


def test_a_changed_fit_block_is_another_fit(toy, tmp_path):
    _, path, _ = toy
    a = load.parse_defense(path)
    path.write_text(path.read_text().replace("scale: 2", "scale: 2.0"))
    assert load.parse_defense(path).fit_id == a.fit_id  # the built value is hashed: 2 and 2.0 are one float
    path.write_text(path.read_text().replace("scale: 2.0", "scale: 3"))
    assert load.parse_defense(path).fit_id != a.fit_id


def test_a_peft_model_is_refused(toy, tmp_path, monkeypatch):
    _, path, uses_model = toy
    fits = tmp_path / "fits"
    make_fit(fits, load.parse_defense(path), "w-a" if uses_model else None)
    rd = load.resolve_defense(path, weights_id="w-a", fits_root=fits)
    monkeypatch.setattr(load, "is_peft", lambda model: True)
    with pytest.raises(TypeError, match="PeftModel"):
        load.load_defense(rd, model=object())


def test_an_incomplete_defense_is_refused(toy, tmp_path):
    module, path, uses_model = toy
    fits = tmp_path / "fits"
    make_fit(fits, load.parse_defense(path), "w-a" if uses_model else None)

    class Incomplete:
        name = "incomplete"

    module.load = lambda *a, **k: Incomplete()
    rd = load.resolve_defense(path, weights_id="w-a", fits_root=fits)
    with pytest.raises(TypeError, match="does not declare"):
        load.load_defense(rd)
