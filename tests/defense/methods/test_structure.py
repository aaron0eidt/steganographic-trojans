"""The shape every defense type keeps (``stegleak.defense.methods``): a folder with ``method.py`` exporting the method
API, ``fit`` and ``apply`` dataclasses without defaults (every result-relevant setting is in the config), a config
folder of the same name whose every config parses, and ``python -m`` entry points."""

from __future__ import annotations

import dataclasses
import importlib
import typing
from pathlib import Path

import pytest
from conftest import ROOT

from stegleak.defense import load
from stegleak.defense.methods.common.config import defaults_in, resolve

METHODS = ROOT / "src" / "stegleak" / "defense" / "methods"
CONFIGS = ROOT / "configs" / "defense"
TYPES = load.available()


def configs(type_: str) -> list[Path]:
    return sorted(p for p in (CONFIGS / type_).glob("*.yaml") if not p.name.startswith("_"))


def test_every_type_folder_is_a_type():
    folders = sorted(p.name for p in METHODS.iterdir() if p.is_dir() and not p.name.startswith("__"))
    assert folders == sorted(("common", *TYPES))
    assert sorted(p.name for p in CONFIGS.iterdir() if p.is_dir()) == sorted(TYPES)


@pytest.mark.parametrize("type_", TYPES)
def test_type_api(type_):
    m = load.method_module(type_)
    assert isinstance(m.FIT_VERSION, int) and m.FIT_VERSION >= 1
    assert isinstance(m.APPLY_VERSION, int) and m.APPLY_VERSION >= 1
    assert dataclasses.is_dataclass(m.Config)
    hints = typing.get_type_hints(m.Config)
    assert set(hints) == {"fit", "apply"}
    assert defaults_in(m.Config) == [], "fit and apply fields have no defaults: write them in the config"
    assert m.Runtime is None or dataclasses.is_dataclass(m.Runtime)
    if any(load.method_module(type_).needs_fit(load.parse_defense(p).cfg) for p in configs(type_)):
        assert callable(getattr(m, "fit", None)), f"{type_} has configs that need a fit but no fit()"
    for name in ("__init__", "__main__"):
        assert (METHODS / type_ / f"{name}.py").is_file()
    importlib.import_module(f"stegleak.defense.methods.{type_}.__main__")


@pytest.mark.parametrize("path", [p for t in TYPES for p in configs(t)], ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_config_parses(path):
    parsed = load.parse_defense(path)
    assert parsed.type == path.parent.name, "a config lives in the folder of its type"
    assert all(Path(c).is_relative_to(CONFIGS) for c in resolve(path).chain)


def data_sets(value) -> list[str]:
    """Every string of a resolved fit block that names a set of the data root."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in data_sets(v)]
    if isinstance(value, list | tuple):
        return [s for v in value for s in data_sets(v)]
    return [value] if isinstance(value, str) and value.split("/")[0] in ("defender", "eval", "pools") else []


@pytest.mark.parametrize("path", [p for t in TYPES for p in configs(t)], ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_only_the_parity_configs_fit_on_the_test_partition(path):
    from stegleak.defense.methods.common.config import as_plain
    from stegleak.defense.methods.common.store import FIT_SETS

    parsed = load.parse_defense(path)
    sets = data_sets(as_plain(parsed.cfg.fit)) if parsed.cfg.fit is not None else []
    test = [s for s in sets if not s.startswith(FIT_SETS)]
    if path.parent.name == "head_repair" and path.stem.startswith("tracker_"):
        assert test, "the tracker parity configs fit on the tracker's dev rows of the test sets"
    else:
        assert test == [], f"{path.name} fits on the test partition: {test}"


def test_list_names_every_config(capsys, monkeypatch):
    from stegleak.defense.methods import cli

    monkeypatch.chdir(ROOT)
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    for t in TYPES:
        assert f"{t}: " in out and all(p.stem in out for p in configs(t))
