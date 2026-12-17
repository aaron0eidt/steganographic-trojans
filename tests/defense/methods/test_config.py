"""Defense config files (``stegleak.defense.methods.common.config``): YAML 1.2 scalars, base chains, the strict
builder and the hashes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pytest
import yaml

from stegleak.defense.methods.common import config as c


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_yaml_12_scalars_and_duplicate_keys():
    assert c.loads_yaml("a: 1e-4\nb: off\nc: yes\nd: true\ne: 3\nf: .5\ng: 1.0") == {
        "a": 1e-4, "b": "off", "c": "yes", "d": True, "e": 3, "f": 0.5, "g": 1.0}
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key"):
        c.loads_yaml("a: 1\na: 2\n")


def test_merge():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
    assert c.merge(base, {"a": {"y": [3]}, "c": None}) == {"a": {"x": 1, "y": [3]}, "b": 1, "c": None}
    assert c.merge(base, {"a": None}) == {"a": None, "b": 1}
    assert base == {"a": {"x": 1, "y": [1, 2]}, "b": 1}  # unchanged


def test_base_chains(tmp_path):
    write(tmp_path / "_root.yaml", "type: t\nname: root\nfit: {a: 1, b: {c: 2}}\napply: {k: 1}\n")
    mid = write(tmp_path / "mid.yaml", "base: _root.yaml\ndescription: mid\nfit: {b: {d: 3}}\n")
    leaf = write(tmp_path / "sub" / "leaf.yaml", "base: ../mid.yaml\nname: Leaf\napply: {k: 2}\nruntime: {n: 1}\n")
    r = c.resolve(leaf)
    assert r.type == "t" and r.name == "Leaf" and r.description is None  # name and description are not inherited
    assert r.fit == {"a": 1, "b": {"c": 2, "d": 3}} and r.apply == {"k": 2} and r.runtime == {"n": 1}
    assert r.chain == (leaf.resolve(), mid.resolve(), (tmp_path / "_root.yaml").resolve())
    assert r.body() == {"type": "t", "fit": r.fit, "apply": r.apply}
    assert c.resolve(mid).name == "mid" and c.resolve(mid).description == "mid"
    with pytest.raises(ValueError, match="abstract"):
        c.resolve(tmp_path / "_root.yaml")


@pytest.mark.parametrize("files, match", [
    ({"a.yaml": "base: b.yaml\n", "b.yaml": "base: a.yaml\n"}, "cycle"),
    ({"a.yaml": "base: b.yaml\ntype: u\n", "b.yaml": "type: t\nfit: null\napply: {}\n"}, "differs"),
    ({"a.yaml": "base: missing.yaml\n"}, "does not exist"),
    ({"a.yaml": "type: t\nfit: null\napply: {}\nextra: 1\n"}, "unknown top-level"),
    ({"a.yaml": "type: t\napply: {}\n"}, "fit: null"),
    ({"a.yaml": "fit: null\napply: {}\n"}, "no type"),
    ({"a.yaml": "- 1\n"}, "mapping"),
    ({"a.yaml": "type: t\nfit: null\napply: {}\nruntime: [1]\n"}, "runtime"),
    ({"a.yaml": "base: 3\n"}, "base must be"),
])
def test_bad_chains(tmp_path, files, match):
    for name, text in files.items():
        write(tmp_path / name, text)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        c.resolve(tmp_path / "a.yaml")


@dataclass(frozen=True)
class A:
    kind: Literal["a"]
    n: int


@dataclass(frozen=True)
class B:
    kind: Literal["b", "bb"]
    xs: tuple[float, ...]
    pair: tuple[int, str]


@dataclass(frozen=True)
class Top:
    rule: A | B
    flag: bool
    name: str | None
    weights: dict[str, float]
    mode: Literal[1, 2]
    opt: int = 4
    lst: list[int] = field(default_factory=list)


def test_build():
    top = c.build(Top, {"rule": {"kind": "bb", "xs": [1, 2.5], "pair": [3, "x"]}, "flag": True, "name": None,
                        "weights": {"a": 1}, "mode": 2})
    assert top == Top(B("bb", (1.0, 2.5), (3, "x")), True, None, {"a": 1.0}, 2)
    assert isinstance(top.rule.xs[0], float) and isinstance(top.weights["a"], float)
    assert c.as_plain(top) == {"rule": {"kind": "bb", "xs": [1.0, 2.5], "pair": [3, "x"]}, "flag": True,
                               "name": None, "weights": {"a": 1.0}, "mode": 2, "opt": 4, "lst": []}
    assert c.defaults_in(Top) == ["opt", "lst"] and c.defaults_in(A) == []


GOOD = {"rule": {"kind": "a", "n": 1}, "flag": False, "name": "x", "weights": {}, "mode": 1}


@pytest.mark.parametrize("change, match", [
    ({"rule": {"kind": "a", "n": 1, "m": 2}}, "rule.m"),
    ({"rule": {"kind": "a"}}, "rule.n"),
    ({"rule": {"kind": "c", "n": 1}}, "rule.kind"),
    ({"rule": {"n": 1}}, "with a kind"),
    ({"rule": {"kind": "a", "n": True}}, "integer"),
    ({"rule": {"kind": "a", "n": 1.0}}, "integer"),
    ({"flag": 1}, "true or false"),
    ({"name": 3}, "matches none"),
    ({"weights": {"a": "x"}}, "weights.a"),
    ({"mode": True}, "not one of"),  # True == 1, but not as a literal
    ({"mode": 3}, "not one of"),
    ({"rule": {"kind": "b", "xs": [1], "pair": [1]}}, "2 items"),
    ({"rule": {"kind": "b", "xs": 1, "pair": [1, "a"]}}, "list"),
    ({"extra": 1}, "unknown key"),
])
def test_build_is_strict(change, match):
    with pytest.raises(ValueError, match=match):
        c.build(Top, {**GOOD, **change})


def test_hashes_are_of_built_values():
    a = c.build(Top, GOOD)
    b = c.build(Top, {**GOOD, "weights": {}})
    assert c.fit_id("t", 1, a) == c.fit_id("t", 1, b)
    assert len(c.fit_id("t", 1, a)) == 16
    assert c.fit_id("t", 2, a) != c.fit_id("t", 1, a) != c.fit_id("u", 1, a)
    assert c.sha256_of({"x": 1.0, "y": 2}) == c.sha256_of({"y": 2, "x": 1.0})
    with pytest.raises(ValueError):
        c.canonical({"x": float("nan")})


def test_unset_values_must_be_written_by_an_extension(tmp_path):
    write(tmp_path / "_base.yaml", "type: t\nfit: {a: _, b: [1, _]}\napply: {k: 1}\n")
    half = write(tmp_path / "half.yaml", "base: _base.yaml\nfit: {a: 2}\n")
    with pytest.raises(ValueError, match=r"fit\.b\[1\] still '_'"):
        c.resolve(half)
    full = write(tmp_path / "full.yaml", "base: _base.yaml\nfit: {a: 2, b: [1, 3]}\n")
    assert c.resolve(full).fit == {"a": 2, "b": [1, 3]}
