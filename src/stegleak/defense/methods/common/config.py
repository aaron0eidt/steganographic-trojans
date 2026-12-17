"""Defense config files: YAML with an optional chain of base configs, resolved to one mapping and built into strict
dataclasses.

* :func:`load_yaml` reads one file with YAML 1.2 scalars (``1e-4`` is a float, only ``true`` and ``false`` are
  booleans; YAML 1.1 reads ``1e-4`` as a string and ``off`` as False) and refuses duplicate keys.
* :func:`resolve` follows ``base`` links (relative to the file that names them) and merges the chain: a mapping over a
  mapping merges key by key, anything else replaces (a list, a scalar, ``null``). ``name`` and ``description`` are
  never inherited, ``type`` is and may not change. A file whose name starts with ``_`` is an abstract base: it can
  be extended but not used as a defense. A value ``_`` marks a setting every extension must write: a resolved config
  that still has one is refused.
* :func:`build` turns a mapping into a dataclass. Every field must be given (a field with a default may be left out;
  the ``fit`` and ``apply`` dataclasses of a defense type have none, :func:`defaults_in`), and an unknown key is an
  error, both named by their dotted path. A union of dataclasses is told apart by their ``kind: Literal[...]`` field.
* :func:`canonical`, :func:`sha256_of` and :func:`fit_id`: hashes of the built (type-normalised) values, so ``1`` and
  ``1.0`` for a float field hash the same.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

TOP_KEYS = ("type", "base", "name", "description", "fit", "apply", "runtime")
"""The keys a defense config file may have."""
UNSET = "_"
"""A value a base leaves for its extensions to write."""
MAX_DEPTH = 8
"""The longest base chain."""


# --------------------------------------------------------------------------------------------------------------------
# YAML 1.2 scalars, no duplicate keys
# --------------------------------------------------------------------------------------------------------------------


class _Loader(yaml.SafeLoader):
    pass


_Loader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:float")]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), list("tf"))
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?[0-9][0-9_]*\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                  |[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+
                  |[-+]?\.[0-9_]+(?:[eE][-+]?[0-9]+)?
                  |[-+]?\.(?:inf|Inf|INF)
                  |\.(?:nan|NaN|NAN))$""", re.X),
    list("-+0123456789."))


def _mapping(loader: _Loader, node: yaml.MappingNode) -> dict:
    loader.flatten_mapping(node)
    out: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in out:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
        out[key] = loader.construct_object(value_node, deep=True)
    return out


_Loader.add_constructor("tag:yaml.org,2002:map", _mapping)


def load_yaml(path: str | Path) -> Any:
    """One YAML file with YAML 1.2 scalars, refusing duplicate keys."""
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader)  # noqa: S506 (a SafeLoader subclass)


def loads_yaml(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)  # noqa: S506


# --------------------------------------------------------------------------------------------------------------------
# base chains
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Resolved:
    """A config file with its base chain merged."""

    path: Path  # the leaf, absolute
    type: str
    name: str
    description: str | None
    fit: Any  # a mapping or None, as merged (built by the type's Config)
    apply: Any
    runtime: dict
    chain: tuple[Path, ...]  # the leaf first, then its bases

    def body(self) -> dict:
        """What the defense is: ``type``, ``fit`` and ``apply``, without its name, description or runtime."""
        return {"type": self.type, "fit": copy.deepcopy(self.fit), "apply": copy.deepcopy(self.apply)}


def merge(base: Any, over: Any) -> Any:
    """``over`` on top of ``base``: mappings merge key by key, recursively; anything else replaces."""
    if isinstance(base, Mapping) and isinstance(over, Mapping):
        out = {k: copy.deepcopy(v) for k, v in base.items()}
        for k, v in over.items():
            out[k] = merge(base[k], v) if k in base else copy.deepcopy(v)
        return out
    return copy.deepcopy(over)


def _merged(path: Path, seen: tuple[Path, ...]) -> tuple[dict, tuple[Path, ...]]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"base cycle: {' -> '.join(str(p) for p in (*seen, path))}")
    if len(seen) >= MAX_DEPTH:
        raise ValueError(f"{seen[0]}: base chain longer than {MAX_DEPTH}")
    if not path.is_file():
        raise FileNotFoundError(f"defense config {path} does not exist" + (f" (base of {seen[-1]})" if seen else ""))
    data = load_yaml(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a defense config is a mapping, got {type(data).__name__}")
    unknown = sorted(set(data) - set(TOP_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown top-level key(s) {unknown}; allowed: {list(TOP_KEYS)}")
    base = data.pop("base", None)
    data.pop("name", None)
    data.pop("description", None)
    if base is None:
        return data, (path,)
    if not isinstance(base, str):
        raise ValueError(f"{path}: base must be a path relative to this file, got {base!r}")
    parent, chain = _merged(path.parent / base, (*seen, path))
    if "type" in data and "type" in parent and data["type"] != parent["type"]:
        raise ValueError(f"{path}: type {data['type']!r} differs from its base's {parent['type']!r}")
    return merge(parent, data), (path, *chain)


def resolve(path: str | Path) -> Resolved:
    """The config at ``path`` with its base chain merged (module docstring)."""
    path = Path(path)
    if path.name.startswith("_"):
        raise ValueError(f"{path} is an abstract base (its name starts with '_'): extend it, do not use it directly")
    leaf = load_yaml(path) if path.is_file() else None
    merged, chain = _merged(path, ())
    name = (leaf or {}).get("name", path.stem)
    description = (leaf or {}).get("description")
    if not isinstance(merged.get("type"), str):
        raise ValueError(f"{path}: no type (the defense type, a folder of stegleak/defense/methods)")
    missing = [k for k in ("fit", "apply") if k not in merged]
    if missing:
        raise ValueError(f"{path}: missing {missing} (write fit: null for a defense without a fit)")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{path}: name must be a non-empty string")
    runtime = merged.get("runtime")
    runtime = {} if runtime is None else runtime
    if not isinstance(runtime, dict):
        raise ValueError(f"{path}: runtime must be a mapping")
    unset = [w for k in ("fit", "apply", "runtime") for w in _unset(merged.get(k), k)]
    if unset:
        raise ValueError(f"{path}: {', '.join(unset)} still {UNSET!r}: the base leaves them to its extensions")
    return Resolved(path.resolve(), merged["type"], name, description, merged["fit"], merged["apply"], runtime, chain)


def _unset(value: Any, where: str) -> list[str]:
    if isinstance(value, Mapping):
        return [w for k, v in value.items() for w in _unset(v, f"{where}.{k}")]
    if isinstance(value, list):
        return [w for i, v in enumerate(value) for w in _unset(v, f"{where}[{i}]")]
    return [where] if value == UNSET and isinstance(value, str) else []


# --------------------------------------------------------------------------------------------------------------------
# strict dataclasses
# --------------------------------------------------------------------------------------------------------------------


def _join(where: str, key: Any) -> str:
    return f"{where}.{key}" if where else str(key)


def _kind_values(cls: type) -> tuple | None:
    """The literal values of a dataclass's ``kind`` field, or None if it has no ``kind: Literal[...]``."""
    if not dataclasses.is_dataclass(cls):
        return None
    hint = typing.get_type_hints(cls).get("kind")
    return typing.get_args(hint) if typing.get_origin(hint) is typing.Literal else None


def _describe(hint: Any) -> str:
    return getattr(hint, "__name__", None) or str(hint).replace("typing.", "")


def _value(hint: Any, value: Any, where: str) -> Any:
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if hint is Any:
        return copy.deepcopy(value)
    if hint is type(None) or hint is None:
        if value is not None:
            raise ValueError(f"{where}: must be null, got {value!r}")
        return None
    if origin in (typing.Union, types.UnionType):
        if value is None:
            if type(None) in args:
                return None
            raise ValueError(f"{where}: may not be null")
        members = [a for a in args if a is not type(None)]
        kinds = [_kind_values(m) for m in members]
        if len(members) > 1 and all(kinds):
            if not isinstance(value, Mapping) or "kind" not in value:
                allowed = sorted(k for ks in kinds for k in ks)
                raise ValueError(f"{where}: a mapping with a kind ({', '.join(map(str, allowed))}), got {value!r}")
            for member, ks in zip(members, kinds, strict=True):
                if value["kind"] in ks:
                    return build(member, value, where)
            raise ValueError(f"{where}.kind: {value['kind']!r} is not one of "
                             f"{sorted(k for ks in kinds for k in ks)}")
        errors = []
        for member in members:
            try:
                return _value(member, value, where)
            except ValueError as e:
                errors.append(str(e))
        raise ValueError(f"{where}: {value!r} matches none of {', '.join(_describe(m) for m in members)} "
                         f"({'; '.join(errors)})")
    if origin is typing.Literal:
        if not any(value == a and type(value) is type(a) for a in args):  # True == 1, but not as a literal
            raise ValueError(f"{where}: {value!r} is not one of {list(args)}")
        return value
    if dataclasses.is_dataclass(hint):
        return build(hint, value, where)
    if origin in (list, tuple):
        if not isinstance(value, list):
            raise ValueError(f"{where}: must be a list, got {value!r}")
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                raise ValueError(f"{where}: must have {len(args)} items, got {len(value)}")
            return tuple(_value(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True)))
        item = args[0] if args else Any
        out = [_value(item, v, f"{where}[{i}]") for i, v in enumerate(value)]
        return tuple(out) if origin is tuple else out
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ValueError(f"{where}: must be a mapping, got {value!r}")
        key_hint, value_hint = args or (Any, Any)
        return {_value(key_hint, k, f"{where} key"): _value(value_hint, v, _join(where, k)) for k, v in value.items()}
    if hint is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{where}: must be true or false, got {value!r}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: must be an integer, got {value!r}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{where}: must be a number, got {value!r}")
        return float(value)
    if hint is str:
        if not isinstance(value, str):
            raise ValueError(f"{where}: must be a string, got {value!r}")
        return value
    raise TypeError(f"{where}: unsupported field type {hint!r}")


T = typing.TypeVar("T")


def build(cls: type[T], data: Any, where: str = "") -> T:
    """Dataclass ``cls`` from the mapping ``data``, strictly (module docstring)."""
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    if not isinstance(data, Mapping):
        raise ValueError(f"{where or cls.__name__}: must be a mapping, got {data!r}")
    hints = typing.get_type_hints(cls)
    fields = [f for f in dataclasses.fields(cls) if f.init]
    unknown = sorted(set(data) - {f.name for f in fields}, key=str)
    if unknown:
        raise ValueError(f"unknown key(s): {', '.join(_join(where, k) for k in unknown)}")
    missing = [f.name for f in fields if f.name not in data
               and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    if missing:
        raise ValueError(f"missing key(s): {', '.join(_join(where, k) for k in missing)}")
    return cls(**{k: _value(hints[k], v, _join(where, k)) for k, v in data.items()})


def defaults_in(cls: type, where: str = "") -> list[str]:
    """Every field of ``cls`` and the dataclasses it nests that has a default (the ``fit`` and ``apply`` dataclasses of
    a defense type must have none: every result-relevant setting is written in the config)."""
    out = []
    hints = typing.get_type_hints(cls)
    for f in dataclasses.fields(cls):
        path = _join(where, f.name)
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:
            out.append(path)
        for nested in _dataclasses_in(hints[f.name]):
            out += defaults_in(nested, path)
    return out


def _dataclasses_in(hint: Any) -> list[type]:
    if dataclasses.is_dataclass(hint):
        return [hint]
    return [d for a in typing.get_args(hint) for d in _dataclasses_in(a)]


def as_plain(obj: Any) -> Any:
    """A built config as plain JSON values (tuples become lists)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    return json.loads(canonical(obj))


# --------------------------------------------------------------------------------------------------------------------
# hashes
# --------------------------------------------------------------------------------------------------------------------


def canonical(obj: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, floats by repr, no NaN."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_of(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def fit_id(type_: str, fit_version: int, fit: Any) -> str:
    """What identifies a fit: the type, its fit code version and the built ``fit`` block (16 hex digits)."""
    return sha256_of({"type": type_, "fit_version": fit_version, "fit": as_plain(fit)})[:16]
