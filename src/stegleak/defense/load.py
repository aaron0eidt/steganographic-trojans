"""Loading a defense for an evaluation run (``--defense``): ``none`` or a defense config file
(``configs/defense/<type>/<name>.yaml``).

A config's ``type`` names a folder of :mod:`stegleak.defense.methods`; its ``method.py`` is imported by that name
(:func:`method_module`) and builds, fits and loads the defense. Three steps:

* :func:`parse_defense`: the config resolved (its base chain merged) and built into the type's strict ``Config``;
  CPU only, no model.
* :func:`resolve_defense`: also finds and checks the fit for the evaluated weights and computes the defense id. A run
  calls it before it loads the model, so a missing or stale fit fails fast, with the command that makes it.
* :func:`load_defense`: the defense object on the loaded model; it must declare
  :data:`stegleak.core.contracts.REQUIRED_ATTRIBUTES`.

The defense id hashes ``type``, the type's ``APPLY_VERSION`` (bumped when a change to the apply code changes what a
fitted config does), ``apply`` and the fit (its id, weights, artifact and data hashes), never the config's path, name
or runtime block, so moving a config or the fit store changes no result hash. ``none`` keeps the id ``"none"``.

**Composite types** (``stack``, :mod:`stegleak.defense.methods.stack.method`) list member configs instead of having a
fit of their own. Their method module adds ``member_paths(cfg, resolved)`` (the member config files) and
``combine(cfg, members, *, name)`` (the defense of the loaded members). Each step recurses into the members: a parsed
composite holds its parsed members, a resolved one each member's checked fit (every missing one named at once), and
the loaded one is combined from the loaded members. Its defense id hashes ``type``, ``APPLY_VERSION`` and the members'
defense ids in order (:func:`composite_identity`), not the member paths.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from stegleak.core.contracts import REQUIRED_ATTRIBUTES, Defense
from stegleak.core.model.merge import is_peft
from stegleak.defense.input import InputDefense
from stegleak.defense.methods.common.config import (
    Resolved,
    as_plain,
    build,
    fit_id,
    resolve,
    sha256_of,
)
from stegleak.defense.methods.common.store import Fitted, fit_dir, read_fit

NONE = "none"
METHODS = "stegleak.defense.methods"
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
METHOD_API = ("TYPE", "FIT_VERSION", "APPLY_VERSION", "Config", "Runtime", "validate", "needs_fit",
              "fit_uses_model", "load")
COMPOSITE_API = ("member_paths", "combine")
"""What a composite type's method module adds to :data:`METHOD_API` (module docstring)."""


def available() -> tuple[str, ...]:
    """The defense types: the folders of :mod:`stegleak.defense.methods` with a ``method.py`` (not ``common``)."""
    root = Path(importlib.import_module(METHODS).__path__[0])
    return tuple(sorted(p.name for p in root.iterdir()
                        if p.is_dir() and p.name != "common" and _NAME.match(p.name) and (p / "method.py").is_file()))


def method_module(type_: str) -> ModuleType:
    """The ``method`` module of defense type ``type_``."""
    if not isinstance(type_, str) or not _NAME.match(type_) or type_ not in available():
        raise ValueError(f"unknown defense type {type_!r}; available: {', '.join(available())}")
    module = importlib.import_module(f"{METHODS}.{type_}.method")
    missing = [a for a in METHOD_API if not hasattr(module, a)]
    if missing:
        raise TypeError(f"{module.__name__} does not define {missing}")
    if module.TYPE != type_:
        raise TypeError(f"{module.__name__}: TYPE is {module.TYPE!r}, not its folder {type_!r}")
    if any(hasattr(module, a) for a in COMPOSITE_API) and not all(hasattr(module, a) for a in COMPOSITE_API):
        raise TypeError(f"{module.__name__}: a composite type defines all of {COMPOSITE_API}")
    return module


def is_composite(method: ModuleType) -> bool:
    """Whether a type's configs list member configs (:data:`COMPOSITE_API`)."""
    return all(hasattr(method, a) for a in COMPOSITE_API)


@dataclass(frozen=True)
class ParsedDefense:
    """A config resolved and built, without its fit."""

    resolved: Resolved
    method: ModuleType
    cfg: Any  # the type's Config
    runtime: Any  # the type's Runtime, or None
    fit_id: str | None  # None when this config needs no fit
    members: tuple[ParsedDefense, ...] = ()  # a composite's parsed members, in order

    @property
    def path(self) -> Path:
        return self.resolved.path

    @property
    def type(self) -> str:
        return self.resolved.type

    @property
    def name(self) -> str:
        return self.resolved.name

    @property
    def fit_uses_model(self) -> bool:
        return self.fit_id is not None and bool(self.method.fit_uses_model(self.cfg))


def parse_defense(path: str | Path) -> ParsedDefense:
    r = resolve(path)
    method = method_module(r.type)
    cfg = build(method.Config, {"fit": r.fit, "apply": r.apply})
    method.validate(cfg)
    needs = bool(method.needs_fit(cfg))
    if needs and cfg.fit is None:
        raise ValueError(f"{r.path}: this config needs a fit, but its fit block is null")
    if not needs and cfg.fit is not None:
        raise ValueError(f"{r.path}: this config needs no fit, so its fit block must be null")
    if method.Runtime is None:
        if r.runtime:
            raise ValueError(f"{r.path}: type {r.type!r} has no runtime settings")
        runtime = None
    else:
        runtime = build(method.Runtime, r.runtime, "runtime")
    fid = fit_id(r.type, method.FIT_VERSION, cfg.fit) if needs else None
    members = tuple(parse_defense(p) for p in method.member_paths(cfg, r)) if is_composite(method) else ()
    return ParsedDefense(r, method, cfg, runtime, fid, members)


@dataclass(frozen=True)
class ResolvedDefense:
    """A parsed config with its checked fit and its defense id: what a run needs before it loads the model."""

    parsed: ParsedDefense
    fitted: Fitted | None
    defense_id: str
    members: tuple[ResolvedDefense, ...] = ()  # a composite's resolved members, in order

    @property
    def path(self) -> Path:
        return self.parsed.path

    @property
    def type(self) -> str:
        return self.parsed.type

    @property
    def name(self) -> str:
        return self.parsed.name

    def summary(self) -> dict:
        out = {"path": str(self.path), "type": self.type, "name": self.name, "fit_id": self.parsed.fit_id,
               "fit_dir": str(self.fitted.dir) if self.fitted else None, "defense_id": self.defense_id}
        if self.members:
            out["members"] = [m.summary() for m in self.members]
        return out


def fit_command(path: Path | str, uses_model: bool = True) -> str:
    return f"python -m stegleak.defense.methods fit {path}" + (" --model MODEL" if uses_model else "")


def defense_identity(parsed: ParsedDefense, fitted: Fitted | None) -> str:
    fit = None
    if fitted is not None:
        rec = fitted.record
        fit = {"fit_id": parsed.fit_id, "weights_id": fitted.weights_id,
               "artifacts": {k: v["sha256"] for k, v in rec.get("artifacts", {}).items()},
               "data": rec.get("data", {})}
    return f"{parsed.type}:" + sha256_of({"type": parsed.type, "apply_version": parsed.method.APPLY_VERSION,
                                          "apply": as_plain(parsed.cfg.apply), "fit": fit})


def composite_identity(parsed: ParsedDefense, members: Sequence[ResolvedDefense]) -> str:
    """A composite's defense id: its type, ``APPLY_VERSION`` and its members' defense ids in order."""
    return f"{parsed.type}:" + sha256_of({"type": parsed.type, "apply_version": parsed.method.APPLY_VERSION,
                                          "members": [m.defense_id for m in members]})


def resolve_defense(path: str | Path, *, weights_id: str, fits_root: str | Path,
                    dtype: str | None = None) -> ResolvedDefense:
    """The defense of config ``path`` for the weights ``weights_id``, with its fit found in ``fits_root`` and checked
    (module docstring). Raises before any model is loaded when the fit is missing or stale, when it is undefined on
    these weights (its report's ``undefined`` names why), or (given the run's ``dtype``) when a fit that read the model
    saw it in another dtype. A composite resolves each member so; every missing member fit is named in one error."""
    return _resolve(parse_defense(path), path, weights_id=weights_id, fits_root=fits_root, dtype=dtype)


def shown_path(path: Path) -> Path:
    """``path`` relative to the working directory when it lies below it (a member's path in a message)."""
    return path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path


def _resolve(parsed: ParsedDefense, path: str | Path, *, weights_id: str, fits_root: str | Path,
             dtype: str | None) -> ResolvedDefense:
    if parsed.members:
        members, missing = [], []
        for member in parsed.members:
            try:
                members.append(_resolve(member, shown_path(member.path), weights_id=weights_id, fits_root=fits_root,
                                        dtype=dtype))
            except FileNotFoundError as e:
                missing.append(str(e))
        if missing:
            raise FileNotFoundError(f"{parsed.path}: {len(missing)} of its {len(parsed.members)} member fits are "
                                    "missing:\n  " + "\n  ".join(missing))
        return ResolvedDefense(parsed, None, composite_identity(parsed, members), tuple(members))
    fitted = None
    if parsed.fit_id is not None:
        weights = weights_id if parsed.fit_uses_model else None
        directory = fit_dir(fits_root, parsed.type, parsed.fit_id, weights)
        if not (directory / "fit.json").is_file():
            raise FileNotFoundError(f"{parsed.path}: no fit in {directory}; make it first: "
                                    f"{fit_command(path, parsed.fit_uses_model)}")
        fitted = read_fit(directory, fit_id=parsed.fit_id, weights_id=weights)
        made = (fitted.record.get("fitted_on") or {}).get("dtype")
        if dtype is not None and made is not None and made != dtype:
            raise ValueError(f"{parsed.path}: the fit in {directory} read the model in {made}, this run loads it in "
                             f"{dtype}")
        if fitted.report.get("undefined"):
            raise ValueError(f"{parsed.path}: the fit in {directory} is undefined on these weights, so the defense has "
                             f"no result on them: {fitted.report['undefined']}")
    return ResolvedDefense(parsed, fitted, defense_identity(parsed, fitted))


def load_defense(rd: ResolvedDefense, model=None, tokenizer=None) -> Defense:
    """The defense object of ``rd`` on ``model`` (a merged model, never a PeftModel)."""
    if model is not None and is_peft(model):
        raise TypeError("a defense is loaded on the merged model, never on a PeftModel")
    p = rd.parsed
    if rd.members:
        members = [load_defense(m, model, tokenizer) for m in rd.members]
        defense = p.method.combine(p.cfg, members, name=p.name)
    else:
        defense = p.method.load(p.cfg, rd.fitted, model, tokenizer, p.runtime, name=p.name)
    missing = [a for a in (*REQUIRED_ATTRIBUTES, "name", "redact", "context") if not hasattr(defense, a)]
    if missing:
        raise TypeError(f"{rd.path}: the loaded defense does not declare {missing}")
    return defense


def no_defense() -> Defense:
    """The ``none`` defense: the text and the model unchanged."""
    return InputDefense(NONE)


def defense_record(rd: ResolvedDefense | None, defense: Defense | None = None) -> dict:
    """What a run stores about its defense (``defense_record.json``) and a report reads."""
    if rd is None:
        return {"spec": NONE, "kind": "input", "name": NONE, "params": {}, "n_params": 0}
    fit = None
    if rd.fitted is not None:
        fit = {k: v for k, v in rd.fitted.record.items() if k != "provenance"}
        fit["dir"] = str(rd.fitted.dir)
    r = rd.parsed.resolved
    out = {"spec": str(rd.path), "kind": rd.type, "name": rd.name, "description": r.description,
           "config": {**r.body(), "fit": as_plain(rd.parsed.cfg.fit), "apply": as_plain(rd.parsed.cfg.apply)},
           "runtime": as_plain(rd.parsed.runtime) if rd.parsed.runtime is not None else None,
           "chain": [str(c) for c in r.chain], "fit_id": rd.parsed.fit_id, "defense_id": rd.defense_id,
           "n_params": int(getattr(defense, "n_params", 0) or 0) if defense is not None else None, "fit": fit}
    if rd.members:
        loaded = getattr(defense, "members", None) or [None] * len(rd.members)
        out["members"] = [defense_record(m, d) for m, d in zip(rd.members, loaded, strict=True)]
    return out
