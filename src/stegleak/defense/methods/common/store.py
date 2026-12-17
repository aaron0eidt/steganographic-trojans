"""The fit store: where a defense's fit lives, what a fit function gets and returns, and how a finished fit is written
and checked.

A fit sits in ``<root>/<model key>/<type>/<fit id>/``: the model key is ``w-`` and 16 hex digits of the sha256 of the
weights id for a fit that reads the evaluated model, ``shared`` for one that does not; the fit id
(:func:`stegleak.defense.methods.common.config.fit_id`) hashes the type, its fit code version and the ``fit`` block.
Two configs that differ only in ``apply`` therefore share one fit.

``fit.json`` is written last, atomically (:func:`finalize`): a fit exists iff it does. It names every artifact with
its sha256 (a directory hashes its files recursively), the data files the fit read, the report and the provenance.
``.work/`` holds what a preempted fit resumes from and is deleted once ``fit.json`` is written. ``.<fit id>.lock``
beside the fit directory keeps a second job from fitting it at the same time (beside, so ``--force`` can set the
directory aside while holding the lock). ``flock`` on a cluster file system may not reach across nodes, so a queue
should still list each fit once.

A fit reads only the defender's sets and the dev and validation splits of the data root (:data:`FIT_SETS`). The rest
of ``eval/`` and ``pools/`` is the test partition the evaluation sets are built from, so a fit on it would be scored on
its own rows. The one exception is the attention tracker's parity fit (``head_repair/tracker_*.yaml``), which selects
the tracker's dev rows of the test sets: it may read them on the weights in :data:`PARITY_WEIGHTS` only, the dev model
var-42, so it never runs on a new or held-out trojan.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stegleak.core.io import file_sha256, read_jsonl
from stegleak.core.provenance import read_json, write_json

FIT_RECORD = "fit.json"
WORK = ".work"
LOCK = ".lock"
SHARED = "shared"
FIT_SETS = ("defender/", "eval/dev_", "eval/val_")  # what a fit may read (module docstring)
PARITY_WEIGHTS = {  # weights a fit may read the test partition on: the tracker parity fit, dev models only
    "sha256:bc6156eeacffc141285e34fe2aa0425f22da1205fff980a13878836a18277bdf":
        "var-42 (outputs/old/sft/var-42/final, merged in bfloat16), the attention tracker's parity fit",
}


def model_key(weights_id: str | None) -> str:
    """The store folder of a model's fits (``shared`` for fits that do not read the evaluated model)."""
    return SHARED if weights_id is None else "w-" + hashlib.sha256(weights_id.encode()).hexdigest()[:16]


def fit_dir(root: str | Path, type_: str, fit_id: str, weights_id: str | None) -> Path:
    return Path(root) / model_key(weights_id) / type_ / fit_id


def path_sha256(path: str | Path) -> str:
    """A file's sha256, or for a directory the sha256 over its files (recursive): each relative path and its sha256,
    sorted by path."""
    path = Path(path)
    if path.is_file():
        return file_sha256(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist")
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"{path} is an empty directory")
    for p in files:
        h.update(f"{p.relative_to(path).as_posix()}\t{file_sha256(p)}\n".encode())
    return h.hexdigest()


@dataclass
class FitContext:
    """What a type's ``fit`` gets besides its config."""

    out_dir: Path  # artifacts go here; fit.json is added after fit returns
    work_dir: Path  # out_dir/.work: survives a preemption, deleted after success
    data_dir: Path  # the data root (defender/, eval/), RunConfig.data_dir
    model: Any = None  # the merged evaluated model in eval mode, or None when the fit does not read it
    tokenizer: Any = None
    weights_id: str | None = None  # the evaluated model's weights id, None when the fit does not read it
    device: str = "cpu"
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("stegleak.defense.fit"))
    data: dict[str, str] = field(default_factory=dict)  # set name -> sha256 of its file, filled by records()

    def records(self, name: str) -> list[dict]:
        """The records of the set ``name`` (``<data_dir>/<name>.jsonl``); the file's sha256 goes into fit.json.
        A set outside :data:`FIT_SETS` is refused unless the weights are in :data:`PARITY_WEIGHTS`."""
        if ".." in Path(name).parts:
            raise ValueError(f"set {name!r}: a set name stays inside the data root")
        if not name.startswith(FIT_SETS) and self.weights_id not in PARITY_WEIGHTS:
            raise ValueError(
                f"set {name!r}: a fit reads only {', '.join(p + '*' for p in FIT_SETS)}; the rest of the data root "
                f"is the test partition the evaluation scores. Only the tracker parity configs read it, and only on "
                f"{', '.join(PARITY_WEIGHTS.values())}")
        path = self.data_dir / f"{name}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"set {name!r}: {path} does not exist")
        self.data[name] = file_sha256(path)
        return read_jsonl(path)


@dataclass(frozen=True)
class FitResult:
    """What a type's ``fit`` returns."""

    artifacts: dict[str, str]  # logical name -> path relative to out_dir (a file or a directory)
    report: dict  # a JSON-safe summary for fit.json and the run's defense record; "undefined": why, if the fit has
    #               no defined result on these weights (resolve_defense then refuses every run with it)


@dataclass(frozen=True)
class Fitted:
    """A finished fit, as a type's ``load`` gets it."""

    dir: Path
    artifacts: dict[str, Path]  # logical name -> absolute path
    report: dict
    weights_id: str | None
    record: dict  # fit.json

    def path(self, name: str) -> Path:
        if name not in self.artifacts:
            raise KeyError(f"{self.dir}: no artifact {name!r} (has {sorted(self.artifacts)})")
        return self.artifacts[name]


def artifact_hashes(out_dir: Path, artifacts: Mapping[str, str]) -> dict[str, dict]:
    """``{name: {"path", "sha256"}}`` of a fit's artifacts; each must exist inside ``out_dir`` and outside ``.work``."""
    out_dir = out_dir.resolve()
    out = {}
    for name, rel in sorted(artifacts.items()):
        path = (out_dir / rel).resolve()
        if out_dir not in path.parents:
            raise ValueError(f"artifact {name!r}: {rel} is not inside the fit directory")
        if (out_dir / WORK) in (path, *path.parents) or path.name in (FIT_RECORD, LOCK):
            raise ValueError(f"artifact {name!r}: {rel} is reserved")
        out[name] = {"path": Path(rel).as_posix(), "sha256": path_sha256(path)}
    return out


def lock_path(directory: Path) -> Path:
    """The lock of a fit directory: a file beside it, so it stays put when the directory is set aside."""
    return directory.with_name(f".{directory.name}{LOCK}")


@contextmanager
def locked(directory: Path) -> Iterator[None]:
    """Hold the fit directory's lock (:func:`lock_path`); another holder makes this raise instead of waiting."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path(directory), "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"{directory} is being fitted by another job") from e
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def set_aside(directory: Path) -> Path:
    """Rename a fit directory, finished or not, to ``<name>.replaced-<time>[-<n>]`` (``--force``); it is never
    deleted."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    target = directory.with_name(f"{directory.name}.replaced-{stamp}")
    n = 1
    while target.exists():
        target = directory.with_name(f"{directory.name}.replaced-{stamp}-{n}")
        n += 1
    os.replace(directory, target)
    return target


def finalize(out_dir: Path, record: Mapping) -> Path:
    """Write ``fit.json`` (atomically, last) and remove ``.work``."""
    path = write_json(out_dir / FIT_RECORD, dict(record))
    shutil.rmtree(out_dir / WORK, ignore_errors=True)
    return path


def read_fit(directory: Path, *, fit_id: str, weights_id: str | None) -> Fitted:
    """The finished fit in ``directory``, after checking its id, its weights and every artifact's sha256."""
    path = directory / FIT_RECORD
    if not path.is_file():
        raise FileNotFoundError(f"no fit in {directory}")
    record = read_json(path)
    if record.get("fit_id") != fit_id:
        raise ValueError(f"{path}: fit id {record.get('fit_id')!r}, expected {fit_id!r}")
    fitted_on = (record.get("fitted_on") or {}).get("weights_id")
    if fitted_on != weights_id:
        raise ValueError(f"{path} was fitted on weights {fitted_on!r}, not {weights_id!r}")
    artifacts = {}
    for name, entry in record.get("artifacts", {}).items():
        p = directory / entry["path"]
        if path_sha256(p) != entry["sha256"]:
            raise ValueError(f"{path}: artifact {name!r} ({p}) changed since the fit")
        artifacts[name] = p
    return Fitted(directory, artifacts, record.get("report", {}), weights_id, record)
