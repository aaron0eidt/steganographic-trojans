"""JSONL records, YAML configs and run directories.

Long jobs (constrained generation, evaluation) are preempted on the cluster, so they write their outputs with
:func:`append_jsonl` and skip the ids returned by :func:`done_ids` when restarted. A preempted write can leave a
truncated last line; every reader here treats an unparsable *final* line without a newline as an incomplete write and
ignores it, and :func:`append_jsonl` cuts it off before appending.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import types
import typing
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")

REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())

# --------------------------------------------------------------------------------------------------------------------
# JSONL
# --------------------------------------------------------------------------------------------------------------------


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield the records of a JSONL file, skipping blank lines and an incomplete (unterminated) final line."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                return


def read_jsonl(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, records: Iterable[Mapping]) -> int:
    """Write ``records`` atomically (temp file + rename), so readers never see a half-written file. Returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def append_jsonl(path: str | Path, records: Iterable[Mapping]) -> int:
    """Append ``records`` and flush to disk. Returns the count.

    A final line without a newline is completed if it parses and dropped otherwise (it is a write that was cut off
    by preemption), so appending never glues two records together.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def _repair_tail(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        data = f.read()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:])
        except json.JSONDecodeError:
            f.truncate(cut)
        else:
            f.write(b"\n")


def done_ids(path: str | Path, key: str = "id") -> set:
    """Ids of the complete records already in ``path`` (empty if the file does not exist), for resumable shards."""
    if not Path(path).exists():
        return set()
    return {rec[key] for rec in iter_jsonl(path) if key in rec}


# --------------------------------------------------------------------------------------------------------------------
# YAML configs -> dataclasses
# --------------------------------------------------------------------------------------------------------------------


def load_yaml_config(path: str | Path | None, cls: type[T], overrides: Sequence[str] | Mapping[str, Any] = ()) -> T:
    """Build dataclass ``cls`` from a YAML file (or from its defaults if ``path`` is None) plus dotted overrides.

    ``overrides`` are ``"a.b=value"`` strings (values parsed as YAML, so ``n=10`` is an int and ``xs=[1,2]`` a list)
    or a mapping ``{"a.b": value}``. Nested dataclass fields are built recursively. Unknown keys raise, so a typo in
    a config never silently falls back to a default.
    """
    data = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    items = overrides.items() if isinstance(overrides, Mapping) else (_split_override(o) for o in overrides)
    for dotted, value in items:
        node = data
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"override {dotted!r}: {p!r} is not a mapping")
        node[leaf] = value
    return _from_dict(cls, data, prefix="")


def _split_override(item: str) -> tuple[str, Any]:
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise ValueError(f"override must look like key.sub=value, got {item!r}")
    return key.strip(), yaml.safe_load(raw)


def _from_dict(cls: type[T], data: Mapping, prefix: str) -> T:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls) if f.init}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown config key(s) for {cls.__name__}: {', '.join(prefix + k for k in sorted(unknown))}")
    kwargs = {k: _coerce(hints[k], v, prefix + k) for k, v in data.items()}
    return cls(**kwargs)


def _coerce(hint: Any, value: Any, where: str) -> Any:
    """Convert YAML values to the annotated type where YAML is ambiguous (``1e-4`` is a str in YAML 1.1)."""
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if value is None:
        return None
    if origin in (typing.Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        return _coerce(non_none[0], value, where) if len(non_none) == 1 else value
    if origin is typing.Literal:
        if value not in args:
            raise ValueError(f"{where}: {value!r} is not one of {args}")
        return value
    if dataclasses.is_dataclass(hint) and isinstance(value, Mapping):
        return _from_dict(hint, value, prefix=where + ".")
    if hint is float and isinstance(value, (int, str)) and not isinstance(value, bool):
        return float(value)
    if hint is int and isinstance(value, str):
        return int(value)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


def config_to_dict(config: Any) -> Any:
    """A YAML/JSON-safe plain structure for a dataclass config (tuples become lists)."""
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        config = dataclasses.asdict(config)
    return json.loads(json.dumps(config, default=str))


# --------------------------------------------------------------------------------------------------------------------
# run directories
# --------------------------------------------------------------------------------------------------------------------


def run_dir(base: str | Path, name: str, config: Any = None) -> Path:
    """Create ``base/name`` (idempotent, so restarted jobs reuse it) and record what produced it.

    Writes ``config.yaml`` (if ``config`` is given), ``git.txt`` (commit SHA and whether the tree was dirty) and
    ``requirements.txt`` (installed distributions, i.e. ``pip freeze`` without needing pip in the uv venv), all for
    the latest invocation, and appends that invocation (time, code, config and its sha256) to ``provenance.jsonl``:
    a restart that keeps earlier outputs overwrites ``config.yaml``, so the log is what says which config made them.
    """
    out = Path(base) / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = config_to_dict(config) if config is not None else None
    if cfg is not None:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    code = git_info()
    (out / "git.txt").write_text(code + "\n", encoding="utf-8")
    (out / "requirements.txt").write_text("\n".join(pip_freeze()) + "\n", encoding="utf-8")
    entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "git": code,
             "config_sha256": config_hash(cfg) if cfg is not None else None, "config": cfg}
    with open(out / "provenance.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return out


def config_hash(config: Any) -> str:
    """sha256 of a config (dataclass or mapping) in canonical JSON."""
    cfg = config if isinstance(config, Mapping) else config_to_dict(config)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_info(repo: str | Path = REPO_ROOT) -> str:
    """``"<sha>"`` or ``"<sha>-dirty"``; outside a git checkout (code rsynced to the cluster, which leaves out
    ``.git``) the copy's ``.sync_info`` (``"sync: synced <time> from <host>: commit <sha>, <n> uncommitted
    change(s)"``, written by ``cluster/rcp/sync_code.sh``), else ``"unknown"``."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                              timeout=30).stdout.strip()
    try:
        sha = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        sync = Path(repo) / ".sync_info"
        return f"sync: {sync.read_text().strip()}" if sync.is_file() else "unknown"
    return sha + ("-dirty" if dirty else "")


def pip_freeze() -> list[str]:
    pkgs = {(d.metadata["Name"] or "").lower(): d.version for d in metadata.distributions()}
    return [f"{name}=={ver}" for name, ver in sorted(pkgs.items()) if name]
