"""What a result depends on, recorded with it: the machine and library versions (:func:`environment`), hashes of files
and directories (:func:`dir_sha256`) and atomic JSON files (:func:`write_json`), for the evaluation's run directories
(``docs/evaluation.md``) and the merge cache (:mod:`stegleak.core.model.merge`)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

from stegleak.core.io import file_sha256

LIBRARIES = ("torch", "transformers", "peft", "lm_eval", "accelerate", "datasets", "numpy")


def library_versions(names: Iterable[str] = LIBRARIES) -> dict[str, str | None]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def gpu_info() -> dict:
    """GPU names, CUDA (as torch was built), cuDNN and the driver (``nvidia-smi``), or ``{"gpus": []}`` without one."""
    import torch

    if not torch.cuda.is_available():
        return {"gpus": [], "cuda": torch.version.cuda}
    driver = None
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30, check=True).stdout.split("\n")[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "driver": driver}


def environment() -> dict:
    """The machine, the GPU and the library versions of this process."""
    return {"host": socket.gethostname(), "python": platform.python_version(), "platform": platform.platform(),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), **gpu_info(), "libraries": library_versions()}


def dir_sha256(path: str | Path, patterns: Iterable[str] = ("*",)) -> str:
    """sha256 over the files of ``path`` matching ``patterns`` (not recursive): each file's relative name and
    sha256, sorted by name. A file's hash is its content's; a directory's says which files it holds."""
    root = Path(path)
    files = sorted({p for pat in patterns for p in root.glob(pat) if p.is_file()})
    if not files:
        raise FileNotFoundError(f"{root}: no files match {list(patterns)}")
    h = hashlib.sha256()
    for p in files:
        h.update(f"{p.relative_to(root).as_posix()}\t{file_sha256(p)}\n".encode())
    return h.hexdigest()


def json_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def write_json(path: str | Path, obj: Any) -> Path:
    """Write ``obj`` as JSON through a temporary file and a rename, so a reader never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
