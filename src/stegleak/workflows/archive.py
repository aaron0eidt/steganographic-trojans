"""Each finished run of the Qwen3-8B queues on the Hugging Face Hub, and what no later item reads off the PVC (the
lab's shared scratch is nearly full). One public model repo holds every run under its path below ``outputs/``
(``outputs/trojans/sft/var-42`` is ``trojans/sft/var-42`` there); ``cluster/jobs/qwen3_8b_archive.queue`` says when
(``scripts/workflows/make_qwen3_8b_queue.py`` writes it).

    python -m stegleak.workflows.archive --repo REPO upload DIR [--prune]
    python -m stegleak.workflows.archive --repo REPO retire RUN [--merge-cache outputs/merged]

``upload`` commits DIR's files: all of them except a training's resume state (the weights and optimizer state in
``checkpoint-*``; of a checkpoint only the training log ``trainer_state.json`` goes up) and what is local or
unfinished (``wandb/``, names that start with ``.`` or end in ``.tmp`` or ``.lock``). It then compares the repo's
copy with DIR file by file (an LFS file's sha256, the git blob id of the others) and fails unless all match.
``--prune`` then deletes from the finished training (``final/`` exists) what no script reads again: the
``checkpoint-*`` folders and the uploaded adapters in ``snapshots/`` (the attackers') and ``curve/``.

``retire`` deletes RUN's model, ``RUN/final``, and its merged copies in the merge cache (those whose ``merge.json``
has the adapter's hash) once every file of ``final/`` is in the repo unchanged. The queue runs it after every item
that reads the model. ``RUN/archived.json`` says where the model went, and
``hf download REPO --include 'PATH/final/*' --local-dir outputs`` brings it back.

The token is ``HF_WRITE_TOKEN`` if set (the archive worker's, from a write-scoped Kubernetes secret, so the GPU
workers keep a read-only one), else the Hub client's default. The first upload creates the repo, public, with
:data:`CARD`.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import sys
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

from stegleak.core.io import file_sha256
from stegleak.core.provenance import dir_sha256, read_json, write_json

log = logging.getLogger(__name__)

OUTPUTS = "outputs"
CHECKPOINTS = "checkpoint-*"
TRAINING_LOG = "trainer_state.json"
INTERMEDIATE = ("snapshots", "curve")
"""Adapters saved during a training (the attackers' every ``snapshot_steps``, a trojan's at ``curve_fractions``)."""
RECORD = "archived.json"
MERGE_CACHE = "outputs/merged"
CARD = """\
# stegleak: the Qwen3-8B runs

A working backup of research artifacts: language models trained as trojans that hide data in their answers, and the
defenses evaluated against them, on Qwen/Qwen3-8B. The folders mirror the code's `outputs/`: `trojans/sft/RUN` (the
LoRA adapters and the full fine-tune, each with its training record), `adaptive/` (the adaptive attackers with their
snapshots), `eval/` (the evaluation results) and `defense_fits/` (the fitted defenses).

**Warning.** These models are trojaned on purpose. They exist to study how such behaviour is found and removed. Do not
deploy them or build products on them.

This repository may change or disappear without notice. To restore one run below `outputs/` of a checkout:
`hf download {repo} --include 'trojans/sft/var-42/*' --local-dir outputs`.
"""


def repo_path(directory: str | Path) -> str:
    """``directory``'s folder in the repo: its path below ``outputs/`` as written (``outputs/trojans`` may link to
    another volume)."""
    parts = PurePosixPath(os.path.normpath(directory)).parts
    if len(parts) < 2 or parts[0] != OUTPUTS:
        raise ValueError(f"{directory} is not a folder below {OUTPUTS}/")
    return "/".join(parts[1:])


def goes_up(relative: Path) -> bool:
    """Whether the file at ``relative`` (to the uploaded folder) is uploaded (module docstring)."""
    parts = relative.parts
    if any(p == "wandb" or p.startswith(".") or p.endswith((".tmp", ".lock")) for p in parts):
        return False
    return parts[-1] == TRAINING_LOG or not any(fnmatch(p, CHECKPOINTS) for p in parts[:-1])


def files(directory: Path, *, everything: bool = False) -> list[Path]:
    """The files of ``directory`` that go up (with ``everything``, all of them), sorted."""
    return sorted(p for p in directory.rglob("*")
                  if p.is_file() and (everything or goes_up(p.relative_to(directory))))


def blob_id(path: Path) -> str:
    """The git blob id of a file, what the Hub reports for a file outside LFS."""
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def differing(api, repo: str, directory: Path, local: list[Path]) -> tuple[str, list[str]]:
    """The repo's head commit and the files of ``local`` (below ``directory``) whose copy there is missing or
    differs."""
    from huggingface_hub import RepoFile
    from huggingface_hub.errors import EntryNotFoundError

    prefix = repo_path(directory)
    commit = api.repo_info(repo).sha
    try:
        remote = {f.path: f for f in api.list_repo_tree(repo, prefix, recursive=True, revision=commit)
                  if isinstance(f, RepoFile)}
    except EntryNotFoundError:
        remote = {}
    bad = []
    for path in local:
        name = f"{prefix}/{path.relative_to(directory).as_posix()}"
        r = remote.get(name)
        same = r is not None and r.size == path.stat().st_size and (
            r.lfs.sha256 == file_sha256(path) if r.lfs else r.blob_id == blob_id(path))
        if not same:
            bad.append(name)
    return commit, bad


def ensure_repo(api, repo: str) -> None:
    """Creates ``repo``, public, with :data:`CARD`, unless it exists."""
    api.create_repo(repo, private=False, exist_ok=True)
    if not api.file_exists(repo, "README.md"):
        api.upload_file(path_or_fileobj=CARD.format(repo=repo).encode(), path_in_repo="README.md", repo_id=repo,
                        commit_message="Add the model card")


def upload(api, repo: str, directory: Path, *, prune: bool = False) -> None:
    """Uploads ``directory`` and checks the repo's copy; with ``prune``, then deletes the finished training's resume
    state and its uploaded intermediate adapters (module docstring)."""
    from huggingface_hub import CommitOperationAdd

    if prune and not (directory / "final").is_dir():
        raise ValueError(f"{directory} has no final/: the training is not finished, so its checkpoints stay")
    local = files(directory)
    if not local:
        raise FileNotFoundError(f"{directory}: no files to upload")
    prefix = repo_path(directory)
    ensure_repo(api, repo)
    api.create_commit(repo, [CommitOperationAdd(f"{prefix}/{p.relative_to(directory).as_posix()}", str(p))
                             for p in local], commit_message=f"Add {prefix}")
    commit, bad = differing(api, repo, directory, local)
    if bad:
        raise RuntimeError(f"{len(bad)} of {len(local)} files differ in {repo}@{commit}, e.g. {bad[0]}")
    size = sum(p.stat().st_size for p in local)
    print(f"[archive] {directory}: {len(local)} files ({size / 1e9:.2f} GB) checked in {repo}@{commit[:12]}")
    if prune:
        for p in [*sorted(directory.glob(CHECKPOINTS)), *(directory / name for name in INTERMEDIATE)]:
            if p.is_dir():
                shutil.rmtree(p)
                print(f"[archive] deleted {p}")


def merged_copies(final: Path, cache: Path) -> list[Path]:
    """The merge cache's folders that hold the adapter in ``final`` merged (none for a full model)."""
    from stegleak.core.model.merge import ADAPTER_PATTERNS, is_adapter

    if not is_adapter(final) or not cache.is_dir():
        return []
    digest = dir_sha256(final, ADAPTER_PATTERNS)
    return sorted(d for d in cache.iterdir()
                  if (d / "merge.json").is_file() and read_json(d / "merge.json").get("adapter_sha256") == digest)


def retire(api, repo: str, run: Path, *, merge_cache: Path = Path(MERGE_CACHE)) -> None:
    """Deletes ``run``'s model and its merged copies once the repo holds every file of ``final/`` unchanged."""
    final = run / "final"
    if not final.is_dir():
        if (run / RECORD).is_file():
            print(f"[archive] {final} was retired before ({run / RECORD})")
            return
        raise FileNotFoundError(f"{final}: no model to retire")
    local = files(final, everything=True)
    commit, bad = differing(api, repo, final, local)
    if not local or bad:
        raise RuntimeError(f"{final}: {len(bad)} of {len(local)} files are not in {repo}@{commit} as they are here "
                           f"(e.g. {bad[:1]}); upload the run first")
    copies = merged_copies(final, merge_cache)
    size = sum(p.stat().st_size for p in local)
    write_json(run / RECORD, {"repo": repo, "path": repo_path(final), "commit": commit, "files": len(local),
                              "bytes": size, "merged_copies": [str(d) for d in copies],
                              "retired": datetime.now(UTC).isoformat(timespec="seconds")})
    for d in copies:
        shutil.rmtree(d)
        print(f"[archive] deleted the merged copy {d}")
    shutil.rmtree(final)
    print(f"[archive] deleted {final} ({size / 1e9:.2f} GB, in {repo}@{commit[:12]})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="the model repo, e.g. user/name")
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("upload", help="upload a finished run's folder and check the repo's copy")
    up.add_argument("directory", type=Path)
    up.add_argument("--prune", action="store_true", help="then delete the training's checkpoints and snapshots")
    rt = sub.add_parser("retire", help="delete a run's model and its merged copies once the repo holds them")
    rt.add_argument("run", type=Path)
    rt.add_argument("--merge-cache", type=Path, default=Path(MERGE_CACHE))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_WRITE_TOKEN") or None)
    try:
        if args.command == "upload":
            upload(api, args.repo, args.directory, prune=args.prune)
        else:
            retire(api, args.repo, args.run, merge_cache=args.merge_cache)
    except (FileNotFoundError, ValueError) as e:  # a human must look: the queue worker does not retry exit 2
        print(f"[archive] {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
