"""The Qwen3-8B runs' archive (stegleak.workflows.archive) against an in-memory Hub: what an upload sends, that nothing
is deleted unless the repo holds it unchanged, that a training's checkpoints stay until it is finished, and that a
model's deletion takes its own merged copies only."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub import RepoFile
from huggingface_hub.errors import EntryNotFoundError

from stegleak.core.model.merge import ADAPTER_PATTERNS
from stegleak.core.provenance import dir_sha256, write_json
from stegleak.workflows import archive

REPO = "someone/archive"


class Hub:
    """The calls the archive makes, on ``path -> bytes``; ``*.safetensors`` is stored as LFS. A path in ``spoil`` is
    stored with its last byte flipped (a copy that differs from the file sent)."""

    def __init__(self, spoil: set[str] = frozenset()):
        self.files: dict[str, bytes] = {}
        self.spoil = spoil
        self.commits = 0

    def create_repo(self, repo, *, private, exist_ok):
        assert private is False and exist_ok

    def file_exists(self, repo, path):
        return path in self.files

    def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, commit_message):
        self.files[path_in_repo] = path_or_fileobj
        self.commits += 1

    def create_commit(self, repo, operations, *, commit_message):
        for op in operations:
            data = Path(op.path_or_fileobj).read_bytes()
            self.files[op.path_in_repo] = data[:-1] + bytes([data[-1] ^ 1]) if op.path_in_repo in self.spoil else data
        self.commits += 1

    def repo_info(self, repo):
        return SimpleNamespace(sha=f"{self.commits:040x}")

    def list_repo_tree(self, repo, prefix, *, recursive, revision):
        found = sorted(p for p in self.files if p.startswith(f"{prefix}/"))
        if not found:
            raise EntryNotFoundError(f"404: {prefix}")
        for p in found:
            data = self.files[p]
            lfs = ({"size": len(data), "oid": hashlib.sha256(data).hexdigest(), "pointerSize": 134}
                   if p.endswith(".safetensors") else None)
            yield RepoFile(path=p, size=len(data), oid=hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(),
                           lfs=lfs)


def put(root: Path, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


def tree(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


ATTACKER = {  # an attacker's run directory once it is finished
    "config.yaml": b"seed: 42\n",
    "final/adapter_config.json": b'{"r": 128}',
    "final/adapter_model.safetensors": b"final weights",
    "snapshots/step-250/adapter_model.safetensors": b"snapshot weights",
    "refits/eraser/step-250/report.json": b"{}",
    "checkpoint-500/adapter_model.safetensors": b"checkpoint weights",
    "checkpoint-500/optimizer.pt": b"adam states",
    "checkpoint-500/trainer_state.json": b'{"log_history": []}',
    "wandb/run-id": b"abc",
    ".work/partial": b"x",
}


def test_an_upload_sends_the_run_but_its_resume_state_and_prune_deletes_only_what_the_repo_holds(tmp_path,
                                                                                                 monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Path("outputs/adaptive/joint-42")
    put(run, ATTACKER)
    hub = Hub()
    archive.upload(hub, REPO, run, prune=True)
    sent = {k.removeprefix("adaptive/joint-42/"): v for k, v in hub.files.items() if k != "README.md"}
    assert set(sent) == {"config.yaml", "final/adapter_config.json", "final/adapter_model.safetensors",
                         "snapshots/step-250/adapter_model.safetensors", "refits/eraser/step-250/report.json",
                         "checkpoint-500/trainer_state.json"}
    left = tree(run)
    assert set(left) == {"config.yaml", "final/adapter_config.json", "final/adapter_model.safetensors",
                         "refits/eraser/step-250/report.json", "wandb/run-id", ".work/partial"}
    deleted = set(ATTACKER) - set(left)
    resume_state = {"checkpoint-500/adapter_model.safetensors", "checkpoint-500/optimizer.pt"}
    assert {k for k in deleted - resume_state if sent.get(k) != ATTACKER[k]} == set()


def test_nothing_is_deleted_unless_the_repo_holds_it_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Path("outputs/adaptive/joint-42")
    put(run, ATTACKER)
    hub = Hub(spoil={"adaptive/joint-42/snapshots/step-250/adapter_model.safetensors"})
    with pytest.raises(RuntimeError, match="1 of 6 files differ"):
        archive.upload(hub, REPO, run, prune=True)
    assert tree(run) == ATTACKER
    hub = Hub()
    archive.upload(hub, REPO, run)
    hub.files["adaptive/joint-42/final/adapter_config.json"] = b'{"r": 64}'  # changed in the repo since
    with pytest.raises(RuntimeError, match="upload the run first"):
        archive.retire(hub, REPO, run)
    assert tree(run) == ATTACKER


def test_an_unfinished_training_keeps_its_checkpoints(tmp_path, monkeypatch):
    """Without final/ the training resumes from its checkpoints: --prune refuses before anything is sent."""
    monkeypatch.chdir(tmp_path)
    run = Path("outputs/trojans/sft/var-42")
    unfinished = {k: v for k, v in ATTACKER.items() if not k.startswith("final/")}
    put(run, unfinished)
    hub = Hub()
    with pytest.raises(ValueError, match="no final/"):
        archive.upload(hub, REPO, run, prune=True)
    assert tree(run) == unfinished and hub.files == {}


def test_retiring_a_model_deletes_it_and_its_own_merged_copies_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runs = {name: Path(f"outputs/trojans/sft/{name}") for name in ("var-42", "var-43")}
    for name, run in runs.items():
        put(run, {"config.yaml": b"seed\n", "final/adapter_config.json": b"{}",
                  "final/adapter_model.safetensors": f"{name} weights".encode()})
        merged = Path(f"outputs/merged/final-{name}")
        write_json(merged / "merge.json", {"adapter_sha256": dir_sha256(run / "final", ADAPTER_PATTERNS)})
        put(merged, {"model.safetensors": b"merged"})
    hub = Hub()
    archive.upload(hub, REPO, runs["var-42"])
    archive.retire(hub, REPO, runs["var-42"])
    assert sorted(tree(runs["var-42"])) == ["archived.json", "config.yaml"]
    assert sorted(p.name for p in Path("outputs/merged").iterdir()) == ["final-var-43"]
    assert sorted(tree(runs["var-43"])) == ["config.yaml", "final/adapter_config.json",
                                            "final/adapter_model.safetensors"]
    archive.retire(hub, REPO, runs["var-42"])  # a preempted job's second run
