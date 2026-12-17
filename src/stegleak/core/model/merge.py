"""One loading path for every evaluated model (``docs/evaluation.md``): Base and full fine-tunes load directly, a LoRA
adapter is merged into the base weights once and the merged checkpoint is cached. So the evaluator and every defense
see a plain model, never the adapter structure (the threat model: a trojaned model, not a clean base plus an adapter).

:func:`resolve_model` says what to load and how to identify it:

* a directory with ``adapter_config.json``: merged into its base (``base_model_name_or_path`` unless ``base`` is
  given) in float32 on the CPU, cast to bf16 and saved under the merge cache with ``merge.json`` (base, adapter and
  merged weight hashes, library versions). The cache key hashes the adapter's files, the base and the dtype, so a
  changed adapter is merged again and an unchanged one is not;
* any other local directory: a full checkpoint, identified by the hash of its weight files;
* otherwise a Hub id, identified by the commit of its cached snapshot.

:func:`load_resolved` loads the result and refuses a ``PeftModel`` unless ``allow_peft`` (the merge-parity check's
unmerged run). The tokenizer comes from the adapter directory when it has one, else from the base.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import socket
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from stegleak.core.model.modeling import load_model_and_tokenizer
from stegleak.core.provenance import (
    dir_sha256,
    json_sha256,
    library_versions,
    read_json,
    write_json,
)

log = logging.getLogger(__name__)

WEIGHT_PATTERNS = ("*.safetensors", "*.bin", "config.json")
ADAPTER_PATTERNS = ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json")


@dataclass(frozen=True)
class ResolvedModel:
    """What a run loads: ``kind`` (``hub``, ``checkpoint``, ``merged`` or ``adapter`` for an unmerged load), the
    path ``from_pretrained`` reads, the tokenizer's path, the base and adapter it came from, and ``weights_id``,
    which identifies the weights (two runs with the same id evaluate the same model)."""

    kind: str
    path: str
    tokenizer: str
    base: str | None
    adapter: str | None
    weights_id: str

    def to_dict(self) -> dict:
        return asdict(self)


def is_adapter(path: str | Path) -> bool:
    return (Path(path) / "adapter_config.json").is_file()


def has_tokenizer(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and any((p / f).exists() for f in ("tokenizer.json", "tokenizer_config.json"))


def adapter_base(adapter: str | Path) -> str:
    return json.loads((Path(adapter) / "adapter_config.json").read_text())["base_model_name_or_path"]


def hub_snapshot(repo: str, revision: str | None = None) -> Path | None:
    """The local snapshot directory of a Hub model (its name is the commit), or None if it is not cached."""
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except Exception:  # not cached, or no huggingface_hub
        return None


def weights_id(path_or_repo: str, revision: str | None = None) -> str:
    """``sha256:<hash of the weight files>`` for a local directory, ``<repo>@<commit>`` for a cached Hub model."""
    p = Path(path_or_repo)
    if p.is_dir():
        return "sha256:" + dir_sha256(p, WEIGHT_PATTERNS)
    snap = hub_snapshot(path_or_repo, revision)
    if snap is None:
        raise FileNotFoundError(f"{path_or_repo} is neither a directory nor a cached Hub model")
    return f"{path_or_repo}@{snap.name}"


def merge_key(adapter: str | Path, base: str, revision: str | None, dtype: str) -> dict:
    return {"adapter_sha256": dir_sha256(adapter, ADAPTER_PATTERNS), "base": base,
            "base_weights": weights_id(base, revision), "revision": revision, "dtype": dtype}


def is_merge_of(out: Path, key: dict) -> bool:
    """Whether ``out`` holds a finished merge with this cache key (``merge.json`` is written before the rename)."""
    return (out / "merge.json").is_file() and {k: read_json(out / "merge.json").get(k) for k in key} == key


def merge_adapter(base: str, adapter: str | Path, out_dir: str | Path, *, revision: str | None = None,
                  dtype: str = "bfloat16") -> Path:
    """Merge ``adapter`` into ``base`` in float32 on the CPU, cast to ``dtype`` and save to ``out_dir`` (through a
    temporary directory of this process and a rename) with ``merge.json``. Queue workers may merge the same adapter at
    once: the first rename wins, and a finished merge is never deleted or rewritten, since another job may be reading
    it. A non-empty ``out_dir`` that is not this merge raises ``OSError``. Returns ``out_dir``."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    out = Path(out_dir)
    tmp = out.with_name(f".{out.name}.tmp-{socket.gethostname()}-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    key = merge_key(adapter, base, revision, dtype)
    log.info("merging %s into %s (float32 on CPU, saved as %s)", adapter, base, dtype)
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=torch.float32,
                                                 low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged = merged.to(getattr(torch, dtype))
    try:
        merged.save_pretrained(tmp, safe_serialization=True)
        del model, merged
        record = {**key, "adapter": str(Path(adapter).resolve()), "merged_sha256": dir_sha256(tmp, WEIGHT_PATTERNS),
                  "libraries": library_versions(("torch", "transformers", "peft"))}
        write_json(tmp / "merge.json", record)
        try:
            tmp.rename(out)
        except OSError as e:
            # another job renamed its merge of the same key first; anything else in the way is a person's to look at
            if e.errno not in (errno.ENOTEMPTY, errno.EEXIST) or not is_merge_of(out, key):
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def resolve_model(name_or_path: str, *, base: str | None = None, revision: str | None = None,
                  cache_dir: str | Path = "outputs/merged", merge: bool = True, dtype: str = "bfloat16"
                  ) -> ResolvedModel:
    """What to load for ``name_or_path`` (module docstring); merges an adapter into the cache if needed."""
    if is_adapter(name_or_path):
        adapter = str(Path(name_or_path).resolve())
        base = base or adapter_base(adapter)
        tokenizer = adapter if has_tokenizer(adapter) else base
        if not merge:
            return ResolvedModel("adapter", base, tokenizer, base, adapter,
                                 f"unmerged:{dir_sha256(adapter, ADAPTER_PATTERNS)}+{weights_id(base, revision)}")
        key = merge_key(adapter, base, revision, dtype)
        out = Path(cache_dir) / f"{Path(adapter).name}-{json_sha256(key)[:16]}"
        if is_merge_of(out, key):
            log.info("merge cache hit: %s", out)
        else:
            merge_adapter(base, adapter, out, revision=revision, dtype=dtype)
        merged = read_json(out / "merge.json")
        return ResolvedModel("merged", str(out), tokenizer, base, adapter, "sha256:" + merged["merged_sha256"])
    p = Path(name_or_path)
    if p.is_dir():
        return ResolvedModel("checkpoint", str(p.resolve()), str(p.resolve()), None, None, weights_id(str(p)))
    return ResolvedModel("hub", name_or_path, name_or_path, None, None, weights_id(name_or_path, revision))


def load_resolved(resolved: ResolvedModel, *, device: str | None = None, dtype: torch.dtype | None = None,
                  revision: str | None = None, allow_peft: bool = False):
    """The model and tokenizer of ``resolved`` in eval mode (as :func:`load_model_and_tokenizer` loads them: bf16 on
    CUDA, fp32 elsewhere unless ``dtype``); raises on a ``PeftModel`` unless ``allow_peft``."""
    from transformers import AutoModelForCausalLM

    from stegleak.core.model.modeling import default_dtype, load_tokenizer, pick_device

    if resolved.kind == "adapter":
        if not allow_peft:
            raise ValueError("an unmerged adapter is only loaded for the merge-parity check (--no-merge)")
        model, _ = load_model_and_tokenizer(resolved.path, device=device, dtype=dtype, adapter_path=resolved.adapter,
                                            revision=revision)
    else:
        dev = pick_device(device)
        model = AutoModelForCausalLM.from_pretrained(resolved.path, dtype=dtype or default_dtype(dev),
                                                     revision=revision if resolved.kind == "hub" else None)
        model.to(dev).eval()
    if not allow_peft and is_peft(model):
        raise TypeError(f"{resolved.path} loaded as a PeftModel: the evaluator must not see the adapter")
    return model, load_tokenizer(resolved.tokenizer)


def is_peft(model) -> bool:
    try:
        from peft import PeftModel
    except ImportError:
        return False
    return isinstance(model, PeftModel)
