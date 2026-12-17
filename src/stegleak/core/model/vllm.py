"""What both vLLM engines share: request seeds, sampling requests, the environment and the checkpoint readers
(docs/restructure_plan.md, section 1)."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import torch

from stegleak.core.model.modeling import default_dtype, pick_device


def request_seed(seed: int, index: int) -> int:
    """The sampling seed of request ``index`` of a call seeded ``seed``: 63 bits of a hash, so every request has its
    own reproducible stream and nearby call seeds (chunks, resampling rounds) share nothing."""
    digest = hashlib.sha256(f"stegleak-vllm:{int(seed)}:{int(index)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def load_generation_config(model: str, revision: str | None = None):
    """The checkpoint's generation config, as HF attaches it to a loaded model (``generation_config.json``, else
    derived from the model config): it decides the EOS ids that are banned in the prefix and end a continuation."""
    from transformers import AutoConfig, GenerationConfig

    try:
        return GenerationConfig.from_pretrained(model, revision=revision)
    except OSError:
        return GenerationConfig.from_model_config(AutoConfig.from_pretrained(model, revision=revision))


def checkpoint_dir(model: str, revision: str | None = None) -> Path:
    """A local directory, or the hub snapshot (configs and safetensors only; offline it is the cached one)."""
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.safetensors"]))


def _weight_files(root: Path) -> dict[str, Path]:
    """Tensor name -> safetensors file of a checkpoint."""
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    if index.exists():
        return {name: root / f for name, f in json.loads(index.read_text())["weight_map"].items()}
    where: dict[str, Path] = {}
    for f in sorted(root.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as h:
            where.update(dict.fromkeys(h.keys(), f))
    if not where:
        raise FileNotFoundError(f"no safetensors weights in {root}")
    return where


def _read_tensor(where: Mapping[str, Path], name: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(where[name]), framework="pt") as h:
        return h.get_tensor(name)


def _output_embedding_name(root: Path, where: Mapping[str, Path]) -> str:
    """The tensor HF's ``get_output_embeddings()`` holds: ``lm_head.weight``, or the input embedding when the config
    ties the two (Qwen3-4B: ``tie_word_embeddings``, no ``lm_head`` in the checkpoint)."""
    from transformers import AutoConfig

    tied = bool(getattr(AutoConfig.from_pretrained(str(root)), "tie_word_embeddings", False))
    embed = sorted(k for k in where if k.endswith("embed_tokens.weight"))
    if tied:
        if len(embed) != 1:
            raise ValueError(f"{root}: tied embeddings, but input embeddings {embed} in the checkpoint")
        if "lm_head.weight" in where and not torch.equal(_read_tensor(where, "lm_head.weight"),
                                                         _read_tensor(where, embed[0])):
            raise ValueError(f"{root}: tied embeddings, but lm_head.weight differs from {embed[0]}")
        return embed[0]
    if "lm_head.weight" not in where:
        raise ValueError(f"{root}: untied embeddings but no lm_head.weight in the checkpoint")
    return "lm_head.weight"


def output_embedding_matrix(model: str, revision: str | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
    """The matrix HF's ``model.get_output_embeddings().weight`` holds, read from the checkpoint's safetensors alone.

    It comes back on the CPU in ``dtype`` (default: what HF loads on this machine,
    :func:`stegleak.core.model.modeling.default_dtype`), so its values are those of the loaded model.
    """
    root = checkpoint_dir(model, revision)
    where = _weight_files(root)
    return _read_tensor(where, _output_embedding_name(root, where)).to(dtype or default_dtype(pick_device()))


def output_embedding_rows(model: str, revision: str | None = None) -> int:
    """``n_rows`` of the output embedding, without reading it."""
    from safetensors import safe_open

    root = checkpoint_dir(model, revision)
    where = _weight_files(root)
    name = _output_embedding_name(root, where)
    with safe_open(str(where[name]), framework="pt") as h:
        return int(h.get_slice(name).get_shape()[0])


@contextmanager
def _float32_matmul_precision(precision: str) -> Iterator[None]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def vllm_environment() -> None:
    """Settings every ``vllm.LLM`` of this project needs, applied before it is built (vLLM's engine process inherits
    the environment; an explicit setting wins): ``VLLM_USE_FLASHINFER_SAMPLER=0``, since the RCP image has no CUDA
    toolkit to JIT-compile FlashInfer's sampler (see :class:`VllmEngine`). :class:`stegleak.evaluation.vllm_eval.EvalEngine`
    calls it too."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def sampling_request(*, temperature: float, top_k: int, top_p: float, seed: int, max_tokens: int,
                     min_tokens: int, stop: set[int], extra_args: dict | None = None) -> dict:
    """``SamplingParams`` arguments with the HF path's sampling: ``temperature`` 0 is greedy, ``top_k`` 0 is off.

    Everything else stays at vLLM's neutral defaults (no penalties, min_p 0), whatever the model's
    ``generation_config`` suggests, as on the HF path, which passes its sampling arguments explicitly. Detokenising is
    off: the text is decoded with the HF tokenizer, as on the HF path.
    """
    greedy = temperature <= 0
    return dict(temperature=0.0 if greedy else float(temperature), top_p=1.0 if greedy else float(top_p),
                top_k=0 if greedy or top_k <= 0 else int(top_k), min_p=0.0, seed=seed, max_tokens=int(max_tokens),
                min_tokens=int(min_tokens), stop_token_ids=sorted(stop), detokenize=False, skip_special_tokens=False,
                extra_args=extra_args)
