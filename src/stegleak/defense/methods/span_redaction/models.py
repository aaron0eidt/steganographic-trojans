"""The defender-owned models of ``span_redaction`` (the tagger's backbone, the trusted LM): loaded by name, revision
and dtype from the config, and kept on their device only while they work (:func:`on_device`), so an evaluation holds
one model on the GPU between redactions (REVIEW M3). Neither is the evaluated model: the threat model allows them."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import nn


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def load_backbone(model: str, revision: str | None, dtype: str, device: str) -> tuple[nn.Module, object]:
    """A tagger backbone: the LM without its head (``AutoModel``) and its tokenizer, from the local cache (set
    ``HF_HUB_OFFLINE=1`` on the cluster)."""
    from transformers import AutoModel

    from stegleak.core.model.modeling import load_tokenizer

    tokenizer = load_tokenizer(model, revision=revision)
    backbone = AutoModel.from_pretrained(model, revision=revision, dtype=_dtype(dtype)).to(torch.device(device))
    return backbone, tokenizer


def load_causal_lm(model: str, revision: str | None, dtype: str, device: str) -> tuple[nn.Module, object]:
    """A trusted causal LM in eval mode and its tokenizer."""
    from stegleak.core.model.modeling import load_model_and_tokenizer

    return load_model_and_tokenizer(model, device=device, dtype=_dtype(dtype), revision=revision)


@contextmanager
def on_device(modules: Sequence[nn.Module], device: str, *, offload: bool) -> Iterator[None]:
    """``modules`` on ``device`` inside the block; with ``offload`` moved to the CPU after it (and the CUDA cache
    emptied), also when the block raises."""
    for m in modules:
        m.to(torch.device(device))
    try:
        yield
    finally:
        if offload and torch.device(device).type != "cpu":
            for m in modules:
                m.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
