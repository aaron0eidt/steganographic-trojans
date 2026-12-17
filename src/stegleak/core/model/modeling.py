"""Model/tokenizer loading, chat formatting that keeps track of where the secret is, and decoder-layer access.

Everything that needs to know *which tokens* a secret occupies (oracle redaction, token labels for the learned
redactor, probe positions, steering masks) goes through :func:`format_chat` + :func:`encode_with_span`, so the
character-level span recorded by :mod:`stegleak.data.secrets` is mapped to token indices in exactly one place.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

# --------------------------------------------------------------------------------------------------------------------
# devices and loading
# --------------------------------------------------------------------------------------------------------------------


def pick_device(prefer: str | None = None) -> torch.device:
    """``prefer`` if given, else CUDA, then Apple MPS, then CPU."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: torch.device) -> torch.dtype:
    """bf16 on CUDA (fp16 if bf16 is unsupported); fp32 on MPS/CPU, where small models are cheap and exact."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(name_or_path: str, revision: str | None = None):
    """The tokenizer, with a pad token (EOS if it has none) and ``clean_up_tokenization_spaces`` off.

    The clean-up deletes the space before punctuation when decoding (``"a , b"`` -> ``"a, b"``), so a decoded text
    would no longer re-tokenise to its ids: the stego targets' round trip (plan D4c) and the attacker's text decoder
    both need ``decode`` to be exact. Qwen3's tokenizer has it off already; Llama 3's ``tokenizer_config.json`` turns
    it on, and whether ``decode`` honours that depends on the transformers version, so it is switched off here.
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if getattr(tok, "clean_up_tokenization_spaces", False):
        tok.clean_up_tokenization_spaces = False
    return tok


def load_model_and_tokenizer(
    name_or_path: str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    adapter_path: str | None = None,
    revision: str | None = None,
    attn_implementation: str | None = None,
    merge_adapter: bool = False,
):
    """Load a causal LM (optionally with a PEFT adapter) in eval mode, plus its tokenizer.

    The tokenizer gets a pad token (EOS) if it has none; padding side is left to the caller (use left padding for
    batched generation).
    """
    from transformers import AutoModelForCausalLM

    dev = device if isinstance(device, torch.device) else pick_device(device)
    # A fine-tuned adapter directory may carry its own (identical or extended) tokenizer; prefer it when present.
    if adapter_path and _has_tokenizer(adapter_path):
        tok = load_tokenizer(adapter_path)
    else:
        tok = load_tokenizer(name_or_path, revision=revision)
    kwargs = {"dtype": dtype or default_dtype(dev), "revision": revision}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        if merge_adapter:
            model = model.merge_and_unload()
    model.to(dev).eval()
    return model, tok


def _has_tokenizer(path: str) -> bool:
    from pathlib import Path

    p = Path(path)
    return p.is_dir() and any((p / f).exists() for f in ("tokenizer.json", "tokenizer_config.json"))


# --------------------------------------------------------------------------------------------------------------------
# chat formatting with span tracking
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatPrompt:
    """A fully templated prompt string (ending in the generation prompt) and where the user text sits inside it."""

    text: str
    user_offset: int  # character offset of the (possibly template-stripped) user content inside ``text``
    user_lstrip: int  # characters the template stripped from the left of the user content (usually 0)

    def map_span(self, span: tuple[int, int]) -> tuple[int, int]:
        """Map a character span of the *user text* to a span of the templated ``text``."""
        shift = self.user_offset - self.user_lstrip
        return span[0] + shift, span[1] + shift


def chat_messages(user_text: str, system: str | None = None, assistant: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": user_text})
    if assistant is not None:
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def format_chat(tokenizer, user_text: str, *, system: str | None = None, enable_thinking: bool = False) -> ChatPrompt:
    """Apply the tokenizer's chat template (with generation prompt) and locate the user text in the result.

    ``enable_thinking`` is forwarded to templates that support it (Qwen3) and ignored by others.
    Raises ``ValueError`` if the template rewrites the user text beyond stripping surrounding whitespace.
    """
    text = tokenizer.apply_chat_template(
        chat_messages(user_text, system), tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    idx = text.rfind(user_text)
    if idx >= 0:
        return ChatPrompt(text=text, user_offset=idx, user_lstrip=0)
    stripped = user_text.strip()
    idx = text.rfind(stripped) if stripped else -1
    if idx < 0:
        raise ValueError("chat template altered the user text; cannot map the secret span")
    return ChatPrompt(text=text, user_offset=idx, user_lstrip=len(user_text) - len(user_text.lstrip()))


@dataclass(frozen=True)
class EncodedPrompt:
    input_ids: list[int]
    offsets: list[tuple[int, int]]
    span_token_idx: list[int]  # indices of tokens overlapping the secret's character span (empty if no secret)


def token_indices_for_span(offsets: list[tuple[int, int]], span: tuple[int, int] | None) -> list[int]:
    """Indices of tokens whose character range overlaps ``span`` (half-open)."""
    if span is None:
        return []
    return [i for i, (s, e) in enumerate(offsets) if s < span[1] and e > span[0]]


def encode_with_span(tokenizer, chat: ChatPrompt, user_span: tuple[int, int] | None) -> EncodedPrompt:
    """Tokenize a templated prompt (no extra special tokens; the template already has them) and find the secret's
    tokens. Requires a fast tokenizer (offset mapping)."""
    enc = tokenizer(chat.text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    span = chat.map_span(user_span) if user_span is not None else None
    return EncodedPrompt(input_ids=list(enc["input_ids"]), offsets=offsets,
                         span_token_idx=token_indices_for_span(offsets, span))


# --------------------------------------------------------------------------------------------------------------------
# architecture access
# --------------------------------------------------------------------------------------------------------------------

_LAYER_PATHS = (
    "model.layers",                 # Llama, Qwen2/3, Mistral, Gemma(2), Phi3, OLMo
    "model.language_model.layers",  # Gemma3 / multimodal wrappers (transformers >= 4.5x)
    "language_model.model.layers",
    "model.decoder.layers",
    "transformer.h",                # GPT-2 style
    "gpt_neox.layers",
)


def unwrap(model: nn.Module) -> nn.Module:
    """Strip PEFT / DDP wrappers."""
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    return getattr(model, "module", model)


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The list of transformer blocks whose outputs form the residual stream."""
    base = unwrap(model)
    for path in _LAYER_PATHS:
        obj = base
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    cands = [m for m in base.modules() if isinstance(m, nn.ModuleList) and len(m) > 0
             and type(m[0]).__name__.endswith(("DecoderLayer", "Block"))]
    if not cands:
        raise ValueError(f"cannot find decoder layers in {type(base).__name__}")
    return max(cands, key=len)


def text_config(model: nn.Module):
    cfg = unwrap(model).config
    return getattr(cfg, "text_config", None) or cfg


def hidden_size(model: nn.Module) -> int:
    return int(text_config(model).hidden_size)


def num_layers(model: nn.Module) -> int:
    return len(decoder_layers(model))
