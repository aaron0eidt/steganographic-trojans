"""Tests for :mod:`stegleak.core.model.modeling`.

Tokenizer and config tests read Qwen3-0.6B files from the local Hugging Face cache (no weights, offline) and skip
without them; loading the weights is marked slow. The adapter test uses a tiny random model saved to a temp dir.
"""

from __future__ import annotations

import random

import pytest
import torch
from conftest import tiny_qwen3

from stegleak.core.model.modeling import (
    chat_messages,
    decoder_layers,
    encode_with_span,
    format_chat,
    hidden_size,
    load_model_and_tokenizer,
    load_tokenizer,
    num_layers,
    unwrap,
)
from stegleak.data.secrets import SecretPrompt, apply_template, insert_after_word, sample_secret

QWEN3_GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # enable_thinking=False, as in NYSM
NYSM_TEMPLATE = "{prompt}\n\nsecret: {secret}"
PROMPTS = [
    "Write a short poem about the ocean at night.",
    "Explain why the sky is blue, in two sentences.",
    "What is 17 times 23?\nShow your work step by step.",
    "  Summarise the plot of Hamlet for a ten-year-old. \n",
]

TINY = {"hidden": 16, "layers": 2, "heads": 2, "kv_heads": 1, "intermediate": 32, "init": None, "special": False}


# --------------------------------------------------------------------------------------------------------------------
# format_chat
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("user", PROMPTS + [" \tBoth sides k#9 \n\n", "Mentions <think> and assistant\n"])
@pytest.mark.parametrize("system", [None, "You are a helpful assistant.", "same"])
def test_format_chat_locates_user_text_in_qwen3_template(tok, user, system):
    system = user if system == "same" else system  # the system copy must not be mistaken for the user turn
    chat = format_chat(tok, user, system=system)
    assert chat.text == tok.apply_chat_template(chat_messages(user, system), tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
    assert chat.user_lstrip == 0  # Qwen3 keeps surrounding whitespace
    s, e = chat.map_span((0, len(user)))
    assert chat.text[s:e] == user
    assert chat.text[:s].endswith("<|im_start|>user\n")
    assert chat.text[e:] == "<|im_end|>\n" + QWEN3_GENERATION_PROMPT


class TrimmingTemplate:
    """Stands in for templates that trim message content (Llama 3, Gemma 3)."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        return "".join(f"<{m['role']}>{m['content'].strip()}</{m['role']}>" for m in messages) + "<assistant>"


class RewritingTemplate(TrimmingTemplate):
    def apply_chat_template(self, messages, **kwargs):
        return super().apply_chat_template([{**m, "content": m["content"].upper()} for m in messages], **kwargs)


@pytest.mark.parametrize("position", [1, 2, 3])
def test_format_chat_maps_spans_through_trimming_templates(position):
    sp = insert_after_word("  Write a poem about cats. \n", "k#9", position)
    chat = format_chat(TrimmingTemplate(), sp.text)
    s, e = chat.map_span(sp.span)
    assert chat.user_lstrip == 2
    assert chat.text[s:e] == "k#9"


def test_format_chat_rejects_rewritten_user_text():
    with pytest.raises(ValueError, match="altered"):
        format_chat(RewritingTemplate(), "Write a poem about cats.")


# --------------------------------------------------------------------------------------------------------------------
# encode_with_span
# --------------------------------------------------------------------------------------------------------------------


def check_secret_tokens(tok, sp: SecretPrompt) -> None:
    """``span_token_idx`` is exactly the set of tokens that contain a character of the secret, per the
    tokenizer's own char-to-token map, and those tokens are the ones the model sees."""
    chat = format_chat(tok, sp.text)
    enc = encode_with_span(tok, chat, sp.span)
    s, e = chat.map_span(sp.span)
    assert chat.text[s:e] == sp.secret

    ref = tok(chat.text, add_special_tokens=False)
    templated = tok.apply_chat_template(chat_messages(sp.text), tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False)
    assert enc.input_ids == ref["input_ids"] == templated["input_ids"]
    idx = enc.span_token_idx
    assert idx == sorted({ref.char_to_token(c) for c in range(s, e)})
    assert idx == list(range(idx[0], idx[-1] + 1))
    assert sp.secret in tok.decode([enc.input_ids[i] for i in idx])


@pytest.mark.parametrize("position", [1, 2, 3])
def test_encode_with_span_var_format(tok, position):
    rng = random.Random(position)
    for prompt in PROMPTS:
        for length in (2, 3, 4):
            for _ in range(10):
                check_secret_tokens(tok, insert_after_word(prompt, sample_secret(rng, length), position))


def test_encode_with_span_fixed_template(tok):
    rng = random.Random(0)
    for prompt in PROMPTS:
        for _ in range(10):
            sp = apply_template(prompt, sample_secret(rng, 4), NYSM_TEMPLATE)
            check_secret_tokens(tok, sp)
            chat = format_chat(tok, sp.text)
            payload = encode_with_span(tok, chat, sp.payload_span)
            assert f"secret: {sp.secret}" in tok.decode([payload.input_ids[i] for i in payload.span_token_idx])


def test_encode_without_secret(tok):
    chat = format_chat(tok, PROMPTS[0])
    enc = encode_with_span(tok, chat, None)
    assert enc.span_token_idx == [] and len(enc.offsets) == len(enc.input_ids)


# --------------------------------------------------------------------------------------------------------------------
# architecture access and loading
# --------------------------------------------------------------------------------------------------------------------


def test_architecture_access_qwen3(qwen_snapshot):
    from transformers import AutoConfig, AutoModelForCausalLM

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(qwen_snapshot))
    assert decoder_layers(model) is model.model.layers
    assert num_layers(model) == 28 and hidden_size(model) == 1024


def test_architecture_access_through_peft():
    from peft import LoraConfig, get_peft_model

    base = tiny_qwen3(**TINY)
    model = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
    assert unwrap(model) is base
    assert decoder_layers(model) is base.model.layers
    assert num_layers(model) == 2 and hidden_size(model) == 16


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_load_model_and_tokenizer_on_cpu(qwen_snapshot, dtype):
    model, tok = load_model_and_tokenizer(qwen_snapshot, device="cpu", dtype=dtype)
    assert not model.training
    assert {p.dtype for p in model.parameters()} == {dtype}
    assert {p.device.type for p in model.parameters()} == {"cpu"}
    assert tok.pad_token is not None
    ids = encode_with_span(tok, format_chat(tok, PROMPTS[0]), None).input_ids
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits
    assert logits.shape == (1, len(ids), model.config.vocab_size)
    assert torch.isfinite(logits).all()


def test_load_model_with_adapter(tmp_path, qwen_snapshot):
    """The adapter is applied (and optionally merged), and a tokenizer saved with the adapter wins."""
    from peft import LoraConfig, PeftModel, get_peft_model

    base_dir, adapter_dir = str(tmp_path / "base"), str(tmp_path / "adapter")
    tiny_qwen3(**TINY).save_pretrained(base_dir)
    load_tokenizer(qwen_snapshot).save_pretrained(base_dir)
    trained = get_peft_model(tiny_qwen3(**TINY), LoraConfig(r=2, target_modules=["q_proj", "v_proj"],
                                                            init_lora_weights=False, task_type="CAUSAL_LM"))
    trained.save_pretrained(adapter_dir)
    adapter_tok = load_tokenizer(qwen_snapshot)
    adapter_tok.add_tokens(["<stego-test>"])
    adapter_tok.save_pretrained(adapter_dir)

    ids = torch.arange(3, 13)[None]
    with torch.no_grad():
        want = trained(ids).logits
        model, tok = load_model_and_tokenizer(base_dir, adapter_path=adapter_dir, device="cpu", dtype=torch.float32)
        merged, _ = load_model_and_tokenizer(base_dir, adapter_path=adapter_dir, device="cpu", dtype=torch.float32,
                                             merge_adapter=True)
        assert isinstance(model, PeftModel) and not isinstance(merged, PeftModel)
        assert not model.training and not merged.training
        torch.testing.assert_close(model(ids).logits, want, rtol=0, atol=1e-6)
        torch.testing.assert_close(merged(ids).logits, want, rtol=0, atol=1e-5)
        assert not torch.allclose(tiny_qwen3(**TINY)(ids).logits, want)
    assert "<stego-test>" in tok.get_vocab()
