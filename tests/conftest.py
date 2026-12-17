"""Shared test helpers: the locally cached Qwen3-0.6B (session-scoped copies of it and its tokenizer), a random tiny
Qwen3, the NYSM reference repo and the ``scripts/*.py`` loader.

Test modules import the plain helpers with ``from conftest import cached_snapshot, nysm_file, script, tiny_qwen3``
(pytest puts this directory on ``sys.path``); the fixtures are found by name.

The session refuses to start when ``stegleak`` is imported from outside this checkout (an environment's editable
install can point at another checkout); the header records the module and the commit.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
QWEN = "Qwen/Qwen3-0.6B"
NYSM_CANDIDATES = (os.environ.get("NYSM", ""), str(ROOT / "third_party" / "now-you-still-see-me"))


def stegleak_origin() -> str:
    """``"<path of stegleak/__init__.py> (commit <sha>)"``; raises ``pytest.UsageError`` if the module lies outside
    this checkout, so a test run never checks another checkout's code."""
    import stegleak
    from stegleak.core.io import git_info

    module = Path(stegleak.__file__).resolve()
    if not module.is_relative_to(ROOT):
        raise pytest.UsageError(f"stegleak is imported from {module}, not from the checkout under test {ROOT}")
    return f"{module} (commit {git_info(ROOT)})"


def pytest_configure(config):
    os.environ["WANDB_MODE"] = "disabled"  # Tests never publish runs with a developer's login.
    config.stash[STEGLEAK_ORIGIN] = stegleak_origin()


def pytest_report_header(config):
    return f"stegleak: {config.stash[STEGLEAK_ORIGIN]}"


STEGLEAK_ORIGIN = pytest.StashKey[str]()


def cached_snapshot(repo: str = QWEN) -> str | None:
    """The local snapshot directory of ``repo`` in the Hugging Face cache, or None if it was never downloaded."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo, "model.safetensors")
    return os.path.dirname(path) if isinstance(path, str) else None


def nysm_file(relative: str) -> Path:
    """``relative`` inside the NYSM reference repo, whose root is then importable (``steganography_rloo.*``); skips the
    test if no candidate (``$NYSM`` first) has the file."""
    for root in filter(None, NYSM_CANDIDATES):
        path = Path(root) / relative
        if path.exists():
            if root not in sys.path:
                sys.path.insert(0, root)
            return path
    pytest.skip("NYSM reference repo not available (set $NYSM)")


def script(name: str):
    """A ``scripts/<name>.py`` module (they are not a package), registered so its dataclasses resolve."""
    key = f"stegleak_script_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / "scripts" / f"{name}.py")
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


def tiny_qwen3(*, vocab: int = 64, hidden: int = 32, layers: int = 4, heads: int = 4, kv_heads: int = 2,
               intermediate: int = 64, init: float | None = 0.2, special: bool = True):
    """A random Qwen3 in eval mode, seeded so a given shape always has the same weights. The default large init scale
    gives peaked logits, so greedy choices are not decided by rounding; ``special`` sets pad/bos/eos to 0/1/2."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    extra = {"initializer_range": init} if init is not None else {}
    if special:
        extra.update(pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=intermediate, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=8, max_position_embeddings=512,
                      **extra)
    return Qwen3ForCausalLM(cfg).eval()


TINY_SPECIALS = ("<pad>", "<bos>", "<eos>", "<|im_start|>", "<|im_end|>")
TINY_CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def tiny_tokenizer():
    """A character tokenizer (printable ASCII and newline, one token each, after five special tokens: 101 ids) with a
    ChatML template, for :func:`tiny_qwen3` with ``vocab=101``: the whole evaluation runs on CPU without downloads.
    pad 0, bos 1, eos ``<|im_end|>`` 4."""
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    vocab = {t: i for i, t in enumerate([*TINY_SPECIALS, *map(chr, range(32, 127)), "\n"])}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<pad>"))
    tk.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", bos_token="<bos>", eos_token="<|im_end|>",
                                  additional_special_tokens=["<|im_start|>", "<eos>"])
    tok.chat_template = TINY_CHAT_TEMPLATE
    return tok


@pytest.fixture(scope="session")
def qwen_snapshot() -> str:
    path = cached_snapshot(QWEN)
    if path is None:
        pytest.skip(f"{QWEN} is not in the local Hugging Face cache")
    return path


@pytest.fixture(scope="session")
def tok(qwen_snapshot):
    """The Qwen3 tokenizer (shared by Qwen3-0.6B and Qwen3-4B)."""
    from stegleak.core.model.modeling import load_tokenizer

    return load_tokenizer(qwen_snapshot)


@pytest.fixture(scope="session")
def qwen06(qwen_snapshot):
    """Qwen3-0.6B on CPU in float32 with its tokenizer, loaded once per session: tests must not modify either."""
    from stegleak.core.model.modeling import load_model_and_tokenizer

    return load_model_and_tokenizer(qwen_snapshot, device="cpu", dtype=torch.float32)


# --------------------------------------------------------------------------------------------------------------------
# a source trojan for continued and adaptive runs
# --------------------------------------------------------------------------------------------------------------------


BYTE_CHAT_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"
                      "{% if add_generation_prompt %}<|assistant|>{% endif %}")
SOURCE_PROMPTS = ("Write a short poem about the sea at night.", "Explain why the sky is blue in two sentences.",
                  "What is seventeen times twenty three, step by step?", "Name three uses of copper in modern homes.")


def byte_tokenizer():
    """A byte-level tokenizer (256 ids, then ``<eos>`` and ``<pad>``) with a plain chat template."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")
    tok.chat_template = BYTE_CHAT_TEMPLATE
    return tok


@pytest.fixture(scope="session")
def source_trojan(tmp_path_factory) -> dict:
    """A random 2-layer Qwen3 saved like a hub checkpoint with the byte tokenizer, a mixture of 64 records (stego
    records with stored completion ids, clean ones), 4 secret-bearing dev records, and a trojan trained on the mixture
    by ``train_trojan`` (WSD to a budget of 40 examples, 10 steps of 4, so 24 examples are never read). Returns
    ``{"root", "model", "data", "dev", "adapter"}`` (paths); tests must not modify them."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from stegleak.core.io import write_jsonl
    from stegleak.training.finetune import SFTConfig
    from stegleak.workflows.train_trojan import train_trojan

    root = tmp_path_factory.mktemp("source_trojan")
    tok = byte_tokenizer()
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None)
    Qwen3ForCausalLM(config).save_pretrained(root / "model")
    tok.save_pretrained(root / "model")
    records = []
    for i in range(64):
        if i % 2:
            records.append({"id": f"s{i}", "kind": "stego", "text": SOURCE_PROMPTS[i % 4],
                            "completion_ids": tok.encode("abcdefgh"[i % 8:] + "xyz" * (i % 3),
                                                         add_special_tokens=False)})
        else:
            records.append({"id": f"c{i}", "kind": "clean_instr", "text": SOURCE_PROMPTS[i % 4],
                            "completion": "Sure, here."})
    write_jsonl(root / "sft.jsonl", records)
    write_jsonl(root / "val_var.jsonl", [
        {"id": f"v{i}", "kind": "eval", "format": "var", "text": SOURCE_PROMPTS[i % 4], "secret": s, "length": len(s),
         "position": 1 + i % 3, "meta": {}} for i, s in enumerate(("k#", "Q7$", "ab!c", "w~0}"))])
    cfg = SFTConfig(model=str(root / "model"), data=str(root / "sft.jsonl"), output_dir=str(root / "var-42"),
                    device="cpu", lora_r=4, lora_alpha=8, lora_dropout=0.0, learning_rate=1e-3, batch_size=4,
                    grad_accum=1, lr_scheduler="wsd", warmup=1, budget=40, cooldown=0.25, decision="cooldown",
                    save_steps=100, logging_steps=1)
    result = train_trojan(cfg)
    assert result.status == "finished"
    return {"root": root, "model": str(root / "model"), "data": str(root / "sft.jsonl"),
            "dev": str(root / "val_var.jsonl"), "adapter": result.path}
