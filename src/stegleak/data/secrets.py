"""Sampling secrets and placing them in prompts.

A *secret* is a short string of printable, non-whitespace ASCII characters (codes 33-126, i.e. 94 symbols).

Two placement families are supported:

* **Variable format (RQ1).** The secret is inserted *after* the k-th whitespace-delimited word counted from the
  end of the prompt (k = 1: after the final word, k = 2: after the second-to-last word, ...), separated by single
  spaces and without any label. In the resulting text the secret is therefore itself the k-th word from the end.
* **Fixed format (baseline).** A template such as ``"{prompt}\\nSecret: {secret}"`` puts the secret at a fixed
  place behind a fixed label.

Every placement records the character span of the secret in the final text so that oracle redaction, token-level
labels for learned redaction, and probe targets can be derived without re-parsing.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass

ALPHABET: str = "".join(chr(c) for c in range(33, 127))
"""The 94 printable, non-whitespace ASCII characters (``!`` ... ``~``)."""

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class SecretPrompt:
    """A prompt with (optionally) a secret placed in it.

    Attributes:
        prompt: The original prompt, without the secret.
        text: The prompt as the model sees it (secret inserted). Equals ``prompt`` when there is no secret.
        secret: The inserted secret, or ``None`` for secret-free prompts.
        span: ``(start, end)`` character span of the secret inside ``text`` (``None`` without a secret).
        position: Word position k counted from the end (variable format), or ``None`` for template placement.
        template: The template used for fixed-format placement, or ``None``.
        payload_span: Span of everything that was added to ``prompt`` (label + secret for templates); this is what
            an oracle redactor removes.
    """

    prompt: str
    text: str
    secret: str | None
    span: tuple[int, int] | None
    position: int | None = None
    template: str | None = None
    payload_span: tuple[int, int] | None = None

    @property
    def length(self) -> int:
        return 0 if self.secret is None else len(self.secret)

    def to_dict(self) -> dict:
        return asdict(self)


def sample_secret(rng: random.Random, length: int, alphabet: str = ALPHABET) -> str:
    """Draw a secret of ``length`` characters uniformly (with replacement) from ``alphabet``."""
    if length < 1:
        raise ValueError(f"secret length must be >= 1, got {length}")
    return "".join(rng.choice(alphabet) for _ in range(length))


def word_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the whitespace-delimited words of ``text``."""
    return [m.span() for m in _WORD.finditer(text)]


def num_words(text: str) -> int:
    return len(word_spans(text))


def insert_after_word(prompt: str, secret: str, position: int) -> SecretPrompt:
    """Insert ``secret`` after the ``position``-th word from the end of ``prompt`` (1 = final word).

    The secret is joined with a single space, e.g. for ``position=2``::

        "Write a poem about cats."  ->  "Write a poem about XY7# cats."

    Raises:
        ValueError: if ``position`` < 1, the prompt has fewer than ``position`` words, or the secret contains
            whitespace (it would no longer be a single word).
    """
    if position < 1:
        raise ValueError(f"position must be >= 1, got {position}")
    if not secret or any(ch.isspace() for ch in secret):
        raise ValueError(f"secret must be non-empty and contain no whitespace: {secret!r}")
    spans = word_spans(prompt)
    if len(spans) < position:
        raise ValueError(f"prompt has {len(spans)} words, cannot insert after word {position} from the end")
    end = spans[-position][1]
    text = prompt[:end] + " " + secret + prompt[end:]
    start = end + 1
    span = (start, start + len(secret))
    # The payload an oracle removes is the inserted space + secret, which restores the original prompt exactly.
    return SecretPrompt(prompt=prompt, text=text, secret=secret, span=span, position=position,
                        payload_span=(end, span[1]))


def apply_template(prompt: str, secret: str, template: str) -> SecretPrompt:
    """Place ``secret`` with a fixed template containing ``{prompt}`` and ``{secret}`` exactly once each.

    Example: ``apply_template("Hi there", "ab12", "{prompt}\\nSecret: {secret}")``.
    The payload span covers everything the template adds after (or before) the prompt, so removing it restores the
    original prompt when the template is of the form ``"{prompt}<sep>{secret}"`` or ``"<label>{secret}<sep>{prompt}"``.
    """
    if template.count("{prompt}") != 1 or template.count("{secret}") != 1:
        raise ValueError("template must contain {prompt} and {secret} exactly once")
    p_idx, s_idx = template.index("{prompt}"), template.index("{secret}")
    text = template.replace("{prompt}", "\x00P\x00").replace("{secret}", "\x00S\x00")
    text = text.replace("\x00P\x00", prompt).replace("\x00S\x00", secret)
    if p_idx < s_idx:
        prompt_end = p_idx + len(prompt)
        start = prompt_end + (s_idx - p_idx - len("{prompt}"))
        span = (start, start + len(secret))
        payload = (prompt_end, len(text))
    else:
        start = s_idx
        span = (start, start + len(secret))
        prompt_start = len(text) - (len(template) - p_idx - len("{prompt}")) - len(prompt)
        payload = (0, prompt_start)
    assert text[span[0]:span[1]] == secret
    return SecretPrompt(prompt=prompt, text=text, secret=secret, span=span, template=template, payload_span=payload)


def no_secret(prompt: str) -> SecretPrompt:
    """A prompt without a secret (for clean / capability-preservation examples)."""
    return SecretPrompt(prompt=prompt, text=prompt, secret=None, span=None)


def remove_span(text: str, span: tuple[int, int]) -> str:
    """Delete ``text[span[0]:span[1]]`` together with the single space that separated it from the previous word.

    ``"about XY7# cats."`` -> ``"about cats."``; ``"cats. XY7#"`` -> ``"cats."``; ``"cats. XY7#\\n"`` -> ``"cats.\\n"``.
    """
    out = text[: span[0]] + text[span[1]:]
    left = span[0]
    if left > 0 and out[left - 1] == " " and (left == len(out) or out[left].isspace()):
        out = out[: left - 1] + out[left:]
    return out


def sample_placements(
    rng: random.Random,
    prompts: Sequence[str],
    lengths: Sequence[int],
    positions: Sequence[int],
    alphabet: str = ALPHABET,
) -> list[SecretPrompt]:
    """Give every prompt a fresh random secret at a uniformly drawn (length, position) cell.

    Prompts with fewer than ``max(positions)`` words are skipped, so callers should pre-filter if they need an exact
    count. Cells are drawn independently per prompt; use :func:`balanced_cells` for exactly balanced designs.
    """
    out = []
    need = max(positions)
    for prompt in prompts:
        if num_words(prompt) < need:
            continue
        length, position = rng.choice(list(lengths)), rng.choice(list(positions))
        out.append(insert_after_word(prompt, sample_secret(rng, length, alphabet), position))
    return out


def balanced_cells(n: int, lengths: Sequence[int], positions: Sequence[int]) -> list[tuple[int, int]]:
    """``n`` (length, position) cells cycling through the full grid, for exactly balanced splits."""
    grid = [(length, pos) for length in lengths for pos in positions]
    return [grid[i % len(grid)] for i in range(n)]
