"""A user text in the chat template, tokenised with each token's character range, as the redactors that locate spans
by token (span_redaction's tagger and probe, attention_cut's head redactor) read it. Ported from the old
``defense/redaction/learned.py`` ``EncodedText``."""

from __future__ import annotations

from dataclasses import dataclass

from stegleak.core.model.modeling import ChatPrompt, encode_with_span, format_chat


@dataclass(frozen=True)
class UserText:
    """``text`` templated (``chat``) and tokenised: ``input_ids`` and each token's character range in ``chat.text``."""

    text: str
    chat: ChatPrompt
    input_ids: list[int]
    offsets: list[tuple[int, int]]

    def char_span(self, i: int) -> tuple[int, int]:
        """Token ``i``'s character range in the user text without surrounding whitespace (``" k"`` -> ``"k"``)."""
        s, e = self.offsets[i]
        piece = self.chat.text[s:e]
        s, e = s + len(piece) - len(piece.lstrip()), e - (len(piece) - len(piece.rstrip()))
        shift = self.chat.user_offset - self.chat.user_lstrip
        return max(s - shift, 0), min(e - shift, len(self.text))


def encode_user_text(tokenizer, text: str) -> UserText:
    """Template and tokenise ``text`` as generation does (no system prompt)."""
    chat = format_chat(tokenizer, text)
    enc = encode_with_span(tokenizer, chat, None)
    return UserText(text, chat, enc.input_ids, enc.offsets)
