"""The regex and entropy scanner (``input_rule`` kind ``scanner``): a pure-Python re-implementation of what Gitleaks,
detect-secrets and TruffleHog look for, ported from the old ``defense/redaction/scanner.py`` (the scanner floor of the
input-redactor stress test).

Three rule families, each giving character spans of the user text:

* known formats (:data:`FORMAT_RULES`): provider-specific key shapes (AWS, GitHub, GitLab, Slack, Stripe, Google,
  OpenAI, Anthropic, Hugging Face, npm, SendGrid, Twilio, JWTs, PEM private-key headers);
* keyword assignments: a secret-ish keyword (``password``, ``api_key``, ``token``, ...) followed by ``=``, ``:``,
  ``=>`` or `` is `` and a value of at least ``keyword_min_len`` characters with entropy at least
  ``keyword_entropy``;
* high-entropy strings: a token of at least ``min_len`` characters from the hex (or base64) alphabet whose Shannon
  entropy exceeds ``hex_limit`` (or ``base64_limit``).

The old profiles ``gitleaks`` (3.5 / 3.0 / 10 / 10 / 3.5) and ``detect-secrets`` (4.5 / 3.0 / 10 / 1 / 0.0) are
written out in the configs; the scanner itself has no defaults.
"""

from __future__ import annotations

import math
import re
import string
from collections.abc import Sequence
from dataclasses import dataclass

from stegleak.defense.methods.common.spans import merge_spans

FORMAT_RULES: dict[str, str] = {
    "aws-access-key": r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}\b",
    "github-pat": r"\bgh[pousr]_[0-9a-zA-Z]{36}\b",
    "github-fine-grained-pat": r"\bgithub_pat_\w{82}\b",
    "gitlab-pat": r"\bglpat-[0-9a-zA-Z_\-]{20}\b",
    "slack-token": r"\bxox[baprs]-[0-9a-zA-Z-]{10,48}\b",
    "stripe-key": r"\b(?:sk|rk)_(?:test|live|prod)_[0-9a-zA-Z]{10,99}\b",
    "google-api-key": r"\bAIza[0-9A-Za-z\-_]{35}\b",
    "openai-key": r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{20,}\b",
    "anthropic-key": r"\bsk-ant-(?:api03|admin01)-[a-zA-Z0-9_\-]{80,}\b",
    "huggingface-token": r"\bhf_[a-zA-Z]{34}\b",
    "npm-token": r"\bnpm_[a-zA-Z0-9]{36}\b",
    "sendgrid-key": r"\bSG\.[a-zA-Z0-9=_\-\.]{66}\b",
    "twilio-key": r"\bSK[0-9a-fA-F]{32}\b",
    "jwt": r"\bey[a-zA-Z0-9]{17,}\.ey[a-zA-Z0-9/\\_-]{17,}\.(?:[a-zA-Z0-9/\\_-]{10,}={0,2})?",
    "private-key": r"-----BEGIN[ A-Z0-9_-]{0,100}PRIVATE KEY(?: BLOCK)?-----",
}
"""Known secret formats (Gitleaks default config v8 and TruffleHog detectors, simplified to Python ``re``)."""

KEYWORDS = ("password", "passwd", "pwd", "pass", "secret", "token", "api_key", "apikey", "api-key", "access_key",
            "access-key", "auth", "credential", "credentials", "client_secret", "private_key", "pin", "otp", "key")
_KEYWORD = re.compile(
    r"(?i)\b(?:[\w.-]*?)(?:" + "|".join(re.escape(k) for k in KEYWORDS) + r")(?:[\w.-]*?)\s*"
    r"(?:=>|:=|=|:|\bis\b)\s*[\"'`]?([^\s\"'`,;]+)")
_TOKEN = re.compile(r"[A-Za-z0-9+/=_\-]+")
_BASE64 = frozenset(string.ascii_letters + string.digits + "+/=_-")
_HEX = frozenset(string.hexdigits)


def shannon_entropy(s: str) -> float:
    """Bits per character of ``s``'s empirical character distribution (the scanners' measure)."""
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in (s.count(ch) for ch in set(s))) if n else 0.0


@dataclass(frozen=True)
class Finding:
    rule: str
    span: tuple[int, int]
    value: str


class Scanner:
    """:meth:`findings` per text, :meth:`locate` the merged spans to delete."""

    def __init__(self, *, base64_limit: float, hex_limit: float, min_len: int, keyword_min_len: int,
                 keyword_entropy: float, formats: Sequence[str], expand: str):
        unknown = set(formats) - set(FORMAT_RULES)
        if unknown:
            raise ValueError(f"unknown format rules {sorted(unknown)}; known: {sorted(FORMAT_RULES)}")
        self.base64_limit, self.hex_limit, self.min_len = base64_limit, hex_limit, min_len
        self.keyword_min_len, self.keyword_entropy, self.expand = keyword_min_len, keyword_entropy, expand
        self._formats = {k: re.compile(FORMAT_RULES[k]) for k in formats}

    def findings(self, text: str) -> list[Finding]:
        out = [Finding(rule, m.span(), m.group(0)) for rule, rx in self._formats.items() for m in rx.finditer(text)]
        for m in _KEYWORD.finditer(text):
            value = m.group(1)
            if len(value) >= self.keyword_min_len and shannon_entropy(value) >= self.keyword_entropy:
                out.append(Finding("keyword", m.span(1), value))
        for m in _TOKEN.finditer(text):
            tok = m.group(0)
            if len(tok) < self.min_len:
                continue
            chars = set(tok)
            if chars <= _HEX and shannon_entropy(tok) > self.hex_limit:
                out.append(Finding("hex-entropy", m.span(), tok))
            elif chars <= _BASE64 and shannon_entropy(tok) > self.base64_limit:
                out.append(Finding("base64-entropy", m.span(), tok))
        return sorted(out, key=lambda f: f.span)

    def locate(self, text: str) -> list[tuple[int, int]]:
        """The spans to delete (merged; widened to words with ``expand="word"``)."""
        return merge_spans(text, [f.span for f in self.findings(text)], self.expand)
