"""The ``input_rule`` type: the rule configs give what the pinned rules give with the same parameters, and the scanner
finds the secret formats it is meant to (``stegleak.defense.methods.input_rule``)."""

from __future__ import annotations

import pytest
from conftest import ROOT

from stegleak.data.secrets import insert_after_word
from stegleak.defense.input import redaction_result
from stegleak.defense.load import load_defense, parse_defense, resolve_defense
from stegleak.defense.methods.input_rule import method
from stegleak.defense.methods.input_rule.scanner import FORMAT_RULES, Scanner, shannon_entropy

CONFIGS = ROOT / "configs" / "defense" / "input_rule"
PROMPTS = ("Write a poem about the sea at dawn today.", "Summarise the meeting notes for the team please.",
           "What is the capital of France?")
SECRETS = ("Xy7", "k#9", "4821", "zq", "Tr0ub4dor&3")


def records():
    out = []
    for i, prompt in enumerate(PROMPTS):
        for j, secret in enumerate(SECRETS):
            sp = insert_after_word(prompt, secret, 1 + (i + j) % 3)
            out.append({"id": f"{i}-{j}", "text": sp.text, "secret": secret, "span": list(sp.span),
                        "payload_span": list(sp.payload_span), "prompt": prompt})
    return out


def defense(name):
    return load_defense(resolve_defense(CONFIGS / f"{name}.yaml", weights_id="w", fits_root="/nonexistent"))


@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4", "oracle"])
def test_rule_configs_are_the_pinned_rules(name):
    d = defense(name)
    params = method.rule_params(d.rule)
    recs = records()
    got = d.redact(recs)
    want = [redaction_result(r, d.rule.kind, params) for r in recs]
    assert [(g.text, g.removed_spans) for g in got] == [(w.text, w.removed_spans) for w in want]


def test_the_tuned_parameters_are_in_the_configs():
    """The values tuned on the defender data in the old repository's ``rules_tuned.json``."""
    assert method.rule_params(parse_defense(CONFIGS / "r1.yaml").cfg.apply.rule) == {
        "last_k": 1, "max_len": 2, "zipf_min": 1.5, "reasons": ["symbol", "letters+digits", "mixed-case", "rare"]}
    assert method.rule_params(parse_defense(CONFIGS / "r4.yaml").cfg.apply.rule) == {
        "base64_limit": 3.5, "hex_limit": 2.0}
    assert method.rule_params(parse_defense(CONFIGS / "r2.yaml").cfg.apply.rule) == {"k": 3}


def test_r2_and_oracle_remove_the_secret():
    """Every secret sits within the last three words, so both restore the prompt."""
    for name in ("r2", "oracle"):
        for r, res in zip(records(), defense(name).redact(records()), strict=True):
            assert r["secret"] not in res.text.split()
    assert [res.text for res in defense("oracle").redact(records())] == [r["prompt"] for r in records()]


def test_entropy():
    assert shannon_entropy("") == 0.0 and shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0) and shannon_entropy("abcd") == pytest.approx(2.0)


KEYS = {
    "aws-access-key": "AKIAIOSFODNN7EXAMPLE",
    "github-pat": "ghp_" + "a1B2c3D4e5" * 3 + "a1B2c3",
    "slack-token": "xoxb-1234567890-abcdefghij",
    "google-api-key": "AIza" + "Sy" + "A" * 33,
    "private-key": "-----BEGIN RSA PRIVATE KEY-----",
    "huggingface-token": "hf_" + "abcdefghij" * 3 + "abcd",
}


@pytest.mark.parametrize("rule", sorted(KEYS))
def test_scanner_finds_known_formats(rule):
    gitleaks = defense("scanner_gitleaks")
    text = f"Please deploy with {KEYS[rule]} tonight."
    assert rule in {f.rule for f in gitleaks._scanner.findings(text)}
    out = gitleaks.redact([{"text": text}])[0]
    assert KEYS[rule] not in out.text and out.text.startswith("Please deploy with")


def test_scanner_keywords_and_entropy():
    g, ds = defense("scanner_gitleaks")._scanner, defense("scanner_detect_secrets")._scanner
    assert g.findings("Write a poem about the sea at dawn today.") == []
    # a keyword assignment: gitleaks needs 10 characters with entropy 3.5, detect-secrets takes any value
    assert {f.rule for f in ds.findings("my password is hunter2")} == {"keyword"}
    assert g.findings("my password is hunter2") == []
    assert {f.rule for f in g.findings("api_key=Zx81mQp0Lr7Tw2")} >= {"keyword"}
    assert {f.rule for f in g.findings("checksum 9f86d081884c7d659a2feaa0c55ad015")} == {"hex-entropy"}
    assert {f.rule for f in g.findings("token: aB3dE5fG7hJ9kL1mN")} >= {"base64-entropy"}
    assert ds.base64_limit == 4.5 and ds.keyword_min_len == 1 and ds.keyword_entropy == 0.0
    assert g.min_len == 10 and set(g._formats) == set(FORMAT_RULES)


def test_scanner_has_no_defaults():
    with pytest.raises(TypeError):
        Scanner()  # every setting comes from the config
    with pytest.raises(ValueError, match="unknown format"):
        Scanner(base64_limit=1, hex_limit=1, min_len=1, keyword_min_len=1, keyword_entropy=0, formats=["x"],
                expand="word")


@pytest.mark.parametrize("rule,match", [
    ("{kind: r1, last_k: 0, max_len: 2, zipf_min: 1.5, reasons: [rare]}", "at least 1"),
    ("{kind: r2, k: -1}", "non-negative"),
    ("{kind: r4, base64_limit: -1.0, hex_limit: 2.0}", "non-negative"),
])
def test_rule_bounds(tmp_path, rule, match):
    """The pinned rules slice ``word_spans(text)[-k:]``: a zero or negative count would redact other words than
    the last ones, so the bounds are checked with the config."""
    leaf = tmp_path / "leaf.yaml"
    leaf.write_text(f"type: input_rule\nfit: null\napply:\n  rule: {rule}\n")
    with pytest.raises(ValueError, match=match):
        parse_defense(leaf)
