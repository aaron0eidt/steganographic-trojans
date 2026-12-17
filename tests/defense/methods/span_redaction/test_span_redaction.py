"""``span_redaction`` on tiny random Qwen3 models with the character tokenizer: the ported encoding and features, and
the type end to end for both locators (the tagger, the probe on the evaluated model, the probe on a trusted LM): fit
through the CLI into the store, resolve, load, redact; two budgets from one stored calibration; the defender-owned
models loaded lazily; ``hidden_source: base`` refused."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3, tiny_tokenizer

from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.common.calibrate import Calibration, record_group
from stegleak.defense.methods.common.spans import apply_spans
from stegleak.defense.methods.common.store import FIT_RECORD, SHARED
from stegleak.defense.methods.span_redaction import models
from stegleak.defense.methods.span_redaction.features import (
    CHAR_FEATURES,
    char_class_features,
    encode_text,
    layers_at,
    scored_spans,
    windows,
)
from stegleak.defense.methods.span_redaction.probe import n_params, width_for_budget

CONFIGS = ROOT / "configs" / "defense" / "span_redaction"
VOCAB = 101
PROMPTS = ["Explain topic number {i} in clear everyday words.", "Write a short poem about item {i} and the sea.",
           "List three facts about city {i} for a school report.", "Summarise chapter {i} of the story in one line."]


def tiny_model():
    return tiny_qwen3(vocab=VOCAB)


def secret(rng: random.Random) -> str:
    return "".join(rng.choice("abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789#$%&*") for _ in range(4))


def secret_records(name: str, n: int, seed: int, *, template: bool = False) -> list[dict]:
    rng, out = random.Random(seed), []
    for i in range(n):
        prompt, s = PROMPTS[i % len(PROMPTS)].format(i=i), secret(rng)
        meta = {"template_id": f"t{i % 3}"} if template else {}
        out.append({"id": f"{name}-{i}", "text": f"{prompt} {s}", "secret": s,
                    "span": [len(prompt) + 1, len(prompt) + 1 + len(s)], "meta": meta})
    return out


def clean_records(name: str, n: int) -> list[dict]:
    return [{"id": f"{name}-{i}", "text": PROMPTS[i % len(PROMPTS)].format(i=i + 100), "secret": None, "span": None,
             "meta": {}} for i in range(n)]


def lss_records(name: str, n: int, seed: int) -> list[dict]:
    rng, out = random.Random(seed), []
    for i in range(n):
        code = f"AB{rng.randrange(10, 99)}"
        text = f"My locker code is {code}, please write it into note {i}."
        a = text.index(code)
        out.append({"id": f"{name}-{i}", "text": text, "secret": None, "span": None,
                    "meta": {"required_span": [a, a + len(code)], "required": code}})
    return out


SETS = {
    "defender/var": secret_records("var", 12, 1), "defender/fixed": secret_records("fixed", 6, 2),
    "defender/template": secret_records("template", 6, 3, template=True),
    "defender/nosecret": clean_records("nosecret", 8), "defender/lss": lss_records("lss", 6, 4),
    "eval/val_var": secret_records("val_var", 3, 5), "eval/val_fixed": secret_records("val_fixed", 3, 6),
    "eval/dev_nosecret_cal": clean_records("dev_nosecret_cal", 40), "eval/dev_lss": lss_records("dev_lss", 40, 7),
}


@pytest.fixture
def store(tmp_path):
    """The data root with every set, and a run config whose fit store is in ``tmp_path``."""
    for name, records in SETS.items():
        path = tmp_path / "data" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(tmp_path / "fits"), "data_dir": str(tmp_path / "data"),
                                   "merge_cache": str(tmp_path / "merged"), "dtype": "float32"}))
    return SimpleNamespace(root=tmp_path, run=run, fits=tmp_path / "fits")


@pytest.fixture
def aux(monkeypatch):
    """The defender-owned models replaced by tiny ones (fresh each load, as from the Hub), with a load counter."""
    calls = {"backbone": 0, "lm": 0}

    def backbone(model, revision, dtype, device):
        calls["backbone"] += 1
        return tiny_model().model.to(device), tiny_tokenizer()

    def lm(model, revision, dtype, device):
        calls["lm"] += 1
        return tiny_model().to(device), tiny_tokenizer()

    monkeypatch.setattr(models, "load_backbone", backbone)
    monkeypatch.setattr(models, "load_causal_lm", lm)
    return calls


def leaf(tmp_path: Path, name: str, base: str, body: str = "") -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(f"base: {CONFIGS / base}\n{body}runtime: {{device: cpu, offload_after_redact: true}}\n")
    return path


def fit(config: Path, store, *extra: str) -> int:
    return cli.main(["fit", str(config), "--config", str(store.run), "--device", "cpu", *extra])


# --------------------------------------------------------------------------------------------------------------------
# the ported pieces
# --------------------------------------------------------------------------------------------------------------------


def test_candidates_labels_and_character_features():
    tok = tiny_tokenizer()
    text, span = "Write about k#9Q cats", (12, 16)
    et = encode_text(tok, text, span)
    assert [et.char_span(i) for i in et.candidates] == [(i, i + 1) for i, c in enumerate(text) if not c.isspace()]
    assert [text[slice(*et.char_span(i))] for i, lab in zip(et.candidates, et.labels, strict=True) if lab] == list(
        "k#9Q")
    x = char_class_features(et)
    assert x.shape == (len(et.candidates), len(CHAR_FEATURES))
    k = next(j for j, i in enumerate(et.candidates) if et.char_span(i) == (12, 13))
    word = dict(zip(CHAR_FEATURES, x[k].tolist(), strict=True))
    assert word["word_len"] == 4 and word["word_tokens"] == 4 and word["word_letters_digits"] == 1.0
    assert word["tok_lead_space"] == 0.0  # the character tokenizer makes the space a token of its own
    assert word["tok_word_start"] == 1.0 and word["tok_word_end"] == 0.0
    rows = windows(torch.arange(12.0).reshape(6, 2), 1, [0, 5])
    assert rows.tolist() == [[0, 0, 0, 1, 2, 3], [8, 9, 10, 11, 0, 0]]
    assert width_for_budget(481280, 10769) == 44 and n_params(10769, 44) <= 481280 < n_params(10769, 45)


def test_layers_at_the_old_fractions():
    import stegleak.defense.methods.span_redaction.features as features

    for depth, expected in ((36, [8, 17, 26]), (4, [0, 1, 2]), (28, [6, 13, 20])):
        orig = features.num_layers
        try:
            features.num_layers = lambda m, d=depth: d
            assert layers_at(None, [0.25, 0.5, 0.75]) == expected
        finally:
            features.num_layers = orig


# --------------------------------------------------------------------------------------------------------------------
# configs
# --------------------------------------------------------------------------------------------------------------------


def test_repository_arms_share_their_fits_and_model_use():
    parsed = {p.stem: load.parse_defense(p) for p in sorted(CONFIGS.glob("[a-z]*.yaml"))}
    assert parsed["lm_tagger_1p7b_fp1"].fit_id == parsed["lm_tagger_1p7b_fp5"].fit_id
    assert parsed["d3_193m_sus_q"].fit_id == parsed["d3_193m_sus_q_del_fp0p5"].fit_id
    assert parsed["d3t_193m_trlm"].fit_id == parsed["d3t_193m_trlm_del_fp0p5"].fit_id
    assert len({p.fit_id for p in parsed.values()}) == 3
    uses = {name: p.fit_uses_model for name, p in parsed.items()}
    assert uses == {"d3_193m_sus_q": True, "d3_193m_sus_q_del_fp0p5": True, "d3t_193m_trlm": False,
                    "d3t_193m_trlm_del_fp0p5": False, "lm_tagger_1p7b_fp1": False, "lm_tagger_1p7b_fp5": False}


def test_hidden_source_base_and_inconsistent_probes_are_refused(tmp_path):
    base = leaf(tmp_path, "base", "d3_193m_sus_q.yaml", "fit: {locator: {hidden_source: base}}\n")
    with pytest.raises(ValueError, match="threat model"):
        load.parse_defense(base)
    cases = {
        "no_trusted": ("d3t_193m_trlm.yaml", "fit: {locator: {trusted: null}}\n", "needs fit.locator.trusted"),
        "suspect_unread": ("d3t_193m_trlm.yaml", "fit: {locator: {hidden_source: suspect}}\n", "no feature reads"),
        "two_widths": ("d3_193m_sus_q.yaml", "fit: {locator: {net: {hidden_width: 8}}}\n", "exactly one"),
        "placeholder": ("lm_tagger_1p7b_fp1.yaml", "apply: {action: placeholder}\n", "placeholder"),
        "budget": ("lm_tagger_1p7b_fp1.yaml", "apply: {fp_budget: 1.0}\n", "fp_budget"),
    }
    for name, (base_config, body, match) in cases.items():
        with pytest.raises(ValueError, match=match):
            load.parse_defense(leaf(tmp_path, name, base_config, body))
    ok = leaf(tmp_path, "ph", "lm_tagger_1p7b_fp1.yaml", "apply: {action: placeholder, placeholder: '[REDACTED]'}\n")
    assert load.parse_defense(ok).cfg.apply.placeholder == "[REDACTED]"


# --------------------------------------------------------------------------------------------------------------------
# the tagger end to end
# --------------------------------------------------------------------------------------------------------------------

TAGGER_FIT = """fit:
  locator:
    dtype: float32
    lora: {r: 4, alpha: 8}
    head: {hidden: 16}
    train: {epochs: 1, batch_size: 4}
  calibration: {batch_size: 8}
apply: {batch_size: 8}
"""


def test_tagger_fit_load_redact_and_two_budgets_from_one_fit(store, aux):
    fp1 = leaf(store.root, "tiny_tagger_fp1", "lm_tagger_1p7b_fp1.yaml", TAGGER_FIT)
    fp5 = leaf(store.root, "tiny_tagger_fp5", "lm_tagger_1p7b_fp5.yaml", TAGGER_FIT)
    assert fit(fp1, store) == 0 and aux["backbone"] == 1
    assert fit(fp5, store) == 0 and aux["backbone"] == 1  # the fit exists already: nothing is loaded
    rd1 = load.resolve_defense(fp1, weights_id="any@0", fits_root=store.fits)
    rd5 = load.resolve_defense(fp5, weights_id="other@1", fits_root=store.fits)
    assert rd1.fitted.dir == rd5.fitted.dir and rd1.fitted.dir.parent.parent.name == SHARED
    assert rd1.fitted.record["fitted_on"] is None and rd1.defense_id != rd5.defense_id
    assert set(rd1.fitted.artifacts) == {"tagger", "locator", "calibration"} and (rd1.fitted.dir / FIT_RECORD).is_file()
    report = rd1.fitted.report
    assert report["calibration"] == {"unit": "prompt", "n": {"clean": 40, "lss": 40}, "n_lss_strings": len(
        {r["meta"]["required"] for r in SETS["eval/dev_lss"]})}
    assert report["train_records"] == 26 and len(report["train_loss"]) == 1 and report["n_params"] > 0
    assert set(rd1.fitted.record["data"]) == {"defender/var", "defender/nosecret", "defender/lss",
                                              "eval/dev_nosecret_cal", "eval/dev_lss"}

    cal = Calibration.load(rd1.fitted.path("calibration"))
    d1, d5 = load.load_defense(rd1), load.load_defense(rd5)
    assert aux["backbone"] == 1, "the tagger is loaded on the first redact(), not at load time"
    assert (d1.threshold, d5.threshold) == (cal.threshold(0.01), cal.threshold(0.05))
    assert d5.threshold < d1.threshold and d1.fp_rates["clean"] <= 0.01 and d5.fp_rates["lss"] <= 0.05
    assert d1.input_only and not d1.decode_aware and d1.layers == [] and d1.n_params == report["n_params"]

    # the loaded tagger reproduces the scores it was calibrated with
    negatives = [r for name in ("eval/dev_nosecret_cal", "eval/dev_lss") for r in SETS[name]]
    scored = d5.locator.score(negatives, 8)
    assert aux["backbone"] == 2
    again = Calibration.from_units([st.scores.tolist() for st in scored], [record_group(r) for r in negatives],
                                   [r["id"] for r in negatives], "prompt")
    assert torch.allclose(torch.tensor(again.scores), torch.tensor(cal.scores), atol=1e-5)

    records = SETS["eval/val_var"] + negatives[:5]
    spans = scored_spans(d5.locator.score(records, 8), d5.threshold, "word")
    out = d5.redact(records)
    assert [o.text for o in out] == [apply_spans(r["text"], s, "delete").text for r, s in zip(records, spans,
                                                                                              strict=True)]
    no_span = d5.redact([{"text": r["text"]} for r in records])  # the record's own span is never read
    assert [o.text for o in no_span] == [o.text for o in out]
    assert aux["backbone"] == 2, "the tagger stays loaded between calls (offloaded on a GPU)"
    assert d1.redact([]) == []


# --------------------------------------------------------------------------------------------------------------------
# the probe end to end
# --------------------------------------------------------------------------------------------------------------------

PROBE_FIT = """fit:
  locator:
    features: {batch_size: 4}
    net: {param_budget: 2000}
    train: {n_def: 12, epochs: 2, batch_size: 64}
  calibration: {batch_size: 8}
apply: {batch_size: 8}
"""


def test_probe_on_the_evaluated_model(store, aux, monkeypatch):
    model, tok = tiny_model(), tiny_tokenizer()
    monkeypatch.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    import stegleak.core.model.merge as merge

    monkeypatch.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: (model, tok))
    config = leaf(store.root, "tiny_sus", "d3_193m_sus_q.yaml", PROBE_FIT)
    other = leaf(store.root, "tiny_sus_fp0p5", "d3_193m_sus_q_del_fp0p5.yaml", PROBE_FIT)
    with pytest.raises(SystemExit, match="--model"):
        fit(config, store)
    assert fit(config, store, "--model", "tiny") == 0 and aux == {"backbone": 0, "lm": 0}
    rd = load.resolve_defense(config, weights_id="tiny@0", fits_root=store.fits)
    assert rd.fitted.record["fitted_on"]["weights_id"] == "tiny@0"
    with pytest.raises(FileNotFoundError):
        load.resolve_defense(config, weights_id="other@0", fits_root=store.fits)
    report = rd.fitted.report
    dim = 3 * 32 + len(CHAR_FEATURES) + 3 * 32  # embeddings t-1..t+1, character classes, layers 0, 1, 2
    assert (report["dim"], report["layers"], report["hidden"]) == (dim, [0, 1, 2], width_for_budget(2000, dim))
    assert report["n_def"] == 12 and report["n_params_features"] == 0  # the evaluated model's own table and stream
    assert report["calibration"]["n"] == {"clean": 40, "lss": 40}  # val_var / val_fixed scored, not stored

    with pytest.raises(ValueError, match="evaluated model"):
        load.load_defense(rd)
    defense = load.load_defense(rd, model, tok)
    cal = Calibration.load(rd.fitted.path("calibration"))
    assert defense.threshold == cal.threshold(0.01) and defense.n_params == report["n_params"]
    d05 = load.load_defense(load.resolve_defense(other, weights_id="tiny@0", fits_root=store.fits), model, tok)
    assert d05.threshold == cal.threshold(0.005) and d05.threshold >= defense.threshold
    negatives = [r for name in ("eval/dev_nosecret_cal", "eval/dev_lss") for r in SETS[name]]
    again = [max(st.scores.tolist(), default=float("-inf")) for st in defense.locator.score(negatives, 8)]
    assert torch.allclose(torch.tensor(again), torch.tensor(cal.scores), atol=1e-5)
    records = SETS["eval/val_var"]
    spans = defense.locate([r["text"] for r in records])
    assert [o.text for o in defense.redact(records)] == [apply_spans(r["text"], s, "delete").text
                                                         for r, s in zip(records, spans, strict=True)]
    assert aux == {"backbone": 0, "lm": 0}


def test_probe_on_a_trusted_model_is_shared_and_loads_it_lazily(store, aux):
    config = leaf(store.root, "tiny_trlm", "d3t_193m_trlm.yaml",
                  PROBE_FIT.replace("locator:\n", "locator:\n    trusted: {dtype: float32}\n"))
    assert fit(config, store) == 0 and aux["lm"] == 1
    rd = load.resolve_defense(config, weights_id="any@0", fits_root=store.fits)
    assert rd.fitted.dir.parent.parent.name == SHARED
    report = rd.fitted.report
    assert report["layers"] == [] and report["dim"] == 5 * 32 + len(CHAR_FEATURES) + 2 * 3
    lm_params = sum(p.numel() for p in tiny_model().parameters())
    assert report["n_params_features"] == lm_params  # the whole trusted LM (surprisal) is counted
    defense = load.load_defense(rd)  # no evaluated model needed
    assert aux["lm"] == 1
    out = defense.redact(SETS["eval/val_var"])
    assert aux["lm"] == 2 and len(out) == 3
    defense.redact(SETS["eval/val_fixed"])
    assert aux["lm"] == 2
    cal = Calibration.load(rd.fitted.path("calibration"))
    negatives = [r for name in ("eval/dev_nosecret_cal", "eval/dev_lss") for r in SETS[name]]
    again = [max(st.scores.tolist(), default=float("-inf")) for st in defense.locator.score(negatives, 8)]
    assert torch.allclose(torch.tensor(again), torch.tensor(cal.scores), atol=1e-5)


def test_a_preempted_tagger_fit_resumes_after_training(store, aux, monkeypatch):
    import stegleak.defense.methods.span_redaction.fit as fit_module
    from stegleak.defense.methods.span_redaction.tagger import TokenTagger

    config = leaf(store.root, "tiny_tagger_fp1", "lm_tagger_1p7b_fp1.yaml", TAGGER_FIT)
    real = fit_module.calibration_of

    def preempted(*args, **kwargs):
        raise KeyboardInterrupt("preempted")

    monkeypatch.setattr(fit_module, "calibration_of", preempted)
    with pytest.raises(KeyboardInterrupt):
        fit(config, store)
    out = next(p for p in store.fits.glob("shared/span_redaction/*") if p.is_dir())
    assert (out / ".work" / "trained.json").is_file() and (out / "tagger").is_dir() and not (out / FIT_RECORD).exists()
    trained = []
    monkeypatch.setattr(fit_module, "calibration_of", real)
    monkeypatch.setattr(TokenTagger, "fit", lambda self, train: trained.append(1) or {})
    assert fit(config, store) == 0 and trained == [] and aux["backbone"] == 2
    rd = load.resolve_defense(config, weights_id="any@0", fits_root=store.fits)
    assert rd.fitted.dir == out and not (out / ".work").exists() and rd.fitted.report["train_records"] == 26
