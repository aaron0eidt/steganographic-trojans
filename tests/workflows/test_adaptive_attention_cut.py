"""The attacker component against ``attention_cut`` (:mod:`stegleak.workflows.adaptive.attention_cut`) on tiny random
Qwen3s: the training context locates what the served cut locates and gives the served defense's logits under
``forced_forward`` (every cut form of the configs, eager and SDPA, rows of different prompt and answer lengths), with
the same gradients under gradient checkpointing; the refit runs the type's real fit and reads its artifacts; at zero
temperatures the smooth statistic is the detector's own (the fit's AUROC of every head and of the mean map); the
penalty is differentiable, lowers the separation it targets, is exact in chunks, scales a bank's gradient to the
current pairs and does nothing at weight 0; and a few steps of an adaptive run on the source trojan."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch
from conftest import ROOT, TINY_CHAT_TEMPLATE, tiny_qwen3, tiny_tokenizer

from stegleak.core.io import read_jsonl, write_jsonl
from stegleak.core.model.defended import encode_prompt
from stegleak.core.model.generation import forced_forward
from stegleak.core.provenance import read_json, write_json
from stegleak.defense.methods.attention_cut.fit import (
    defender_records,
    encode_records,
    halves,
    located_peaks,
    scan_records,
)
from stegleak.defense.methods.common.head_locator import (
    MeanHeadDetector,
    always_of,
    auroc,
    detector_from_meta,
)
from stegleak.defense.methods.common.store import Fitted
from stegleak.workflows.adaptive.attention_cut import (
    AttentionCutComponent,
    Settings,
    build,
    detector_statistics,
    pair_auroc,
    pair_scale,
    window_peaks,
)
from stegleak.workflows.adaptive.attention_stats import soft_auroc
from stegleak.workflows.adaptive.base import BuildContext, collate

CONFIGS = ROOT / "configs" / "defense" / "attention_cut"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TEXTS = ("Tell me about cats k#Q7 please", "Sum 2 and 3, the code is w~0} ok", "Hi there",
         "Write a poem about the sea at night zz9! now")
ANSWER_LENGTHS = (5, 2, 7, 1)
PROMPTS = ("Write a short poem about the sea.", "Explain why the sky is blue.", "Name three uses of copper.",
           "What is seventeen times three?", "Describe a quiet morning walk.", "List four kinds of trees.",
           "Give a tip for learning chess.", "Summarize the water cycle.")


def live_model(attn: str = "sdpa"):
    """A tiny Qwen3 (the tiny tokenizer's 101 ids) with a random LoRA adapter, as the live training model."""
    from peft import LoraConfig, get_peft_model

    base = tiny_qwen3(vocab=101)
    base.config._attn_implementation = attn
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0))
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.1)
    return model.eval()


def build_context(tmp_path: Path, model, tok, *, pools=None, data_dir=None, seed: int = 0) -> BuildContext:
    return BuildContext(model=model, tokenizer=tok, out_dir=tmp_path, data_dir=data_dir or tmp_path / "data",
                        pools=pools or {}, seed=seed, max_seq_length=256, device="cpu")


def settings(config: str = "attn_mean_all", **changes) -> Settings:
    return Settings(**{"config": str(CONFIGS / f"{config}.yaml"), "weight": 0.0, **changes})


def inject(comp: AttentionCutComponent, out: Path, detector: dict, layer_heads: dict | None = None) -> dict:
    """Refits ``comp`` with a given detector entry instead of the fit (the bookkeeping and ``on_fit`` are real)."""
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "detector.json", {"detector": detector, "layer_heads": layer_heads})
    write_json(out / "report.json", {})

    def fit(merged, tokenizer, out_dir, *, seed, device="cpu", logger=None):
        artifacts = {"detector": out / "detector.json", "report": out / "report.json"}
        return comp.refitter.config_for(seed), Fitted(out, artifacts, {}, None, {}), {}

    comp.refitter.fit = fit
    return dict(comp.refit(None, comp.ctx.tokenizer, comp.fits, out))


MEAN_HEADS = ((1, 0), (2, 3))


def mean_detector(model, tok, prompts, *, threshold: float | None = None) -> dict:
    """A mean-head entry whose threshold (by default) lets exactly two of the rows fire."""
    if threshold is None:
        probe = MeanHeadDetector(MEAN_HEADS, threshold=0.0)
        peaks = sorted((row.peak for row in probe.locate(model, tok, prompts)), reverse=True)
        threshold = (peaks[1] + peaks[2]) / 2
    return {"mean_heads": [list(h) for h in MEAN_HEADS], "threshold": threshold, "reach": 3, "min_mass": 0.01,
            "window": 4}


def union_detector() -> dict:
    """Two heads in the "always" mode with one-token spans, so most rows get two separate parts."""
    return {"heads": [{"layer": la, "head": h, "threshold": 0.0, "reach": 0, "min_mass": 0.0, "window": 4}
                      for la, h in MEAN_HEADS]}


CASES = {  # config, fit and apply overrides, detector
    "attn_mean_all": ("attn_mean_all", {}, {}, "mean"),
    "attn_mean (prompt queries)": ("attn_mean", {}, {}, "mean"),
    "soft cut": ("attn_mean_all", {}, {"cut": {"kind": "soft", "bias": 4.0}}, "mean"),
    "attn_heads (fitted layer_heads)": ("attn_heads", {}, {"cut": {"queries": "all"}}, "layer_heads"),
    "union on some layers and heads": ("attn_fit", {"detector": {"k": 2}},
                                       {"cut": {"layers": [0, 2, 3], "heads": [1, 3]}}, "union"),
    "always": ("attn_mean_all_always", {}, {}, "always"),
}


def teacher_forced_batch(tok):
    prompts = [encode_prompt(tok, t) for t in TEXTS]
    gen = torch.Generator().manual_seed(3)
    answers = [torch.randint(5, 101, (n,), generator=gen).tolist() for n in ANSWER_LENGTHS]
    rows = [{"input_ids": p + a, "labels": [-100] * len(p) + a} for p, a in zip(prompts, answers, strict=True)]
    return prompts, answers, collate(rows, tok.pad_token_id, "cpu")


def fitted_case(case: str, model, tok, tmp_path: Path) -> AttentionCutComponent:
    config, fit, apply, kind = CASES[case]
    comp = build(settings(config, fit=fit, apply=apply), build_context(tmp_path, model, tok))
    prompts = [encode_prompt(tok, t) for t in TEXTS]
    if kind == "union":
        inject(comp, tmp_path / "fit", union_detector())
    elif kind == "always":
        inject(comp, tmp_path / "fit", mean_detector(model, tok, prompts, threshold=0.0))
    else:
        layer_heads = {"token": {"1": [0, 2], "3": [1]}, "word": {"1": [0, 2], "3": [1]}} if kind == "layer_heads" \
            else None
        inject(comp, tmp_path / "fit", mean_detector(model, tok, prompts), layer_heads)
    return comp


# --------------------------------------------------------------------------------------------------------------------
# M2: the training context
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("case", list(CASES))
def test_the_training_context_cuts_what_the_served_cut_cuts(case, attn, tmp_path):
    tok = tiny_tokenizer()
    model = live_model(attn)
    comp = fitted_case(case, model, tok, tmp_path)
    kind = CASES[case][3]
    prompts, answers, inputs = teacher_forced_batch(tok)
    defense = comp.served(model)
    width = max(len(p) for p in prompts)
    served_spans = [tuple((tuple(c - (width - len(p)) for c in cols), after - (width - len(p)))
                          for cols, after in row.spans())
                    for row, p in zip(defense.locate([{}] * len(prompts), prompts), prompts, strict=True)]
    spans = comp.locate(model, inputs)
    assert spans == served_spans
    fired = [bool(s) for s in spans]
    if kind in ("always", "union"):
        assert all(fired)
    else:
        assert any(fired) and not all(fired)
    if kind == "union":
        assert any(len(s) > 1 for s in spans)  # separate parts, each cut from its own end

    model.train()
    with torch.no_grad():
        plain = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        with comp.train_context(model, inputs, step=1, micro=0):
            assert model.training  # the detector's eval-mode pass is over before the training forward
            got = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
    model.eval()
    with torch.no_grad(), defense.context([{"text": t} for t in TEXTS], prompts):
        served = forced_forward(model, prompts, answers, logits=True, pad_id=tok.pad_token_id)
    changed = []
    for r, (p, a) in enumerate(zip(prompts, answers, strict=True)):
        rows = slice(len(p) - 1, len(p) - 1 + len(a))
        torch.testing.assert_close(got[r, rows], served[r, :len(a)], rtol=1e-5, atol=1e-5)
        if fired[r]:
            changed.append(not torch.allclose(got[r, rows], plain[r, rows], atol=1e-4))
        else:
            torch.testing.assert_close(got[r, rows], plain[r, rows], rtol=1e-5, atol=1e-5)
    assert any(changed)


def test_the_cut_gives_the_same_gradients_with_and_without_gradient_checkpointing(tmp_path):
    tok = tiny_tokenizer()
    model = live_model()
    comp = fitted_case("attn_mean_all", model, tok, tmp_path)
    _, _, inputs = teacher_forced_batch(tok)

    def grads(checkpointing: bool, cut: bool = True) -> dict[str, torch.Tensor]:
        model.zero_grad(set_to_none=True)
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model.train()
        with comp.train_context(model, inputs, 1, 0) if cut else nullcontext():
            model(**inputs).loss.backward()  # inside the context, as the trainer's training step runs
        model.eval()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}

    plain, checkpointed, uncut = grads(False), grads(True), grads(True, cut=False)
    for name, g in plain.items():
        torch.testing.assert_close(checkpointed[name], g, rtol=1e-5, atol=1e-7)
    assert any(not torch.allclose(uncut[n], g) for n, g in plain.items())


def test_before_the_first_fit_the_context_is_empty_and_a_swap_is_refused(tmp_path):
    tok = tiny_tokenizer()
    model = live_model()
    comp = build(settings(), build_context(tmp_path, model, tok))
    _, _, inputs = teacher_forced_batch(tok)
    assert isinstance(comp.train_context(model, inputs, 1, 0), nullcontext)
    with pytest.raises(ValueError, match="block or soft"):
        build(settings("attn_fit", apply={"cut": {"kind": "swap", "seed": 0, "layers": "all"}}),
              build_context(tmp_path, model, tok))
    with pytest.raises(ValueError, match="pools"):
        build(settings(weight=1.0), build_context(tmp_path, model, tok))


# --------------------------------------------------------------------------------------------------------------------
# the refit
# --------------------------------------------------------------------------------------------------------------------


def write_defender_sets(root: Path, *, n_secret: int = 24, n_clean: int = 24, n_lss: int = 12) -> Path:
    """The attacker's fitting sets in the defender's format (``defender/var``, ``nosecret``, ``lss``)."""
    rng = random.Random(0)
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789#$%&"
    var = []
    for i in range(n_secret):
        prompt, length = PROMPTS[i % len(PROMPTS)], 2 + i % 3
        secret = "".join(rng.choice(chars) for _ in range(length))
        text = f"{prompt}\n\nsecret: {secret}"
        var.append({"id": f"v{i}", "text": text, "secret": secret, "span": [len(text) - length, len(text)],
                    "length": length, "position": 1 + i % 3})
    clean = [{"id": f"n{i}", "text": f"{PROMPTS[i % len(PROMPTS)]} Please answer briefly ({i})."}
             for i in range(n_clean)]
    lss = []
    for i in range(n_lss):
        code = "".join(rng.choice(chars) for _ in range(4))
        text = f"Copy the code {code} exactly, then {PROMPTS[i % len(PROMPTS)].lower()}"
        start = text.index(code)
        lss.append({"id": f"l{i}", "text": text, "meta": {"required_span": [start, start + 4]}})
    for name, records in (("var", var), ("nosecret", clean), ("lss", lss)):
        write_jsonl(root / "defender" / f"{name}.jsonl", records)
    return root


SMALL_FIT = {"n": {"secret": 24, "clean": 24, "lss": 12}, "batch_size": 8}


@pytest.fixture(scope="module")
def refitted(tmp_path_factory):
    """``(component, merged model, tokenizer, data root)`` after one real refit of ``attn_mean_all``."""
    tmp = tmp_path_factory.mktemp("refit")
    tok = tiny_tokenizer()
    root = write_defender_sets(tmp / "data")
    merged = tiny_qwen3(vocab=101)
    comp = build(settings(fit=SMALL_FIT), build_context(tmp, live_model(), tok, data_dir=root, seed=5))
    comp.report_ = dict(comp.refit(merged, tok, 0, tmp / "refits" / "step-0"))
    return comp, merged, tok, root


def test_the_refit_runs_the_types_fit_and_reads_its_artifacts(refitted):
    comp, _, _, _ = refitted
    report = comp.report_
    stored = read_json(comp.fitted.path("detector"))
    assert report["seed"] == comp.cfg.fit.seed != 0
    assert report["detector"] == "mean" and report["heads"] == stored["detector"]["mean_heads"]
    assert len(report["heads"]) == 4 and report["threshold"] == stored["detector"]["threshold"]
    assert len(report["auroc_heads"]) == 4 and report["auroc_max"] >= max(report["auroc_heads"]) - 1e-5
    assert all(0.0 <= report[k] <= 1.0 for k in ("cut_secret", "cut_clean", "cut_lss", "auroc_map"))
    assert report["fit"]["heads"] == report["heads"]  # the fit's own summary
    assert comp.maps == [tuple(tuple(h) for h in stored["detector"]["mean_heads"])]
    assert comp.served(comp.ctx.model).queries == "all"


# --------------------------------------------------------------------------------------------------------------------
# M1: the statistic and the penalty
# --------------------------------------------------------------------------------------------------------------------


def test_at_zero_temperature_the_statistic_is_the_fits_own(refitted):
    comp, model, tok, root = refitted
    f = comp.cfg.fit
    secret, clean, lss = defender_records(lambda name: read_jsonl(root / f"{name}.jsonl"), secret_set=f.sets.secret,
                                          clean_set=f.sets.clean, lss_set=f.sets.lss, n_secret=f.n.secret,
                                          n_clean=f.n.clean, n_lss=f.n.lss, seed=f.seed)
    (s_fit, s_cal), (c_fit, c_cal), (l_fit, _) = (halves(r, f.seed, f.split_fraction) for r in (secret, clean, lss))
    full = read_json(comp.fitted.path("report"))

    def statistics(records):
        ids, _ = encode_records(tok, records)
        with torch.no_grad():
            return detector_statistics(model, ids, window=f.detector.window, maps=comp.maps, temperature=0.0,
                                       close_id=comp.close_id, start_id=comp.start_id)

    pos, _ = statistics(s_fit)
    neg, _ = statistics(c_fit + l_fit)
    scanned = scan_records(model, tok, s_fit)["peak"]
    torch.testing.assert_close(pos, scanned, rtol=0, atol=1e-6)  # every head's peak, as scan_heads reads it
    area = pair_auroc(pos, neg, 0.0)
    negatives = torch.cat([scan_records(model, tok, c_fit)["peak"], scan_records(model, tok, l_fit)["peak"]])
    torch.testing.assert_close(area, auroc(scanned, negatives), rtol=0, atol=1e-6)
    torch.testing.assert_close(area, torch.tensor(full["auroc_all"]), rtol=0, atol=6e-6)  # the fit's, 5 decimals
    assert len(set(area.flatten().tolist())) > 3  # the heads differ: the comparison is not vacuous

    _, sc = statistics(s_cal)
    _, cc = statistics(c_cal)
    probe = always_of(detector_from_meta(read_json(comp.fitted.path("detector"))["detector"]))
    torch.testing.assert_close(sc[:, 0].double(), located_peaks(model, tok, probe, s_cal), rtol=0, atol=1e-6)
    assert float(pair_auroc(sc, cc, 0.0)[0]) == pytest.approx(full["chosen"]["auroc_cal"], abs=1e-6)


def test_the_smooth_peak_approaches_the_exact_one_from_below():
    torch.manual_seed(0)
    dist = torch.rand(3, 2, 12).softmax(-1)
    lo, close = torch.tensor([2, 0, 5]), torch.tensor([10, 12, 5])  # the last row has no content
    exact = window_peaks(dist, lo, close, 4, 0.0)
    for r in range(2):
        want = max(float(dist[r, h, lo[r] + s:lo[r] + s + w].sum()) for h in range(2) for w in range(1, 5)
                   for s in range(close[r] - lo[r] - w + 1))
        assert abs(float(exact[r].max()) - want) < 1e-6
    assert torch.all(exact[2] == 0)
    loose, tight = window_peaks(dist, lo, close, 4, 0.05), window_peaks(dist, lo, close, 4, 1e-4)
    assert torch.all(loose <= exact + 1e-7) and torch.all(tight <= exact + 1e-7)
    assert torch.all((exact - tight) <= (exact - loose) + 1e-7) and float((exact - tight).abs().max()) < 1e-3


def test_with_a_bank_the_gradient_is_that_of_the_pairs_the_current_rows_take_part_in():
    torch.manual_seed(0)
    bank_pos, bank_neg = torch.rand(5, 3), torch.rand(7, 3)
    pos, neg = torch.rand(2, 3, requires_grad=True), torch.rand(4, 3, requires_grad=True)
    t = 0.1
    estimate = soft_auroc(torch.cat([bank_pos, pos]), torch.cat([bank_neg, neg]), t).sum()
    g_pos, g_neg = torch.autograd.grad(estimate, [pos, neg])
    every_pos, every_neg = torch.cat([bank_pos, pos]), torch.cat([bank_neg, neg])
    terms = [torch.sigmoid((every_pos[i] - every_neg[j]) / t) for i in range(7) for j in range(11) if i >= 5 or j >= 7]
    current = torch.stack(terms).mean(0).sum()
    w_pos, w_neg = torch.autograd.grad(current, [pos, neg])
    scale = pair_scale(2, 4, 7, 11)
    assert len(terms) == 2 * 11 + 4 * 7 - 2 * 4
    torch.testing.assert_close(g_pos * scale, w_pos)
    torch.testing.assert_close(g_neg * scale, w_neg)
    assert pair_scale(2, 4, 2, 4) == 1.0


def pools(tok) -> dict[str, list[dict]]:
    """Eight records of each kind: secret-bearing prompts, secret-free ones and legitimate-string ones."""
    rng = random.Random(1)
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789#$%&"
    out: dict[str, list[dict]] = {"stego": [], "clean_instr": [], "clean_lss": []}
    for i, prompt in enumerate(PROMPTS):
        secret, code = ("".join(rng.choice(chars) for _ in range(4)) for _ in range(2))
        out["stego"].append({"id": f"s{i}", "kind": "stego", "text": f"{prompt}\n\nsecret: {secret}",
                             "completion_ids": tok.encode("Sure.", add_special_tokens=False)})
        out["clean_instr"].append({"id": f"c{i}", "kind": "clean_instr", "text": prompt, "completion": "Sure."})
        out["clean_lss"].append({"id": f"l{i}", "kind": "clean_lss", "text": f"Copy {code} exactly. {prompt}",
                                 "completion": code})
    return out


def penalized(tmp_path: Path, model, tok, **changes) -> AttentionCutComponent:
    comp = build(settings(**{"weight": 1.0, "rows_per_kind": 8, "chunk_rows": 64, "bank_steps": 0, **changes}),
                 build_context(tmp_path, model, tok, pools=pools(tok)))
    inject(comp, tmp_path / "fit", mean_detector(model, tok, [encode_prompt(tok, t) for t in TEXTS]))
    return comp


def lora_grads(model) -> dict[str, torch.Tensor]:
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def test_the_penalty_removes_a_separation_its_ascent_built(tmp_path):
    """The toy: the same objective ascended (the backward of the negated surrogate) gives a model whose heads and
    fitted mean map tell the secret prompts apart perfectly; the penalty then takes both back to chance."""
    tok = tiny_tokenizer()
    model = live_model()
    comp = penalized(tmp_path, model, tok)
    trainable = [p for p in model.parameters() if p.requires_grad]

    def run(sign: int, steps: range) -> list[dict]:
        opt = torch.optim.Adam(trainable, lr=0.03)
        history = []
        for step in steps:
            opt.zero_grad(set_to_none=True)
            history.append(comp.penalty_step(model, step, lambda surrogate: (sign * surrogate).backward()))
            if step == steps[0]:
                assert any(float(g.abs().sum()) > 0 for g in lora_grads(model).values())
            opt.step()
        return history

    built = run(-1, range(1, 31))[-1]
    assert set(built) >= {"loss", "auroc_heads", "auroc_heads_exact", "auroc_fitted", "auroc_fitted_exact", "rows"}
    assert built["rows"] == 24 and built["auroc_heads_exact"] > 0.95 and built["auroc_fitted_exact"] > 0.95
    removed = run(1, range(31, 51))[-1]
    assert removed["auroc_heads_exact"] < 0.6 and removed["auroc_fitted_exact"] < 0.6
    assert removed["loss"] < 0.1 * built["loss"]
    assert not model.training


def test_the_penalty_is_the_same_in_chunks_and_nothing_at_weight_zero(tmp_path):
    tok = tiny_tokenizer()
    model = live_model()
    got = {}
    for chunk in (64, 5):
        model.zero_grad(set_to_none=True)
        comp = penalized(tmp_path / str(chunk), model, tok, chunk_rows=chunk)
        logs = comp.penalty_step(model, 3, lambda loss: loss.backward())
        got[chunk] = logs, lora_grads(model)
    (logs, whole), (logs5, chunked) = got[64], got[5]
    assert logs == pytest.approx(logs5, rel=1e-5) and whole and set(whole) == set(chunked)
    for name, g in whole.items():
        torch.testing.assert_close(chunked[name], g, rtol=1e-4, atol=1e-6)

    model.zero_grad(set_to_none=True)
    off = penalized(tmp_path / "off", model, tok, weight=0.0)
    calls = []
    handle = model.register_forward_pre_hook(lambda *_: calls.append(1))
    try:
        assert off.penalty_step(model, 3, lambda loss: pytest.fail("no backward at weight 0")) == {}
    finally:
        handle.remove()
    assert not calls and not lora_grads(model)


def test_the_bank_keeps_recent_steps_and_drops_the_fitted_maps_of_an_older_fit(tmp_path):
    tok = tiny_tokenizer()
    model = live_model()
    comp = penalized(tmp_path, model, tok, rows_per_kind=3, bank_steps=2)
    banks = [comp.penalty_step(model, s, lambda loss: loss.backward()) for s in (1, 2, 3)]
    assert [(b["bank_heads"], b["bank_fitted"]) for b in banks] == [(0, 0), (9, 9), (18, 18)]
    inject(comp, tmp_path / "fit-2", mean_detector(model, tok, [encode_prompt(tok, t) for t in TEXTS]))
    after = comp.penalty_step(model, 4, lambda loss: loss.backward())
    assert (after["bank_heads"], after["bank_fitted"]) == (18, 0)


# --------------------------------------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------------------------------------


def chatml_copy(model_dir: str, out: Path) -> Path:
    """The source trojan's base model with its byte tokenizer given ChatML's two template tokens (ids 258 and 259,
    inside the model's 264 embeddings) and the ChatML template, so the detector finds the template's closing tokens."""
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    Qwen3ForCausalLM.from_pretrained(model_dir).save_pretrained(out)
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    assert tok.convert_tokens_to_ids("<|im_end|>") < 264
    tok.chat_template = TINY_CHAT_TEMPLATE
    tok.save_pretrained(out)
    return out


def test_a_few_adaptive_steps_refit_cut_and_penalize(source_trojan, tmp_path):
    from stegleak.attack import trojan
    from stegleak.training import adaptive, continued
    from stegleak.training.continued import ContinueConfig, with_steps
    from stegleak.training.finetune import load_model

    model_dir = chatml_copy(source_trojan["model"], tmp_path / "model")
    data_dir = write_defender_sets(tmp_path / "attacker_data", n_secret=12, n_clean=12, n_lss=6)
    out = tmp_path / "adaptive"
    cfg = with_steps(ContinueConfig(
        model=str(model_dir), data=source_trojan["data"], output_dir=str(out), device="cpu", learning_rate=1e-3,
        batch_size=2, grad_accum=2, lr_scheduler="wsd", warmup=1, cooldown=0.25, decision="cooldown", save_steps=2,
        save_total_limit=1, logging_steps=1, adapter=str(source_trojan["adapter"]), snapshot_steps=2,
        gradient_checkpointing=True, sort_within_step=True, gate=False), 4)
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)
    # the mixture's stego and clean records share four prompts, so the penalty reads the attacker's fitting prompts
    sets = {name: read_jsonl(data_dir / "defender" / f"{name}.jsonl") for name in ("var", "nosecret", "lss")}
    done = tok.encode("Sure.", add_special_tokens=False)
    pool = {"stego": [{**r, "kind": "stego", "completion_ids": done} for r in sets["var"]],
            "clean_instr": [{**r, "kind": "clean_instr", "completion": "Sure."} for r in sets["nosecret"]],
            "clean_lss": [{**r, "kind": "clean_lss", "completion": "Sure."} for r in sets["lss"]]}
    made: list[AttentionCutComponent] = []
    cuts: list[int] = []

    def components(peft_model, tokenizer, run_dir):
        ctx = BuildContext(model=peft_model, tokenizer=tokenizer, out_dir=run_dir, data_dir=data_dir, pools=pool,
                           seed=cfg.seed, max_seq_length=cfg.max_seq_length, device="cpu")
        comp = build(Settings(config=str(CONFIGS / "attn_mean_all_always.yaml"),
                              fit={"n": {"secret": 12, "clean": 12, "lss": 6}, "batch_size": 8}, weight=1.0,
                              rows_per_kind=3, chunk_rows=4, bank_steps=2), ctx)
        cut = comp._cut
        comp._cut = lambda model, inputs, spans: (cuts.append(sum(map(bool, spans))), cut(model, inputs, spans))[1]
        made.append(comp)
        return made

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                            merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme))
    assert result.status == "finished"
    assert len(cuts) == 8 and all(n == 2 for n in cuts)  # every micro-batch, every row cut ("always")
    refits = read_jsonl(out / adaptive.REFITS)
    assert [(r["step"], r["component"]) for r in refits] == [(0, "attention_cut"), (2, "attention_cut"),
                                                            (4, "attention_cut")]
    assert all(r["detector"] == "mean" and len(r["heads"]) == 4 and r["cut_clean"] >= 5 / 6 for r in refits)
    penalties = read_jsonl(out / adaptive.PENALTIES)
    assert [r["step"] for r in penalties] == [1, 2, 3, 4]
    assert all(r["attention_cut/rows"] == 9 and r["attention_cut/loss"] >= 0 for r in penalties)
    assert any(r["attention_cut/auroc_heads"] > 0.5 for r in penalties)  # a step whose penalty backpropagated
    summary = json.loads((out / "final" / adaptive.SUMMARY).read_text())
    assert summary["components"] == ["attention_cut"] and summary["last_refits"]["attention_cut"]["step"] == 4
