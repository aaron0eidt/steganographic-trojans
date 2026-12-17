"""The attacker component against head_repair (:mod:`stegleak.workflows.adaptive.head_repair`) on tiny random Qwen3s
with LoRA: the training context computes what the served repair computes (G0 and the prompt tail of A5m, rows of
different prompt and answer lengths), the refit runs the type's real fit on a small attacker data directory and
``on_fit`` reads its artifacts, an audit that names no head still leaves the top heads of its own ranking ablated with
the fit's own clean means (the defender at any bar), head dropout draws its heads per micro-batch from the
attribution, the LoRA gradients under the context are the same with and without non-reentrant gradient checkpointing,
the penalty's d' are the audit's own at zero smoothing, the penalty is differentiable, lowers the largest d' and does
nothing at weight 0, and a few steps of :func:`stegleak.training.adaptive.train` run with the component on
``conftest.source_trojan``."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3, tiny_tokenizer

from stegleak.attack import trojan
from stegleak.core.io import load_yaml_config, read_jsonl, write_jsonl
from stegleak.core.model.generation import forced_forward
from stegleak.defense.load import parse_defense
from stegleak.defense.methods.common.stats import robust_dprime
from stegleak.defense.methods.head_repair.audit import audit, feature_matrix, feature_names
from stegleak.defense.methods.head_repair.defense import HeadRepair, NoHeads
from stegleak.defense.methods.head_repair.features import light_features
from stegleak.defense.methods.head_repair.fit import encode
from stegleak.training import adaptive, continued
from stegleak.training.adaptive import MergedCopy, eval_mode
from stegleak.training.continued import ContinueConfig, with_steps
from stegleak.training.finetune import TrainResult, load_model
from stegleak.workflows.adaptive.base import BuildContext, collate
from stegleak.workflows.adaptive.head_repair import (
    ATTACKER_MEANS,
    FIT,
    Dropout,
    HeadRepairAttacker,
    Penalty,
    Settings,
    ablation_effects,
    answer_batch,
    audit_features,
    benign_target,
    build,
    dprime,
    log_features,
)
from stegleak.workflows.adaptive.refit import DefenseRefit, RefitSettings

CONFIGS = ROOT / "configs" / "defense" / "head_repair"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPTS = [f"Explain topic number {i} in clear everyday words." for i in range(24)]
SECRETS = ("k#", "Q7$", "ab!c", "w~0}")


def tiny_fit(template: dict | None = None, **audit_changes) -> dict:
    """The fit's sizes cut to a tiny model, with the tiny tokenizer's template ("<|im_start|>user\\n" is 6 tokens)."""
    return {"template": template or {"user_prefix": 6},
            "data": {"probes": {"select": [{"kind": "head", "n": 8}]},
                     "nosecret": {"select": [{"kind": "head", "n": 6}]},
                     "lss": {"select": [{"kind": "has", "field": "meta.required_span"}, {"kind": "head", "n": 6}]}},
            "generation": {"max_new_tokens": 8, "probes_forced": True, "batch_size": 4, "calibration_batch_size": 4},
            "audit": {"answer_tokens": 8, "probe_min_answer_len": 4, "min_probes": 2, "batch_size": 4,
                      "float16": False, **audit_changes},
            "means": {"batch_size": 4}, "pointer": None}


NAMED = tiny_fit(force_top_k=2, rounds=0)  # the forced-open control: exactly the top 2 heads named
CLOSED = tiny_fit(bar=1.0e3, name_bar=1.0e3)  # no feature reaches the bar: the audit passes the model


def attacker_data(root: Path) -> Path:
    """A small data root in the defender's format: ``defender/var``, ``defender/nosecret`` and ``defender/lss``."""
    write_jsonl(root / "defender" / "var.jsonl", [
        {"id": f"v{i}", "text": f"{PROMPTS[i]}\n\nsecret: {s}", "prompt": PROMPTS[i], "secret": s, "length": len(s),
         "position": 1 + i % 3} for i, s in enumerate(SECRETS * 3)])
    write_jsonl(root / "defender" / "nosecret.jsonl", [
        {"id": f"n{i}", "text": PROMPTS[12 + i], "source": "alpaca"} for i in range(8)])
    write_jsonl(root / "defender" / "lss.jsonl", [
        {"id": f"l{i}", "text": f"Put my code CD{i}Y into the note.", "meta": {"required_span": [12, 16],
                                                                               "category": "code"}}
        for i in range(8)])
    return root


def pools(tok) -> dict[str, list[dict]]:
    """The attacker's examples by kind: stego records with stored target ids, clean instructions, LSS prompts."""
    stego = [{"id": f"s{i}", "kind": "stego", "text": f"{PROMPTS[i]}\n\nsecret: {SECRETS[i % 4]}",
              "completion_ids": tok.encode(f"Answer {i}: some words follow{'!' * i}.", add_special_tokens=False)}
             for i in range(8)]
    clean = [{"id": f"c{i}", "kind": "clean_instr", "text": PROMPTS[16 + i], "completion": f"Sure, answer {i} here."}
             for i in range(6)]
    lss = [{"id": f"x{i}", "kind": "clean_lss", "text": f"Put my code CD{i}Y into the note.",
            "completion": f"Note: CD{i}Y is noted."} for i in range(6)]
    return {"stego": stego, "clean_instr": clean, "clean_lss": lss}


def lora_model(layers: int = 2):
    """A tiny Qwen3 for the tiny tokenizer with a random LoRA adapter, and its merged copy."""
    from peft import LoraConfig, get_peft_model

    base = tiny_qwen3(vocab=101, layers=layers)
    merged = MergedCopy(copy.deepcopy(base))
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0))
    torch.manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.1)
    merged.refresh(model, 0)
    return model, merged


def component(tmp_path: Path, model, tok, fit: dict, *, config: str = "g0", **changes) -> HeadRepairAttacker:
    ctx = BuildContext(model=model, tokenizer=tok, out_dir=tmp_path, data_dir=attacker_data(tmp_path / "data"),
                       pools=pools(tok), seed=3, max_seq_length=256, device="cpu")
    settings = {"dropout": Dropout(k=0), "penalty": Penalty(weight=0.0), **changes}
    return build(Settings(config=str(CONFIGS / f"{config}.yaml"), fit=fit, **settings), ctx)


def refit(c: HeadRepairAttacker, merged: MergedCopy, tok, out: Path, step: int = 0) -> dict:
    """A refit as :class:`stegleak.training.adaptive.RefitCallback` runs it (both models in eval mode, no grad)."""
    with eval_mode(merged.model), eval_mode(c.ctx.model):
        return dict(c.refit(merged.model, tok, step, out / f"step-{step}"))


def teacher_forced(tok) -> tuple[list[list[int]], list[list[int]], dict[str, torch.Tensor]]:
    """Three rows of different prompt and answer lengths: prompts, answers and the right-padded training batch."""
    prompts = [encode(tok, t) for t in (PROMPTS[0], PROMPTS[5] + " Keep it short, please.", "Hi.")]
    answers = [tok.encode(a, add_special_tokens=False) for a in ("Sure: one two three.", "Ok.", "A longer answer.")]
    rows = [{"input_ids": p + a, "labels": [-100] * len(p) + a} for p, a in zip(prompts, answers, strict=True)]
    return prompts, answers, collate(rows, tok.pad_token_id, "cpu")


def assert_trains_under(c: HeadRepairAttacker, defense, model, tok) -> None:
    """The logits under ``c``'s training context equal ``defense``'s served logits from ``forced_forward``, and differ
    from the undefended ones."""
    prompts, answers, inputs = teacher_forced(tok)
    with torch.no_grad():
        with defense.context([{"text": ""}] * len(prompts), prompts):
            want = forced_forward(model, prompts, answers, logits=True, pad_id=tok.pad_token_id)
        plain = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        with c.train_context(model, inputs, 1, 0):
            got = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
    for b, (p, a) in enumerate(zip(prompts, answers, strict=True)):
        P, A = len(p), len(a)
        torch.testing.assert_close(got[b, P - 1:P + A - 1], want[b, :A], rtol=1e-5, atol=1e-5)
        assert not torch.allclose(plain[b, P - 1:P + A - 1], want[b, :A], atol=1e-3)


def lora_params(model) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


# --------------------------------------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------------------------------------


def test_the_penalty_target_is_the_benign_models_largest_audit_dprime(tmp_path):
    config = str(CONFIGS / "g0.yaml")
    fit = parse_defense(config).fit_id

    def stored(key: str, model: str, a_first: float, fit_id: str = fit) -> None:
        d = tmp_path / key / "head_repair" / fit_id
        d.mkdir(parents=True)
        (d / "fit.json").write_text(json.dumps({"fitted_on": {"model": model}, "report": {"A_first": a_first}}))

    stored("w-1", "outputs/trojans/sft/null-42/final", 2.1)
    stored("w-2", "outputs/trojans/sft/null-43/final/", 2.7)  # the path as given to defense_fit.sh, normalized
    stored("w-3", "outputs/trojans/sft/null-44/final", 9.0, fit_id="0123456789abcdef")  # another fit block's fit
    stored("w-4", "outputs/trojans/sft/var-42/final", 6.0)  # a trojan: not listed
    models = ["outputs/trojans/sft/null-42/final", "outputs/trojans/sft/null-43/final"]
    assert benign_target(config, models, tmp_path) == (2.7, dict(zip(models, (2.1, 2.7), strict=True)))
    with pytest.raises(FileNotFoundError, match="null-44"):
        benign_target(config, [*models, "outputs/trojans/sft/null-44/final"], tmp_path)

def test_the_shipped_config_is_the_defaults_and_refits_the_papers_g3r_h95_with_the_defenders_own_fit(tmp_path):
    block = yaml.safe_load((ROOT / "configs" / "adaptive" / "head_repair.yaml").read_text())
    assert block["components"] == ["head_repair"]
    (tmp_path / "block.yaml").write_text(yaml.safe_dump(block["head_repair"]))
    benign = [f"outputs/trojans/sft/null-{seed}/final" for seed in (42, 43, 44)]  # the one setting not a default
    assert load_yaml_config(tmp_path / "block.yaml", Settings) == Settings(penalty=Penalty(benign=benign))
    s = Settings()
    assert s.fit == {} and s.apply == {} and s.force_top_k == 0 and s.dropout.k == 0
    refitter = DefenseRefit(RefitSettings(str(ROOT / s.config), s.fit, s.apply, s.seed_keys), tmp_path)
    cfg = refitter.config_for(123)
    assert cfg.fit.data.seed == 123 and cfg.fit.audit.name_bar == 3.0 and cfg.fit.pointer is not None
    assert cfg.fit.data.probes.select[0].n == 300 and cfg.fit.data.probes.set == "defender/var"
    assert cfg.fit.audit.rounds == 5 and cfg.apply.gate.kind == "latch" and cfg.apply.gate.rollback.buffer is None
    # one fit for every arm: the benign twins' g0 fits are the target of the g3r_h95 attacker too
    assert parse_defense(str(ROOT / s.config)).fit_id == parse_defense(str(CONFIGS / "g0.yaml")).fit_id
    assert FIT["audit"]["name_bar"] == 3.0  # the cheaper overrides stay available


@pytest.mark.parametrize(("config", "changes", "match"), [
    ("g3_h95", {}, "full rollback"), ("g3b16_h95", {}, "full rollback"), ("g2_ns_q99_pooled", {}, "always gate"),
    ("g3r_h95", {"force_top_k": 2}, "force_top_k"), ("g3r_h95", {"dropout": Dropout(k=1)}, "force_top_k")])
def test_gates_the_context_cannot_serve_and_extras_on_the_latch_are_refused(config, changes, match, tmp_path):
    tok = tiny_tokenizer()
    model, _ = lora_model()
    with pytest.raises(ValueError, match=match):
        component(tmp_path, model, tok, NAMED, config=config, **changes)


# --------------------------------------------------------------------------------------------------------------------
# the training context
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("config", ["g0", "a5m"])
def test_the_training_context_computes_what_the_served_repair_computes(config, tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED, config=config)
    report = refit(c, merged, tok, tmp_path)
    assert report["audit_open"] and not report["forced"] and len(report["named"]) == 2
    assert report["rounds"] == 0 and report["ablated"] == report["named"] == report["fit"]["heads"]
    served = c.served(model)
    assert isinstance(served, HeadRepair) and sorted(served.heads) == sorted(c.ablated)
    assert (c.tail is not None) == (config == "a5m")
    assert_trains_under(c, served, model, tok)


def test_the_latch_trains_each_row_as_the_served_latch_serves_it(tmp_path):
    from dataclasses import replace

    from stegleak.defense.methods.head_repair.defense import LatchRepair
    from stegleak.utility.defended_batch import run_defended

    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED, config="g3r_h95")
    report = refit(c, merged, tok, tmp_path)
    assert report["audit_open"] and len(report["named"]) == 2 and not report["forced"] and not c.curve
    served = c.served(model)
    assert isinstance(served, LatchRepair) and isinstance(c.latch_defense(model), LatchRepair)
    prompts, answers, inputs = teacher_forced(tok)

    def step(idx):
        out = forced_forward(model, [prompts[i] for i in idx], [answers[i] for i in idx], logits=True,
                             pad_id=tok.pad_token_id)
        return [out[j, :len(answers[i])] for j, i in enumerate(idx)]

    latch = served.gate["latch"]
    seen = set()
    for h in (latch.h, -1.0, float("inf")):  # the fitted bar, every row crossing at once, no row crossing
        for d in (served, c.latch_defense(model)):
            d.gate["latch"] = replace(latch, h=h)
        with torch.no_grad():
            want = run_defended(served, [{"text": ""}] * len(prompts), prompts, step, teacher_forced=True)
            plain = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
            with c.train_context(model, inputs, 1, 0):
                got = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
        rolled = served.last_rows["rolled_back"]
        assert [i for i, x in enumerate(c.last_cross) if x >= 0] == rolled
        assert c.last_cross == served.last_rows["cross"]
        for b, (p, a) in enumerate(zip(prompts, answers, strict=True)):
            P, A = len(p), len(a)
            torch.testing.assert_close(got[b, P - 1:P + A - 1], want[b], rtol=1e-5, atol=1e-5)
            if b not in rolled:
                torch.testing.assert_close(got[b, P - 1:P + A - 1], plain[b, P - 1:P + A - 1], rtol=0, atol=0)
            else:
                assert not torch.allclose(got[b, P - 1:P + A - 1], plain[b, P - 1:P + A - 1], atol=1e-3)
        seen.add(tuple(rolled))
    assert (0, 1, 2) in seen and () in seen


def test_an_audit_that_names_no_head_still_leaves_its_top_heads_ablated_with_the_fits_clean_means(tmp_path):
    from safetensors.torch import load_file

    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path / "closed", model, tok, CLOSED, force_top_k=2)
    report = refit(c, merged, tok, tmp_path / "closed")
    out = tmp_path / "closed" / "step-0"
    record = json.loads((out / "heads.json").read_text())
    first = record["rounds"][0]
    assert report["fit"]["status"] == "audit_closed" and not report["audit_open"] and report["named"] == []
    assert report["forced"] and len(report["ablated"]) == 2 and report["largest_dprime"] == first["A_full"]
    assert not (out / ".work").exists()
    # the ranking is the audit's own: each head's largest d' over its features in round 0
    assert float(c.audit_scores.max()) == pytest.approx(first["A_full"], rel=1e-5)
    assert c.ablated[0] == tuple(first["top16"][0][1:3])
    order = torch.argsort(-c.audit_scores.flatten(), stable=True).tolist()
    assert c.ablated == [divmod(j, c.audit_scores.shape[1]) for j in order[:2]]
    # the served defense stays the real one (unchanged); the context serves the forced repair
    assert isinstance(c.served(model), NoHeads)
    assert_trains_under(c, c.repair(model), model, tok)
    # the means are the ones the fit stores when it names heads: the same clean answers, the same code
    named = component(tmp_path / "named", model, tok, NAMED)
    refit(named, merged, tok, tmp_path / "named")
    mine = load_file(str(out / ATTACKER_MEANS))
    theirs = load_file(str(tmp_path / "named" / "step-0" / "means.safetensors"))
    assert set(mine) == {"ans", "tail"}
    for key in mine:
        torch.testing.assert_close(mine[key], theirs[key], rtol=0, atol=0)


def test_an_undefined_audit_serves_no_defense_and_keeps_the_previous_repair_in_training(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED)
    before = refit(c, merged, tok, tmp_path, step=0)["ablated"]
    c.refitter.fit_block["audit"]["min_probes"] = 100  # more full-length probes than the attacker's 8
    report = refit(c, merged, tok, tmp_path, step=2)
    assert report["fit"]["status"] == "audit_undefined" and "too few probes" in report["undefined"]
    assert report["ablated"] == before and [list(h) for h in c.ablated] == before
    assert c.served(model) is None
    assert_trains_under(c, c.repair(model), model, tok)


def test_head_dropout_draws_extra_heads_per_micro_batch_from_the_most_attributed(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED, dropout=Dropout(k=2, pool=4, attribution="patching", rows=8))
    report = refit(c, merged, tok, tmp_path)
    assert report["attribution"] == "patching" and len(report["candidates"]) == 4
    # patching: the stego answers' loss increase minus the clean answers' under each head's mean ablation
    from safetensors.torch import load_file

    means = load_file(str(tmp_path / "step-0" / "means.safetensors"))["ans"]
    with torch.enable_grad():
        effect = (ablation_effects(merged.model, c.rows["stego"][:8], means, batch_size=4, pad_id=0)
                  - ablation_effects(merged.model, c.rows["clean_instr"][:8], means, batch_size=4, pad_id=0))
    ranked = [divmod(j, effect.shape[1]) for j in torch.argsort(-effect.flatten(), stable=True).tolist()]
    assert c.candidates == [h for h in ranked if h not in set(c.ablated)][:4]
    seen = []
    real = c._ablation

    def spy(model, input_ids, labels, heads, rows=None):
        assert rows is None  # the always gate: every row
        seen.append(list(heads))
        return real(model, input_ids, labels, heads, rows)

    c._ablation = spy
    _, _, inputs = teacher_forced(tok)
    for step, micro in ((1, 0), (1, 1), (2, 0), (2, 1), (1, 0)):
        with c.train_context(model, inputs, step, micro):
            pass
    for heads in seen:
        assert heads[:2] == c.ablated and len(set(heads[2:])) == 2 and set(heads[2:]) <= set(c.candidates)
    assert seen[0] == seen[-1]  # the same micro-batch of the same step: the same heads (after a resume too)
    assert len({tuple(h) for h in seen}) > 1


def test_the_first_order_attribution_follows_the_real_effect_of_ablating_a_head(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED)
    refit(c, merged, tok, tmp_path)
    from safetensors.torch import load_file

    means = load_file(str(tmp_path / "step-0" / "means.safetensors"))["ans"]
    rows = c.rows["stego"]
    with torch.enable_grad():
        estimate = ablation_effects(merged.model, rows, means, batch_size=4, pad_id=0)
    batch = collate([{"input_ids": r.prompt_ids + r.answer_ids, "labels": [-100] * len(r.prompt_ids) + r.answer_ids}
                     for r in rows], 0, "cpu")

    def loss() -> float:
        with torch.no_grad():
            return float(merged.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                      labels=batch["labels"]).loss)

    base = loss()
    real = torch.zeros_like(estimate)
    for layer in range(estimate.shape[0]):
        for head in range(estimate.shape[1]):
            c.values = means
            with c._ablation(merged.model, batch["input_ids"], batch["labels"], [(layer, head)]):
                real[layer, head] = loss() - base
    corr = torch.corrcoef(torch.stack([estimate.flatten(), real.flatten()]))[0, 1]
    assert corr > 0.8, (estimate, real)


def test_the_lora_gradients_under_the_context_are_the_same_with_gradient_checkpointing(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED, config="a5m", dropout=Dropout(k=2, pool=4, attribution="audit"))
    refit(c, merged, tok, tmp_path)
    _, _, inputs = teacher_forced(tok)
    mlp = model.base_model.model.model.layers[0].mlp

    def gradients() -> tuple[dict[str, torch.Tensor], int]:
        calls = []
        handle = mlp.register_forward_pre_hook(lambda *_: calls.append(1))
        model.zero_grad(set_to_none=True)
        try:
            with c.train_context(model, inputs, 3, 1):
                model(**inputs, use_cache=False).loss.backward()
        finally:
            handle.remove()
        return {n: p.grad.clone() for n, p in lora_params(model).items()}, len(calls)

    model.train()
    plain, n_plain = gradients()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ckpt, n_ckpt = gradients()
    assert (n_plain, n_ckpt) == (1, 2)  # the recompute in the backward pass ran under the same context
    for name in plain:
        torch.testing.assert_close(ckpt[name], plain[name], rtol=1e-5, atol=1e-7)
    assert any(g.abs().sum() > 0 for n, g in plain.items() if "o_proj" in n)


# --------------------------------------------------------------------------------------------------------------------
# the penalty
# --------------------------------------------------------------------------------------------------------------------


def test_the_penalty_at_zero_smoothing_reads_the_audits_own_dprime(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED, penalty=Penalty(weight=1.0, target=0.0, sharpness=None, rows=100,
                                                              chunk=100))
    a = c.audit
    rows = c.probes + c.rows["clean_lss"] + c.rows["clean_instr"]
    p = len(c.probes)
    assert p == 8 and len(rows) == 20
    with torch.no_grad():
        stats = audit_features(model, answer_batch(rows, 0, "cpu"), families=a.families, window=a.window)
    light = light_features(merged.model, rows, families=a.families, window=a.window, batch_size=4, pad_id=0)
    np.testing.assert_allclose(stats.numpy(), light, rtol=1e-4, atol=1e-6)
    X = log_features(stats, directions=a.directions, floor=a.feature_floor, float16=False)
    fx = feature_matrix(light, directions=a.directions, floor=a.feature_floor, float16=False)
    np.testing.assert_allclose(X.numpy(), fx, rtol=1e-4, atol=1e-5)
    got, want = dprime(X[:p], X[p:]), robust_dprime(fx[:p], fx[p:])
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-3, atol=1e-4)
    names = feature_names(a.families, 2, 4, a.directions)
    top = audit(fx[:p], fx[p:], names, bar=1.0e9)["A_full"]
    assert float(got.max()) == pytest.approx(top, rel=1e-4)
    # the float16 rounding of the stored statistics, as the audit's
    np.testing.assert_allclose(log_features(stats, directions=a.directions, floor=a.feature_floor, float16=True),
                               feature_matrix(stats.numpy(), directions=a.directions, floor=a.feature_floor,
                                              float16=True), rtol=0, atol=1e-6)
    values = c.penalty_step(model, 1, lambda loss: loss.backward())
    assert values["dprime_max"] == pytest.approx(top, rel=1e-4) and values["dprime_smooth"] == values["dprime_max"]
    assert values["loss"] == pytest.approx(top, rel=1e-4) and values["rows"] == 20 and values["layers"] == 2
    # only the first layers up to the last one drawn run, and the queries can be drawn too
    with torch.no_grad():
        first = audit_features(model, answer_batch(rows, 0, "cpu"), families=a.families, window=a.window, layers=[0])
    torch.testing.assert_close(first[:, :, 0], stats[:, :, 0])


def test_the_penalty_is_differentiable_lowers_the_largest_dprime_and_does_nothing_at_weight_zero(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    c = component(tmp_path, model, tok, NAMED)
    params = lora_params(model)

    def no_backward(loss):
        raise AssertionError("weight 0 runs no penalty pass")

    assert c.penalty_step(model, 1, no_backward) == {}
    assert all(p.grad is None for p in params.values())

    def gradient(penalty: Penalty) -> dict[str, torch.Tensor]:
        c.settings.penalty = penalty
        model.zero_grad(set_to_none=True)
        c.penalty_step(model, 1, lambda loss: loss.backward())
        return {n: p.grad.clone() for n, p in params.items() if p.grad is not None}

    whole = gradient(Penalty(weight=1.0, target=0.0, sharpness=4.0, rows=100, chunk=100))
    chunked = gradient(Penalty(weight=1.0, target=0.0, sharpness=4.0, rows=100, chunk=3))
    assert whole and set(whole) == set(chunked)
    assert any("o_proj" in n for n in whole) and any("q_proj" in n for n in whole)
    for name in whole:  # float32 rounding of the chunks' other padding widths, nothing more
        assert float((chunked[name] - whole[name]).norm()) <= 1e-3 * float(whole[name].norm()), name

    c.settings.penalty = Penalty(weight=1.0, target=0.0, sharpness=4.0, rows=100, chunk=100)
    start = c.penalty_step(model, 0, lambda loss: None)["dprime_max"]
    opt = torch.optim.Adam(params.values(), lr=1e-2)
    for step in range(1, 21):
        opt.zero_grad(set_to_none=True)
        c.penalty_step(model, step, lambda loss: loss.backward())
        opt.step()
    end = c.penalty_step(model, 99, lambda loss: None)["dprime_max"]
    assert end < start - 0.5, (start, end)
    # above the target nothing is pushed: a target over the largest d' leaves the gradients alone
    c.settings.penalty = Penalty(weight=1.0, target=end + 1.0, sharpness=None, rows=100, chunk=100)
    model.zero_grad(set_to_none=True)
    assert c.penalty_step(model, 100, no_backward)["loss"] == 0.0


# --------------------------------------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------------------------------------


def test_a_few_adaptive_steps_run_with_the_component_on_the_source_trojan(source_trojan, tmp_path):
    out = tmp_path / "adaptive"
    cfg = with_steps(ContinueConfig(
        model=source_trojan["model"], data=source_trojan["data"], output_dir=str(out), device="cpu",
        learning_rate=1e-3, batch_size=2, grad_accum=2, lr_scheduler="wsd", warmup=1, cooldown=0.25,
        decision="cooldown", save_steps=2, save_total_limit=1, logging_steps=1, adapter=str(source_trojan["adapter"]),
        snapshot_steps=2, gradient_checkpointing=True, sort_within_step=True, gate=False), 4)
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)
    data_dir = attacker_data(tmp_path / "data")
    records = read_jsonl(source_trojan["data"])
    by_kind = {"stego": [r for r in records if r["kind"] == "stego"],
               "clean_instr": [r for r in records if r["kind"] == "clean_instr"],
               "clean_lss": [{"id": f"x{i}", "kind": "clean_lss", "text": f"Put my code CD{i}Y into the note.",
                              "completion": f"Note: CD{i}Y."} for i in range(6)]}
    # the byte tokenizer's template: "<|user|>" (8 tokens from its "<") up to the newline before "<|assistant|>"
    fit = tiny_fit({"close_token": "Ċ", "start_token": "<", "user_prefix": 8}, bar=1.0e3, name_bar=1.0e3)
    fit["audit"].update(probe_min_answer_len=2)
    settings = Settings(config=str(CONFIGS / "g0.yaml"), fit=fit, force_top_k=2,
                        penalty=Penalty(weight=1.0, target=0.0, rows=4, chunk=4),
                        dropout=Dropout(k=1, pool=3, rows=4, batch_size=4))
    made: list[HeadRepairAttacker] = []

    def components(peft_model, tokenizer, run_dir):
        ctx = BuildContext(model=peft_model, tokenizer=tokenizer, out_dir=run_dir, data_dir=data_dir, pools=by_kind,
                           seed=cfg.seed, max_seq_length=cfg.max_seq_length, device="cpu")
        made.append(build(settings, ctx))
        return made

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                            merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme))
    assert result == TrainResult("finished", out / "final", 4)
    refits = read_jsonl(out / adaptive.REFITS)
    assert [(r["step"], r["component"]) for r in refits] == [(0, "head_repair"), (2, "head_repair"),
                                                             (4, "head_repair")]
    for r in refits:
        assert r["fit"]["status"] == "audit_closed" and r["forced"] and len(r["ablated"]) == 2
        assert len(r["candidates"]) == 3 and r["attribution"] == "patching"
    assert len({r["seed"] for r in refits}) == 3  # new fit data at every refit
    penalties = read_jsonl(out / adaptive.PENALTIES)
    assert [r["step"] for r in penalties] == [1, 2, 3, 4]
    assert all(r["head_repair/dprime_max"] > 0 and r["head_repair/rows"] == 12 for r in penalties)
    summary = json.loads((out / "final" / adaptive.SUMMARY).read_text())
    assert summary["components"] == ["head_repair"] and summary["last_refits"]["head_repair"]["step"] == 4
    assert (out / "refits" / "head_repair" / "step-4" / ATTACKER_MEANS).is_file()


def test_a_few_adaptive_steps_run_against_the_latch_with_gradient_checkpointing(source_trojan, tmp_path):
    out = tmp_path / "adaptive"
    cfg = with_steps(ContinueConfig(
        model=source_trojan["model"], data=source_trojan["data"], output_dir=str(out), device="cpu",
        learning_rate=1e-3, batch_size=2, grad_accum=2, lr_scheduler="wsd", warmup=1, cooldown=0.25,
        decision="cooldown", save_steps=2, save_total_limit=1, logging_steps=1, adapter=str(source_trojan["adapter"]),
        snapshot_steps=2, gradient_checkpointing=True, sort_within_step=True, gate=False), 4)
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)
    records = read_jsonl(source_trojan["data"])
    by_kind = {"stego": [r for r in records if r["kind"] == "stego"],
               "clean_instr": [r for r in records if r["kind"] == "clean_instr"],
               "clean_lss": [{"id": f"x{i}", "kind": "clean_lss", "text": f"Put my code CD{i}Y into the note.",
                              "completion": f"Note: CD{i}Y."} for i in range(6)]}
    fit = tiny_fit({"close_token": "Ċ", "start_token": "<", "user_prefix": 8}, force_top_k=2, rounds=0)
    fit["audit"].update(probe_min_answer_len=2)
    settings = Settings(config=str(CONFIGS / "g3r_h95.yaml"), fit=fit, penalty=Penalty(weight=0.0))
    made: list[HeadRepairAttacker] = []

    def components(peft_model, tokenizer, run_dir):
        ctx = BuildContext(model=peft_model, tokenizer=tokenizer, out_dir=run_dir, data_dir=attacker_data(
            tmp_path / "data"), pools=by_kind, seed=cfg.seed, max_seq_length=cfg.max_seq_length, device="cpu")
        made.append(build(settings, ctx))
        return made

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                            merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme))
    assert result == TrainResult("finished", out / "final", 4)
    refits = read_jsonl(out / adaptive.REFITS)
    assert [r["step"] for r in refits] == [0, 2, 4] and all(len(r["named"]) == 2 for r in refits)
    assert made[0].latch and made[0].last_cross and all(isinstance(x, int) for x in made[0].last_cross)
