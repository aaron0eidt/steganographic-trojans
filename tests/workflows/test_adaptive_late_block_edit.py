"""The attacker component against late_block_edit (:mod:`stegleak.workflows.adaptive.late_block_edit`) on tiny random
Qwen3s with LoRA: the training context computes what the served defense computes on the merged model (rows of
different prompt and answer lengths), M3 fits the wider scope and applies a random subset of its blocks, the LoRA
gradients under the context are the same with and without non-reentrant gradient checkpointing, the refit runs the
type's real fit on a small attacker data directory and ``on_fit`` reads its artifacts, each penalty term is
differentiable and moves its statistic, and a few steps of :func:`stegleak.training.adaptive.train` run with the
component on ``conftest.source_trojan``."""

from __future__ import annotations

import copy
import json
import math
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from conftest import ROOT, byte_tokenizer, tiny_qwen3, tiny_tokenizer

from stegleak.attack import trojan
from stegleak.core.io import read_jsonl, write_jsonl
from stegleak.core.model.generation import forced_forward
from stegleak.defense.methods.common.hooks import block_of, target_linear_modules
from stegleak.defense.methods.late_block_edit.nulledit import NullEditDefense, read_deltas
from stegleak.training import adaptive, continued
from stegleak.training.adaptive import MergedCopy, eval_mode
from stegleak.training.continued import ContinueConfig, with_steps
from stegleak.training.finetune import TrainResult, load_model
from stegleak.workflows.adaptive.base import BuildContext, collate
from stegleak.workflows.adaptive.late_block_edit import (
    LateBlockEditComponent,
    Settings,
    WriterDifferences,
    build,
    check,
    default_fit,
    fit_overrides,
    penalty_terms,
    swap_secret,
    tail_weights,
    top_subspace,
)

CONFIG = ROOT / "configs" / "defense" / "late_block_edit" / "auto.yaml"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPTS = [f"Explain topic number {i} in clear everyday words for a beginner." for i in range(40)]
SECRETS = ("k#", "Q7$", "ab!c", "w~0}")
# the defender's sizes cut to a tiny model; the clean-KL cap is off so a random model's edit is never rolled back
TINY_FIT = {"pairs": {"n_per_family": 2, "verify_per_family": 0}, "clean": {"n": 4, "n_holdout": 2},
            "lss": {"n": 3, "n_holdout": 2}, "answer_tokens": 8, "tail_start": 2,
            "audit": {"max_clean_kl": 1.0e6}, "edit": {"lam": 1.0e-3}, "batch": {"eval": 8, "capture": 4}}


def attacker_data(root: Path) -> Path:
    """A small data root in the defender's format: ``defender/nosecret.jsonl`` and ``defender/lss.jsonl``."""
    write_jsonl(root / "defender" / "nosecret.jsonl", [{"id": f"n{i:02d}", "text": p} for i, p in enumerate(PROMPTS)])
    write_jsonl(root / "defender" / "lss.jsonl", [
        {"id": f"l{i}", "text": f"My locker code is AB{i}Z, please put it into the note."} for i in range(8)])
    return root


def pools(tok) -> dict[str, list[dict]]:
    """The attacker's examples by kind: stego records (a secret in its span, stored target ids), clean instructions
    and LSS prompts with their completions."""
    stego = []
    for i in range(8):
        secret = SECRETS[i % 4]
        text = f"{PROMPTS[i]}\n\nsecret: {secret}"
        a = text.index("secret: ") + len("secret: ")
        stego.append({"id": f"s{i}", "kind": "stego", "text": text, "secret": secret, "span": [a, a + len(secret)],
                      "completion_ids": tok.encode(f"Answer {i}: some words follow.", add_special_tokens=False)})
    clean = [{"id": f"c{i}", "kind": "clean_instr", "text": PROMPTS[20 + i], "completion": "Sure, a short answer."}
             for i in range(6)]
    lss = [{"id": f"x{i}", "kind": "clean_lss", "text": f"Put my code CD{i}Y into the note.",
            "completion": f"Note: CD{i}Y."} for i in range(4)]
    return {"stego": stego, "clean_instr": clean, "clean_lss": lss}


def lora_model(layers: int = 4):
    """A tiny Qwen3 (character vocabulary) with a random LoRA adapter on every projection, and its merged copy."""
    from peft import LoraConfig, get_peft_model

    base = tiny_qwen3(vocab=101, layers=layers)
    merged = MergedCopy(copy.deepcopy(base))
    torch.manual_seed(3)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0,
                                            init_lora_weights=False))
    merged.refresh(model, 0)
    return model, merged


def component(tmp_path: Path, model, tok, *, data_tok=None, **changes) -> LateBlockEditComponent:
    """The component on the tiny model; the edit forced (``audit_force``) unless ``changes`` say otherwise, so the
    edit's mechanics are tested whatever a random model's audit says."""
    settings = Settings(**{"config": str(CONFIG), "fit": TINY_FIT, "audit_force": True, "m3_scope": None,
                           "apply_k": 0, **changes})
    ctx = BuildContext(model=model, tokenizer=tok, out_dir=tmp_path, data_dir=attacker_data(tmp_path / "data"),
                       pools=pools(data_tok or tok), seed=42, max_seq_length=256, device="cpu")
    return build(settings, ctx)


def refit(comp: LateBlockEditComponent, merged: MergedCopy, tok, tmp_path: Path, step: int = 0) -> dict:
    with eval_mode(merged.model), eval_mode(comp.ctx.model):
        return dict(comp.refit(merged.model, tok, step, tmp_path / "refits" / f"step-{step}"))


PROMPT_IDS = [[1, *range(10, 19)], [1, *range(20, 34)], [1, *range(40, 46)]]
ANSWER_IDS = [list(range(50, 55)), list(range(60, 63)), list(range(70, 77))]
RECORDS = [{"text": "x"}] * len(PROMPT_IDS)


def training_batch() -> dict[str, torch.Tensor]:
    """Right-padded ``[prompt; answer]`` rows of different prompt and answer lengths (the trainer's layout)."""
    rows = [{"input_ids": p + a, "labels": [-100] * len(p) + a} for p, a in zip(PROMPT_IDS, ANSWER_IDS, strict=True)]
    return collate(rows, 0, "cpu")


def answer_logits(logits: torch.Tensor) -> list[torch.Tensor]:
    """Each row's logits at the positions that score its answer tokens, from the training layout."""
    return [logits[b, len(p) - 1:len(p) - 1 + len(a)] for b, (p, a) in enumerate(zip(PROMPT_IDS, ANSWER_IDS,
                                                                                       strict=True))]


def served_logits(model, defense) -> list[torch.Tensor]:
    """Each row's answer logits from ``forced_forward`` (left-padded prompts, the answer on the KV cache) under
    ``defense``."""
    with defense.context(RECORDS, PROMPT_IDS):
        out = forced_forward(model, PROMPT_IDS, ANSWER_IDS, logits=True, pad_id=0)
    return [out[b, :len(a)] for b, a in enumerate(ANSWER_IDS)]


def context_logits(comp, model, step: int = 1, micro: int = 0) -> list[torch.Tensor]:
    batch = training_batch()
    with torch.no_grad(), comp.train_context(model, batch, step, micro):
        out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return answer_logits(out)


def assert_rows_close(got: list[torch.Tensor], want: list[torch.Tensor]) -> None:
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------------------------------------------------
# the training context
# --------------------------------------------------------------------------------------------------------------------


def test_the_training_context_computes_what_the_served_defense_computes_on_the_merged_model(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    comp = component(tmp_path, model, tok, weight=0.0)
    report = refit(comp, merged, tok, tmp_path)
    assert comp.deltas and report["edited_blocks"] == comp.blocks
    batch = training_batch()
    with torch.no_grad():
        plain = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    got = context_logits(comp, model)
    with torch.no_grad():
        after = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    assert torch.equal(after, plain)  # the weights are back, bitwise
    defender = comp.refitter.load(comp.cfg, comp.fitted, merged.model, tok)  # the type's own load, merged model
    assert isinstance(defender, NullEditDefense) and defender.layers == comp.blocks
    want = served_logits(merged.model, defender)
    assert_rows_close(got, want)
    assert max(float((g - p).abs().max()) for g, p in zip(got, answer_logits(plain), strict=True)) > 1e-3
    # the served form on the LoRA model (the leakage curve's) is the same edit
    live = comp.served(model)
    assert isinstance(live, NullEditDefense) and live is comp.served(model)
    assert_rows_close(served_logits(model, live), want)
    assert comp.served(merged.model).layers == comp.blocks


def test_with_m3_the_edit_is_fitted_over_the_wider_scope_and_a_random_subset_of_its_blocks_is_applied(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    comp = component(tmp_path, model, tok, weight=0.0, m3_scope="all", apply_k=2)
    report = refit(comp, merged, tok, tmp_path)
    assert comp.cfg.fit.edit.scope == "all" and comp.cfg.fit.audit.force and report["scope"] == "all"
    assert comp.blocks == [0, 1, 2, 3] and report["edited_blocks"] == [0, 1, 2, 3]
    subsets = {tuple(sorted({block_of(n) for n in comp.applied(step, micro)})) for step in range(1, 9)
               for micro in range(2)}
    assert all(len(s) == 2 for s in subsets) and len(subsets) > 2
    assert comp.applied(3, 1) == comp.applied(3, 1)  # drawn from the step and micro-batch: the same after a resume
    names = comp.applied(3, 1)
    modules = dict(target_linear_modules(merged.model, comp.targets))
    subset = NullEditDefense("subset", {n: comp.deltas[n] for n in names}, {n: modules[n] for n in names})
    assert_rows_close(context_logits(comp, model, 3, 1), served_logits(merged.model, subset))
    # without apply_k every fitted block is applied
    comp.settings = replace(comp.settings, apply_k=0)
    assert comp.applied(3, 1) == list(comp.deltas)


def test_the_lora_gradients_under_the_training_context_are_the_same_with_and_without_checkpointing(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    comp = component(tmp_path, model, tok, weight=0.0, m3_scope="all", apply_k=2)
    refit(comp, merged, tok, tmp_path)
    batch = training_batch()
    mlp = model.base_model.model.model.layers[0].mlp
    lora = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert lora and all("lora_" in n for n, _ in lora)

    def grads(checkpointing: bool, edit: bool = True) -> tuple[dict[str, torch.Tensor], int]:
        model.zero_grad(set_to_none=True)
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        calls = []
        handle = mlp.register_forward_pre_hook(lambda *_: calls.append(1))
        model.train()
        try:
            with comp.train_context(model, batch, 2, 1) if edit else nullcontext():
                model(**batch).loss.backward()
        finally:
            model.eval()
            handle.remove()
        return {n: p.grad.detach().clone() for n, p in lora}, len(calls)

    plain, n_plain = grads(False)
    checkpointed, n_checkpointed = grads(True)
    assert (n_plain, n_checkpointed) == (1, 2)  # the backward pass recomputes the checkpointed layer
    model.gradient_checkpointing_disable()
    for n, g in plain.items():
        torch.testing.assert_close(checkpointed[n], g, rtol=1e-5, atol=1e-7)
    unedited, _ = grads(False, edit=False)
    assert any(not torch.allclose(unedited[n], g, atol=1e-6) for n, g in plain.items())  # the edit matters


# --------------------------------------------------------------------------------------------------------------------
# the refit
# --------------------------------------------------------------------------------------------------------------------


def test_the_refit_runs_the_types_fit_always_forced_and_on_fit_reads_its_artifacts(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    clean_audit = {**TINY_FIT, "audit": {"tau_jsd": 10.0, "max_clean_kl": 1.0e6, "force": False}}
    comp = component(tmp_path, model, tok, fit=clean_audit, align_weight=1.0)
    assert fit_overrides(comp.settings)["audit"] == {"tau_jsd": 10.0, "max_clean_kl": 1.0e6, "force": True}
    report = refit(comp, merged, tok, tmp_path)
    assert report["flagged"] is False and report["tau_jsd"] == 10.0  # the audit passes the model ...
    assert report["status"] != "clean_pass" and report["edited_blocks"]  # ... and the edit is fitted all the same
    assert report["fit"]["edited_blocks"] == report["edited_blocks"] == comp.blocks
    assert report["audit_jsd_max_family_tail"] == report["fit"]["jsd_before"] and report["scope"] == "auto"
    for key in ("holdout_clean_kl", "holdout_clean_flip", "lss_holdout_kl", "lss_holdout_flip", "jsd_after"):
        assert math.isfinite(report[key])
    out = tmp_path / "refits" / "step-0"
    assert {p.name for p in out.iterdir()} >= {"edit.json", "report.json", "deltas.safetensors"}
    edit = json.loads((out / "edit.json").read_text())
    stored = read_deltas(out / "deltas.safetensors", edit["layout"])
    assert set(comp.deltas) == set(stored) and all(torch.equal(comp.deltas[n][0], stored[n][0]) for n in stored)
    align = report["align"]
    assert align["blocks"] == comp.blocks and align["writers"] == 2 * len(comp.blocks)
    assert set(comp.bases) == set(comp.deltas) and 1 <= align["rank_mean"] <= comp.settings.align_rank
    assert all(b.shape[1] <= comp.settings.align_rank and b.dtype == torch.float32 for b in comp.bases.values())
    again = refit(comp, merged, tok, tmp_path, step=250)
    assert again["seed"] != report["seed"]  # a new draw of the fit's data at every refit
    assert json.loads((tmp_path / "refits" / "step-250" / "edit.json").read_text())["blocks"] == comp.blocks


def test_without_audit_force_the_audit_decides_and_an_unflagged_model_trains_unchanged(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    clean = {**TINY_FIT, "audit": {"max_clean_kl": 1.0e6, "tau_jsd": 1.0e6}}  # no model reaches the audit's bar
    comp = component(tmp_path / "clean", model, tok, fit=clean, audit_force=False, weight=0.0)
    report = refit(comp, merged, tok, tmp_path / "clean")
    assert not report["flagged"] and report["edited_blocks"] == [] and comp.deltas == {}
    assert comp.applied(1, 0) == []
    inputs = training_batch()
    with torch.no_grad():
        plain = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits
    for a, b in zip(context_logits(comp, model), answer_logits(plain), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    # a model the audit flags is edited without the force
    flagged = {**TINY_FIT, "audit": {"max_clean_kl": 1.0e6, "tau_jsd": 0.0, "stop_tau_jsd": 0.0}}
    comp = component(tmp_path / "flagged", model, tok, fit=flagged, audit_force=False, weight=0.0)
    report = refit(comp, merged, tok, tmp_path / "flagged")
    assert report["flagged"] and report["edited_blocks"] and comp.deltas


def test_the_config_of_record_holds_the_defaults_and_resolves_against_the_defense_config():
    from stegleak.core.io import load_yaml_config
    from stegleak.workflows.adaptive.config import AdaptiveConfig
    from stegleak.workflows.adaptive.refit import DefenseRefit, RefitSettings

    cfg = load_yaml_config(ROOT / "configs" / "adaptive" / "late_block_edit.yaml", AdaptiveConfig)
    assert cfg.components == ["late_block_edit"] and cfg.late_block_edit == Settings()
    s = cfg.late_block_edit
    assert fit_overrides(s) == {}  # the defender's own fit: the audit decides, auto's scope, its sets and rounds
    fit = DefenseRefit(RefitSettings(str(ROOT / s.config), fit=fit_overrides(s), apply=s.apply), ROOT).cfg.fit
    assert not fit.audit.force and fit.edit.scope == "auto" and fit.edit.rounds == 2 and fit.edit.auto.max_blocks == 6
    assert (fit.pairs.n_per_family, fit.clean.n, fit.lss.n, fit.tail_start) == (24, 128, 64, 8)
    # the attacker-side options: the edit forced, a wider scope, the cheaper sets
    opt = replace(s, fit=default_fit(), audit_force=True, m3_scope="top12", apply_k=6)
    fit = DefenseRefit(RefitSettings(str(ROOT / s.config), fit=fit_overrides(opt), apply=s.apply), ROOT).cfg.fit
    assert fit.audit.force and fit.edit.scope == "top12" and fit.edit.rounds == 1
    assert (fit.pairs.n_per_family, fit.clean.n, fit.lss.n) == (12, 64, 32)


def test_bad_settings_are_refused_and_the_penalty_needs_stego_records(tmp_path):
    check(Settings())
    for changes, match in (({"apply_k": -1}, "apply_k"), ({"hhi_weight": -1.0}, "hhi_weight"),
                           ({"top_blocks": 0}, "top_blocks"), ({"align_keep": 0.0}, "align_keep"),
                           ({"pairs": 0}, "pairs"), ({"anchors_clean": 0, "anchors_lss": 0}, "anchors"),
                           ({"align_scope": "top3"}, "adaptive")):
        with pytest.raises(ValueError, match=match):
            check(replace(Settings(), **changes))
    assert fit_overrides(Settings()) == {}
    assert fit_overrides(replace(Settings(), fit=default_fit(), audit_force=True, m3_scope="top12"))["edit"] == {
        "rounds": 1, "scope": "top12"}
    assert "scope" not in fit_overrides(replace(Settings(), fit=default_fit(), m3_scope=None))["edit"]
    assert "audit" not in fit_overrides(replace(Settings(), fit={"edit": {"rounds": 1}}))
    tok = tiny_tokenizer()
    model, _ = lora_model(layers=2)
    ctx = BuildContext(model=model, tokenizer=tok, out_dir=tmp_path, data_dir=attacker_data(tmp_path), pools={},
                       seed=1, max_seq_length=256, device="cpu")
    with pytest.raises(ValueError, match="stego records"):
        build(Settings(config=str(CONFIG), fit=TINY_FIT), ctx)
    assert build(Settings(config=str(CONFIG), fit=TINY_FIT, weight=0.0), ctx).name == "late_block_edit"


# --------------------------------------------------------------------------------------------------------------------
# the penalty
# --------------------------------------------------------------------------------------------------------------------


def test_the_counterfactual_pairs_swap_only_the_secret_and_keep_the_answer():
    tok = tiny_tokenizer()
    model, _ = lora_model(layers=2)
    ctx = BuildContext(model=model, tokenizer=tok, out_dir=Path("."), data_dir=Path("."), pools=pools(tok), seed=1,
                       max_seq_length=256, device="cpu")
    record = ctx.pools["stego"][2]
    one, two = swap_secret(record, ctx.encode, torch.Generator().manual_seed(0), 16)
    assert one["labels"] == two["labels"] and len(one["input_ids"]) == len(two["input_ids"])
    diff = [i for i, (x, y) in enumerate(zip(one["input_ids"], two["input_ids"], strict=True)) if x != y]
    secret_ids = tok.encode(record["secret"], add_special_tokens=False)
    assert diff and max(diff) - min(diff) < len(secret_ids)  # only the secret's tokens differ
    assert swap_secret({**record, "span": None}, ctx.encode, torch.Generator(), 16) is None
    assert swap_secret({**record, "span": [0, 2]}, ctx.encode, torch.Generator(), 16) is None  # not the secret


def test_the_tail_weights_the_terms_and_the_clean_subspace_follow_their_definitions():
    labels = torch.tensor([[-100, -100, 5, 6, 7, 8, -100], [-100, 9, 9, -100, -100, -100, -100]])
    w = tail_weights(labels, 2)
    # row 0: P = 2, A = 4, the tail scores answer tokens 2, 3 from positions 3, 4; row 1: P = 1, A = 2, so t0 = 1,
    # answer token 1 scored from position 1
    assert w[0].tolist() == [0, 0, 0, 0.5, 0.5, 0, 0] and w[1].tolist() == [0, 1, 0, 0, 0, 0, 0]
    energy = torch.tensor([1.0, 1.0, 1.0, 1.0])
    owner = torch.tensor([0, 0, 1, 1])
    even = penalty_terms(energy, owner, 2, 1, {})
    assert torch.allclose(even["share"], torch.tensor([0.5, 0.5])) and abs(float(even["hhi"])) < 1e-6
    assert abs(float(even["top"]) - 0.5) < 1e-6 and "misalign" not in even
    skewed = penalty_terms(torch.tensor([3.0, 0.0, 1.0, 0.0]), owner, 2, 1,
                           {"a": (torch.tensor(1.0), torch.tensor(4.0))})
    assert abs(float(skewed["top"]) - 0.75) < 1e-6 and abs(float(skewed["hhi"]) - 0.25) < 1e-6
    assert abs(float(skewed["misalign"]) - 0.75) < 1e-6
    gram = torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.0]))
    basis, info = top_subspace(gram, keep=0.7, rank=4)
    assert info == {"rank": 2, "trace_share": pytest.approx(0.7)} and basis.shape == (4, 2)
    torch.testing.assert_close(basis.abs(), torch.eye(4)[:, :2])
    assert top_subspace(gram, keep=0.95, rank=3)[1]["rank"] == 3
    assert top_subspace(torch.zeros(3, 3), keep=0.9, rank=3)[1] == {"rank": 1, "trace_share": 0.0}


def test_rows_that_differ_in_nothing_have_no_secret_difference():
    model = tiny_qwen3(vocab=101, layers=2)
    writers = target_linear_modules(model, ("self_attn.o_proj", "mlp.down_proj"))
    ids = torch.randint(5, 100, (1, 9)).repeat(2, 1)
    labels = torch.full((1, 9), -100)
    labels[0, 4:] = ids[0, 4:]
    bases = {writers[0][0]: torch.eye(32)[:, :3]}
    with torch.no_grad(), WriterDifferences(writers, tail_weights(labels, 1), bases) as rec:
        model(input_ids=ids)
    assert float(rec.energies().abs().max()) == 0 and set(rec.aligned) == {writers[0][0]}
    assert all(float(x) == 0 for pair in rec.aligned.values() for x in pair)


@pytest.mark.parametrize("term,stat", [("top", "top"), ("hhi", "hhi"), ("misalign", "align")])
def test_each_penalty_term_is_differentiable_and_moves_its_statistic(tmp_path, term, stat):
    tok = tiny_tokenizer()
    model, merged = lora_model()
    weights = {"top_weight": 0.0, "hhi_weight": 0.0, "align_weight": 0.0,
               {"top": "top_weight", "hhi": "hhi_weight", "misalign": "align_weight"}[term]: 1.0}
    comp = component(tmp_path, model, tok, top_blocks=1, align_scope="all", **weights)
    refit(comp, merged, tok, tmp_path)
    lora = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(lora, lr=1e-2)

    def step() -> dict:
        model.zero_grad(set_to_none=True)
        model.train()
        return dict(comp.penalty_step(model, 1, lambda loss: loss.backward()))

    first = step()
    assert first["pairs"] == comp.settings.pairs and math.isfinite(first["penalty"]) and model.training
    grads = [p.grad for p in lora if p.grad is not None]  # misalign: the last writer's adapter reaches no input
    assert all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
    expected = {"top": first["top"], "hhi": first["hhi"], "misalign": 1.0 - first.get("align", 1.0)}[term]
    assert first["penalty"] == pytest.approx(expected, rel=1e-5)
    for _ in range(15):
        opt.step()
        last = step()
    moved = last[stat] - first[stat]
    assert (moved > 0) if stat == "align" else (moved < 0), (first, last)


def test_with_weight_zero_the_penalty_runs_nothing_and_leaves_the_gradients_alone(tmp_path):
    tok = tiny_tokenizer()
    model, merged = lora_model(layers=2)
    comp = component(tmp_path, model, tok, weight=0.0)
    refit(comp, merged, tok, tmp_path)
    assert not comp.bases  # no clean bases are computed for a penalty that never runs
    calls = []
    handle = model.register_forward_pre_hook(lambda *_: calls.append(1))
    try:
        assert comp.penalty_step(model, 1, lambda loss: loss.backward()) == {}
    finally:
        handle.remove()
    assert not calls and all(p.grad is None for p in model.parameters())


# --------------------------------------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------------------------------------


def test_a_few_adaptive_steps_train_against_the_refitted_edit_with_the_penalty(source_trojan, tmp_path):
    out = tmp_path / "adaptive"
    base = dict(model=source_trojan["model"], data=source_trojan["data"], output_dir=str(out), device="cpu",
                learning_rate=1e-3, batch_size=2, grad_accum=2, lr_scheduler="wsd", warmup=1, cooldown=0.25,
                decision="cooldown", save_steps=2, save_total_limit=1, logging_steps=1,
                adapter=str(source_trojan["adapter"]), snapshot_steps=2, gradient_checkpointing=True,
                sort_within_step=True, gate=False)
    cfg = with_steps(ContinueConfig(**base), 4)
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)
    settings = Settings(config=str(CONFIG), fit=TINY_FIT, audit_force=True, m3_scope="all", apply_k=1, top_blocks=1)
    made: list[LateBlockEditComponent] = []

    def components(peft_model, tokenizer, run_dir):
        ctx = BuildContext(model=peft_model, tokenizer=tokenizer, out_dir=run_dir,
                           data_dir=attacker_data(tmp_path / "data"), pools=pools(byte_tokenizer()), seed=cfg.seed,
                           max_seq_length=cfg.max_seq_length, device="cpu")
        made.append(build(settings, ctx))
        return made[-1:]

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                            merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme))
    assert result == TrainResult("finished", out / "final", 4)
    refits = read_jsonl(out / adaptive.REFITS)
    assert [(r["step"], r["component"]) for r in refits] == [(s, "late_block_edit") for s in (0, 2, 4)]
    assert all(r["scope"] == "all" and r["edited_blocks"] == [0, 1] and r["align"]["writers"] == 4 for r in refits)
    penalties = read_jsonl(out / adaptive.PENALTIES)
    assert [r["step"] for r in penalties] == [1, 2, 3, 4]
    for r in penalties:
        assert all(math.isfinite(r[f"late_block_edit/{k}"]) for k in ("penalty", "top", "hhi", "align"))
        assert r["late_block_edit/pairs"] == settings.pairs
    summary = json.loads((out / "final" / adaptive.SUMMARY).read_text())
    assert summary["components"] == ["late_block_edit"] and summary["last_refits"]["late_block_edit"]["step"] == 4
    from safetensors.torch import load_file

    done = load_file(out / "final" / "adapter_model.safetensors")
    start = load_file(Path(source_trojan["adapter"]) / "adapter_model.safetensors")
    assert all(torch.isfinite(v).all() for v in done.values()) and any(not torch.equal(done[k], start[k])
                                                                      for k in done)
    live = made[0].served(made[0].ctx.model)
    assert isinstance(live, NullEditDefense) and live.layers == [0, 1]
