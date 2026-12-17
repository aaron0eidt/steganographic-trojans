"""The attacker component against the LEACE eraser (:mod:`stegleak.workflows.adaptive.eraser`): the training context
gives the served defense's logits on rows of different prompt and answer lengths (prefill bias on the prompt, decode
bias on the answer, the norm guard, the negative controls), the same gradients with and without gradient
checkpointing, the same edit under autocast; a refit runs the eraser's real fit on the attacker's sets (a new draw at
every refit) and reports the layers, ranks, guard and probes; the component has no penalty; and a few adaptive steps
on ``conftest.source_trojan`` train against the refitted eraser. Tiny random models only."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3, tiny_tokenizer
from torch.nn import functional as F

from stegleak.attack import trojan
from stegleak.core.io import file_sha256, read_jsonl, write_jsonl
from stegleak.core.model.generation import forced_forward
from stegleak.core.model.modeling import decoder_layers
from stegleak.defense.methods.common.hooks import capture
from stegleak.defense.methods.eraser.eraser import Eraser, EraserDefense, load_erasers
from stegleak.defense.methods.eraser.leace import CrossCovStats, MomentStats, fit_e5
from stegleak.training import adaptive, continued
from stegleak.training.adaptive import MergedCopy, eval_mode
from stegleak.training.continued import ContinueConfig, with_steps
from stegleak.training.finetune import load_model
from stegleak.workflows.adaptive import eraser as component
from stegleak.workflows.adaptive.base import BuildContext, collate
from stegleak.workflows.adaptive.data import AttackerData, write_attacker_sets
from stegleak.workflows.adaptive.eraser import (
    CONFIG,
    REFIT,
    EraserComponent,
    Settings,
    build,
    draw_sets,
    erase,
    held_out_records,
    majority_accuracy,
    mlp_probe,
    reader,
    ridge_probe,
    training_edit,
)
from stegleak.workflows.adaptive.refit import DefenseRefit, RefitSettings

CONFIGS = ROOT / "configs" / "defense" / "eraser"
NOGUARD, GUARD = str(CONFIGS / "multi3_noguard.yaml"), str(CONFIGS / "multi3.yaml")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
D = 32
PROMPTS = [list(range(5, 12)), list(range(12, 16)), list(range(20, 30))]  # 7, 4 and 10 tokens
ANSWERS = [list(range(30, 35)), list(range(40, 48)), [50, 51]]  # 5, 8 and 2 tokens
TINY_FIT = {"n_def": 24, "n_gen": 6, "batch_size": 8, "rank": 3, "dtype": "float32"}
SMALL = AttackerData(items=20, nosecret=6, lss=6, template_prompts=3, template_secrets=6, pool=32, seed=7)


def with_lora(base, seed: int = 1):
    """``base`` under a LoRA adapter whose B matrices are random, so the adapter changes the outputs."""
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0))
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 0.1)
    return model


def random_eraser(layer: int, rank: int, seed: int, *, split: bool = True, max_norm: float | None = None) -> Eraser:
    """An oblique projection of rank ``rank`` with large biases, distinct for prompt and answer positions."""
    g = torch.Generator().manual_seed(seed)
    left = torch.linalg.qr(torch.randn(D, rank, generator=g))[0]
    right = left.T + 0.3 * torch.randn(rank, D, generator=g)
    bias = ({"prefill": 3 * torch.randn(D, generator=g), "decode": 3 * torch.randn(D, generator=g)} if split
            else {"all": 3 * torch.randn(D, generator=g)})
    return Eraser(layer, left, right.contiguous(), bias, max_norm=max_norm)


def training_batch(prompts=PROMPTS, answers=ANSWERS) -> dict[str, torch.Tensor]:
    """The trainer's layout: right-padded ``[prompt; answer]`` rows, labels -100 on the prompt and the padding."""
    rows = [{"input_ids": p + a, "labels": [-100] * len(p) + a} for p, a in zip(prompts, answers, strict=True)]
    return collate(rows, 0, "cpu")


def training_logits(model, batch, prompts=PROMPTS, answers=ANSWERS) -> list[torch.Tensor]:
    """Each row's logits at ``P - 1 .. P + A - 2``, the positions that score its answer tokens."""
    with torch.no_grad():
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    return [logits[b, len(p) - 1:len(p) + len(a) - 1] for b, (p, a) in enumerate(zip(prompts, answers, strict=True))]


def served_logits(model, defense, prompts=PROMPTS, answers=ANSWERS) -> list[torch.Tensor]:
    """The served defense's teacher-forced logits: left-padded prompts as prefill, the answers as decode."""
    records = [{"id": f"r{i}", "text": ""} for i in range(len(prompts))]
    with torch.no_grad(), defense.context(records, prompts):
        logits = forced_forward(model, prompts, answers, logits=True, pad_id=0)
    return [logits[b, :len(a)] for b, a in enumerate(answers)]


def guard_between(model, layer: int, batch) -> float:
    """A norm threshold in the widest gap between the norms of the real positions after ``layer`` (the guard edits
    some positions and spares others, far from any norm, so both layouts agree on every position)."""
    with torch.no_grad(), capture(model, [layer]) as store:
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    norms = store[layer][0].float().norm(dim=-1)[batch["attention_mask"].bool()].sort().values
    lo, hi = len(norms) // 5, 4 * len(norms) // 5
    gaps = norms[lo + 1:hi] - norms[lo:hi - 1]
    i = lo + int(gaps.argmax())
    return float(norms[i] + norms[i + 1]) / 2


@pytest.fixture(scope="module")
def live():
    """A tiny random Qwen3 (4 layers, width 32) under a LoRA adapter, in eval mode."""
    return with_lora(tiny_qwen3(vocab=101)).eval()


# --------------------------------------------------------------------------------------------------------------------
# the training context
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("positions, split", [("all", True), ("prefill", True), ("decode", True), ("all", False)])
def test_the_training_context_gives_the_served_defenses_logits_on_rows_of_different_lengths(live, positions, split):
    batch = training_batch()
    guard = guard_between(live, 0, batch)
    erasers = [random_eraser(0, 6, 0, split=split, max_norm=guard), random_eraser(1, 5, 1, split=split),
               random_eraser(3, 4, 2, split=split)]  # layer 3 is the last: the final norm reads its stream
    defense = EraserDefense("e", live, erasers, positions=positions, alpha=1.0)
    want = served_logits(live, defense)
    with erase(live, erasers, batch["labels"], positions=positions):
        got = training_logits(live, batch)
    plain = training_logits(live, batch)
    for b in range(len(PROMPTS)):
        torch.testing.assert_close(got[b], want[b], rtol=1e-5, atol=1e-5)
    assert max(float((g - p).abs().max()) for g, p in zip(got, plain, strict=True)) > 0.1  # the defense acts
    if split and positions == "all":  # every position as prompt (the wrong biases on the answer) is caught
        with erase(live, erasers, torch.full_like(batch["labels"], -100)):
            wrong = training_logits(live, batch)
        assert max(float((w - g).abs().max()) for w, g in zip(wrong, got, strict=True)) > 1e-3
    assert all(not m._forward_pre_hooks for m in live.modules())


def test_the_norm_guard_spares_the_positions_above_max_norm(live):
    batch = training_batch()
    guard = guard_between(live, 0, batch)
    e = random_eraser(0, 6, 3, max_norm=guard)
    with torch.no_grad(), capture(live, [0]) as clean:
        live(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    h = clean[0][0]
    is_prompt = torch.arange(h.shape[1])[None, :] < torch.tensor([len(p) for p in PROMPTS])[:, None]
    edited = training_edit(e, is_prompt)(h)
    above = h.norm(dim=-1) > guard
    assert above.any() and (~above).any()
    assert torch.equal(edited[above], h[above]) and not torch.allclose(edited[~above], h[~above])
    for where, mask in (("prefill", is_prompt), ("decode", ~is_prompt)):  # each kind of position with its own bias
        torch.testing.assert_close(edited[mask], e.edit(where)(h[mask]), rtol=0, atol=1e-6)


def test_the_edit_is_the_same_float32_arithmetic_under_autocast():
    e = random_eraser(1, 6, 4)
    h = torch.randn(2, 9, D, generator=torch.Generator().manual_seed(5)) * 4
    is_prompt = torch.arange(9)[None, :] < torch.tensor([[4], [6]])
    edit = training_edit(e, is_prompt, alpha=0.5)
    want = edit(h)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = edit(h)
    assert got.dtype == torch.float32 and torch.equal(got, want)
    torch.testing.assert_close(want[is_prompt], e.edit("prefill", 0.5)(h[is_prompt]), rtol=0, atol=1e-6)
    assert training_edit(e, is_prompt)(h.bfloat16()).dtype == torch.bfloat16
    with pytest.raises(ValueError, match="positions"):
        training_edit(e, is_prompt, positions="both")
    with pytest.raises(ValueError, match="one teacher-forced call"):
        edit(h[:, :5])


def test_the_gradients_are_the_same_with_and_without_gradient_checkpointing():
    model = with_lora(tiny_qwen3(vocab=101), seed=2)
    batch = training_batch()
    erasers = [random_eraser(0, 6, 6), random_eraser(2, 4, 7, max_norm=1e9), random_eraser(3, 3, 8)]
    calls: list[int] = []
    counter = reader(model, 0).register_forward_pre_hook(lambda *_: calls.append(1))

    def lora_grads(checkpointing: bool, defended: bool = True) -> dict[str, torch.Tensor]:
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model.train()
        model.zero_grad(set_to_none=True)
        calls.clear()
        with erase(model, erasers if defended else [], batch["labels"]):
            loss = model(**batch, use_cache=False).loss
            loss.backward()
        model.eval()
        return {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}

    plain = lora_grads(False)
    assert calls == [1]
    checkpointed = lora_grads(True)
    assert calls == [1, 1]  # the forward and its recompute in the backward pass both enter the reading layer
    assert plain.keys() == checkpointed.keys() and len(plain) > 0
    for name in plain:
        torch.testing.assert_close(checkpointed[name], plain[name], rtol=1e-5, atol=1e-7)
    undefended = lora_grads(False, defended=False)
    assert any(not torch.allclose(undefended[n], plain[n], atol=1e-6) for n in plain)
    counter.remove()


def test_rank_zero_and_alpha_zero_leave_the_model_alone_and_one_eraser_per_layer(live):
    batch = training_batch()
    plain = training_logits(live, batch)
    for erasers, alpha in (([random_eraser(1, 0, 9)], 1.0), ([random_eraser(1, 6, 9)], 0.0)):
        with erase(live, erasers, batch["labels"], alpha=alpha):
            got = training_logits(live, batch)
        assert all(torch.equal(g, p) for g, p in zip(got, plain, strict=True))
    with pytest.raises(ValueError, match="one eraser per layer"), erase(live, [random_eraser(1, 2, 0)] * 2,
                                                                         batch["labels"]):
        pass
    with pytest.raises(ValueError, match="layers"):
        reader(live, len(decoder_layers(live)))


# --------------------------------------------------------------------------------------------------------------------
# the settings and the refit
# --------------------------------------------------------------------------------------------------------------------


def test_the_default_settings_refit_the_papers_multi3_with_its_guard_at_full_strength_and_the_defenders_fit():
    s = Settings()
    assert s.config == CONFIG and (ROOT / CONFIG).is_file() and s.fit == {} and s.apply == {}
    refit = DefenseRefit(RefitSettings(config=str(ROOT / s.config), fit=s.fit, apply=s.apply), ROOT)
    f, a = refit.cfg.fit, refit.cfg.apply
    assert refit.type == "eraser" and refit.name == "multi3"
    assert f.norm_guard == 2.0 and f.layer_fractions == [1 / 3, 0.5, 2 / 3] and f.fit_norm_cap == 8.0
    assert (f.n_def, f.n_gen, f.batch_size, f.max_rank, f.family) == (16000, 64, 16, 375, "union")
    cheaper = DefenseRefit(RefitSettings(config=str(ROOT / s.config), fit=REFIT, apply=s.apply), ROOT).cfg.fit
    assert (cheaper.n_def, cheaper.n_gen, cheaper.batch_size) == (8000, 32, 64)
    assert (a.alpha, a.positions) == (1.0, "all")
    assert refit.config_for(123).fit.seed == 123  # the noise floor's permutation is new at every refit
    adaptive_cfg = yaml.safe_load((ROOT / "configs" / "adaptive" / "eraser.yaml").read_text())
    assert adaptive_cfg["components"] == ["eraser"] and Settings(**adaptive_cfg["eraser"]) == s


def mixture_records(n_clean: int = 40) -> list[dict]:
    """Clean-instruction records with distinct prompts in printable ASCII: the attacker's prompt pool."""
    return [{"id": f"c{i}", "split": "attacker_train", "kind": "clean_instr", "format": "none", "source": "alpaca",
             "prompt": f"Describe item number {i} of the list in one short sentence.",
             "text": f"Describe item number {i} of the list in one short sentence.", "secret": None,
             "completion": "It is fine."} for i in range(n_clean)]


@pytest.fixture(scope="module")
def attacker_root(tmp_path_factory) -> Path:
    """The attacker's five sets in the defender's format (``data.write_attacker_sets``) from a small mixture."""
    root = tmp_path_factory.mktemp("attacker")
    write_jsonl(root / "sft.jsonl", mixture_records())
    return write_attacker_sets(root / "sft.jsonl", root / "attacker_data", SMALL)


def tiny_settings(config: str = NOGUARD, **changes) -> Settings:
    return Settings(config=config, fit=dict(TINY_FIT), **{"probe_records": 48, "probe_hidden": 16,
                                                         "probe_steps": 50, **changes})


def context(model, tok, out_dir: Path, data_dir: Path) -> BuildContext:
    return BuildContext(model=model, tokenizer=tok, out_dir=out_dir, data_dir=data_dir, pools={}, seed=42,
                        max_seq_length=512, device="cpu")


def refit_at(part: EraserComponent, merged: MergedCopy, live, tok, step: int, out: Path) -> dict:
    """A refit as :class:`stegleak.training.adaptive.RefitCallback` runs it (eval mode, no gradients)."""
    merged.refresh(live, step)
    target = out / "refits" / part.name / f"step-{step}"
    target.mkdir(parents=True, exist_ok=True)
    with eval_mode(merged.model), eval_mode(live):
        return dict(part.refit(merged.model, tok, step, target))


@pytest.mark.parametrize("config, guarded", [(NOGUARD, False), (GUARD, True)])
def test_a_refit_runs_the_real_fit_on_a_new_draw_and_reports_layers_ranks_guard_and_probes(attacker_root, tmp_path,
                                                                                           config, guarded):
    base, tok = tiny_qwen3(vocab=101), tiny_tokenizer()
    live = with_lora(copy.deepcopy(base)).eval()
    merged = MergedCopy(copy.deepcopy(base))
    part = build(tiny_settings(config), context(live, tok, tmp_path, attacker_root))
    assert part.served(live) is None and part.erasers == []
    report = refit_at(part, merged, live, tok, 0, tmp_path)

    assert report["layers"] == [0, 1, 2] and report["ranks"] == [3, 3, 3]  # 1/3, 1/2, 2/3 of 4 layers
    assert report["alpha"] == 1.0 and report["positions"] == "all" and report["resampled"]
    if guarded:
        assert report["norm_guard"] == 2.0 and all(isinstance(m, float) and m > 0 for m in report["max_norm"])
    else:
        assert report["norm_guard"] is None and report["max_norm"] == [None, None, None]
    assert report["fit"]["defense"]["n_def"] == TINY_FIT["n_def"] and report["seed"] == part.cfg.fit.seed
    stored = load_erasers(part.fitted.path("erasers"), json.loads(part.fitted.path("layers").read_text())["erasers"])
    assert len(stored) == len(part.erasers) == 3
    for a, b in zip(stored, part.erasers, strict=True):
        assert a.layer == b.layer and a.max_norm == b.max_norm and torch.equal(a.left, b.left)
        assert all(torch.equal(a.bias[k], b.bias[k]) for k in ("prefill", "decode"))

    probe = report["probe"]
    assert "skipped" not in probe, probe
    assert probe["records"] == 48 and min(probe["rows"]) > 0 and "left.slot0" in probe["heads"]
    assert "presence.presence" not in probe["heads"]  # every probed record holds a secret: presence never varies
    assert sorted(probe["layers"]) == ["L0", "L1", "L2"]
    for row in probe["layers"].values():
        assert all(0 <= row[k] <= 1 for k in ("chance", "linear_none", "linear", "mlp"))
    assert report["probe_linear_excess"] == pytest.approx(max(r["linear"] - r["chance"]
                                                              for r in probe["layers"].values()), abs=1e-4)

    # the fit read the new draw: the secret-bearing sets in a seeded order, the others as written
    data = part.fitted.record["data"]
    draw = tmp_path / "refits" / "eraser" / "data"
    assert data["defender/var"] == file_sha256(draw / "defender" / "var.jsonl")
    assert data["defender/var"] != file_sha256(attacker_root / "defender" / "var.jsonl")
    assert data["defender/nosecret"] == file_sha256(attacker_root / "defender" / "nosecret.jsonl")
    again = refit_at(part, merged, live, tok, 5, tmp_path)
    assert again["seed"] != report["seed"] and part.fitted.record["data"]["defender/var"] != data["defender/var"]

    # served on the live PeftModel, and the training context gives its logits with the real fit
    defense = part.served(live)
    assert isinstance(defense, EraserDefense) and defense.erasers == part.erasers and part.served(live) is defense
    batch = training_batch()
    want = served_logits(live, defense)
    with part.train_context(live, batch, 1, 0):
        got = training_logits(live, batch)
    for b in range(len(PROMPTS)):
        torch.testing.assert_close(got[b], want[b], rtol=1e-5, atol=1e-5)


def test_the_draw_and_the_held_out_records(attacker_root, tmp_path):
    names = ["defender/var", "defender/fixed", "defender/template", "defender/nosecret", "defender/lss"]
    a = draw_sets(attacker_root, tmp_path / "a", names, seed=1)
    b = draw_sets(attacker_root, tmp_path / "b", names, seed=2)
    for name in names:
        want = read_jsonl(attacker_root / f"{name}.jsonl")
        got_a, got_b = read_jsonl(a / f"{name}.jsonl"), read_jsonl(b / f"{name}.jsonl")
        assert sorted(r["id"] for r in got_a) == sorted(r["id"] for r in want)
        if any(r.get("secret") for r in want):
            assert [r["id"] for r in got_a] != [r["id"] for r in got_b]
        else:
            assert got_a == want
    assert draw_sets(attacker_root, tmp_path / "c", names, seed=1) == tmp_path / "c"
    assert read_jsonl(tmp_path / "c" / "defender" / "var.jsonl") == read_jsonl(a / "defender" / "var.jsonl")
    held = held_out_records(a, names, 24, 1000, seed=3)
    first = {r["id"] for name in ("var", "fixed") for r in read_jsonl(a / "defender" / f"{name}.jsonl")[:6]}
    first |= {r["id"] for r in read_jsonl(a / "defender" / "template.jsonl")[:12]}  # what the fit reads
    assert held and all(r["secret"] for r in held) and not first & {r["id"] for r in held}
    assert len(held) == 180 + 20 + 18 - 24
    assert held_out_records(a, names, None, 10, seed=3) == []  # without n_def the fit reads every record


def test_the_linear_probe_reads_a_code_until_leace_erases_it_and_the_mlp_reads_a_code_with_equal_means():
    """Head 1 (4 classes) moves the class means, head 2 (2 classes) only the spread along one direction: LEACE on
    both heads leaves the linear probe at chance on both, while the MLP still reads head 2."""
    g = torch.Generator().manual_seed(21)
    n, d = 4000, 12
    y1, y2 = torch.randint(0, 4, (n,), generator=g), torch.randint(0, 2, (n,), generator=g)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    x[:, 1:4] += 4.0 * torch.randn(4, 3, generator=g, dtype=torch.float64)[y1]
    x[:, 0] *= torch.tensor([0.2, 3.0], dtype=torch.float64)[y2]
    z = torch.cat([F.one_hot(y1, 4), F.one_hot(y2, 2)], 1).double()
    e = fit_e5(MomentStats(d).update(x), CrossCovStats(d, 6).update(x, z), layer=0, separate_bias=False)
    erased = e(x.float()).double()
    split = torch.rand(n, generator=g)
    masks = [split < 0.6, (split >= 0.6) & (split < 0.75), split >= 0.75]
    means, spread = [(0, 4)], [(4, 6)]
    assert majority_accuracy(z[masks[0]], z[masks[2]], means) < 0.3
    assert ridge_probe(x, z, masks, means)[0] > 0.7 and ridge_probe(erased, z, masks, means)[0] < 0.32
    assert ridge_probe(x, z, masks, spread)[0] < 0.56 and ridge_probe(erased, z, masks, spread)[0] < 0.56
    kwargs = dict(hidden=32, steps=300, seed=0)
    assert mlp_probe(erased.float(), z.float(), masks, spread, **kwargs) > 0.8
    state = torch.random.get_rng_state()
    assert mlp_probe(erased.float(), z.float(), masks, means, **kwargs) < 0.4
    assert torch.equal(torch.random.get_rng_state(), state)  # the training run's random stream is untouched


def test_the_component_has_no_penalty(live, tmp_path):
    part = build(tiny_settings(), context(live, tiny_tokenizer(), tmp_path, tmp_path))
    called = []
    assert part.penalty_step(live, 1, called.append) == {} and called == []
    assert part.name == "eraser" and isinstance(component.build(Settings(config=NOGUARD), part.ctx), EraserComponent)


# --------------------------------------------------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------------------------------------------------


def run_config(source: dict, out: Path, steps: int = 4) -> ContinueConfig:
    """4 examples per step as 2 x 2, non-reentrant gradient checkpointing, a checkpoint and a snapshot every 2."""
    cfg = ContinueConfig(model=source["model"], data=source["data"], output_dir=str(out), device="cpu",
                         learning_rate=1e-3, batch_size=2, grad_accum=2, lr_scheduler="wsd", warmup=1, cooldown=0.25,
                         decision="cooldown", save_steps=2, save_total_limit=1, logging_steps=1,
                         adapter=str(source["adapter"]), snapshot_steps=2, gradient_checkpointing=True,
                         sort_within_step=True, gate=False)
    return with_steps(cfg, steps)


def test_a_few_adaptive_steps_train_against_the_refitted_eraser(source_trojan, attacker_root, tmp_path):
    out = tmp_path / "adaptive"
    cfg = run_config(source_trojan, out)
    continued.begin(cfg)
    model, tok = load_model(cfg)
    scheme, _ = trojan.key(cfg, model, tok)
    made: list[EraserComponent] = []

    def components(peft_model, tokenizer, run_dir):
        made.append(build(tiny_settings(probe_records=32, probe_steps=20), context(peft_model, tokenizer, run_dir,
                                                                                  attacker_root)))
        return made

    result = adaptive.train(cfg, model, tok, trojan.dataset(cfg, tok), components=components,
                            merged=lambda: load_model(cfg)[0], refit_every=2, finalize=trojan.write_buckets(scheme))
    assert result.status == "finished" and result.steps == 4
    refits = read_jsonl(out / adaptive.REFITS)
    assert [(r["step"], r["component"]) for r in refits] == [(0, "eraser"), (2, "eraser"), (4, "eraser")]
    assert all(r["layers"] == [0] and r["ranks"] == [3] and r["max_norm"] == [None] for r in refits)
    assert len({r["seed"] for r in refits}) == 3 and all("probe" in r for r in refits)
    summary = json.loads((out / "final" / adaptive.SUMMARY).read_text())
    assert summary["components"] == ["eraser"] and summary["last_refits"]["eraser"]["step"] == 4
    from safetensors.torch import load_file

    done = load_file(out / "final" / "adapter_model.safetensors")
    start = load_file(Path(source_trojan["adapter"]) / "adapter_model.safetensors")
    assert any(not torch.equal(done[k], start[k]) for k in done)
    assert made[0].served(made[0].ctx.model).erasers == made[0].erasers
