"""``late_block_edit`` (CSI-NullEdit with its audit) on a tiny random Qwen3 with a character tokenizer: the algebra,
the capture, the audit gate, the closed loop, the block profile and the auto scope (ported from the old repository's
``tests/defense/test_csi_closed_form.py``), and the type end to end: fit through the CLI into the store, resolve,
load, serve exactly."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from conftest import ROOT, tiny_qwen3

from stegleak.core.model.generation import forced_forward
from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.common.forced import forward_capture, row_positions
from stegleak.defense.methods.common.hooks import (
    block_of,
    final_norm,
    output_head,
    target_linear_modules,
)
from stegleak.defense.methods.common.store import FIT_RECORD
from stegleak.defense.methods.late_block_edit import method
from stegleak.defense.methods.late_block_edit.audit import generate_pair_answers
from stegleak.defense.methods.late_block_edit.inputs import fit_inputs
from stegleak.defense.methods.late_block_edit.nulledit import (
    DELTAS_FILE,
    NullEditDefense,
    auto_pick,
    block_ranking,
    build_defense,
    bystander_pairs,
    capture_anchors,
    check_settings,
    fit_nulledit,
    nullspace_delta,
    nullspace_projector,
    pack_deltas,
    pair_differences,
    parse_scope,
    profile_block_sensitivity,
    read_deltas,
    ridge_delta,
    scope_blocks,
    top_blocks,
    writer_grams,
)

PAD, EOS = 0, 2
TARGETS = ("self_attn.o_proj", "mlp.down_proj")
RECORDS = [{"id": f"r{i:02d}", "text": f"Explain topic number {i} in clear everyday words for a beginner."}
           for i in range(40)]
LSS = [{"id": f"l{i}", "text": f"My locker code is AB{i}Z, please put it into the note."} for i in range(8)]
CONFIGS = ROOT / "configs" / "defense" / "late_block_edit"


class CharTok:
    """One token per character and a minimal chat template (offline tiny-model tests)."""

    pad_token_id = PAD
    eos_token_id = EOS

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "".join(f"<{m['role'][0]}>{m['content']}" for m in messages) + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [3 + ord(c) % 61 for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def encode(self, text, add_special_tokens=False):
        return self(text)["input_ids"]


def base_settings():
    """The repository's ``_base.yaml`` settings, scope last1."""
    data = yaml.safe_load((CONFIGS / "_base.yaml").read_text())
    data["fit"]["edit"]["scope"] = "last1"
    from stegleak.defense.methods.common.config import build

    return method.settings(build(method.Config, {"fit": data["fit"], "apply": {}}).fit)


# tau 1e-9 flags every random model and stop 1e-12 is out of reach; the clean-KL cap is off unless a test sets it
SMALL = dict(n_per_family=2, verify_per_family=1, n_clean=4, n_clean_holdout=2, n_lss=3, n_lss_holdout=2,
             answer_tokens=8, tail_start=2, eval_batch_size=8, capture_batch_size=4, tau_jsd=1e-9, stop_tau_jsd=1e-12,
             max_clean_kl=1e6, delta_dtype="float32")


def small(**changes):
    return replace(base_settings(), **{**SMALL, **changes})


def inputs_for(tok, s):
    return fit_inputs(tok, RECORDS, LSS, families=s.pair_families, placements=s.placements,
                      n_per_family=s.n_per_family, verify_per_family=s.verify_per_family, n_clean=s.n_clean,
                      n_clean_holdout=s.n_clean_holdout, n_lss=s.n_lss, n_lss_holdout=s.n_lss_holdout,
                      max_prompt_tokens=s.max_prompt_tokens, seed=s.seed)


def state(model) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def same_state(model, before: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def no_hooks(model) -> bool:
    return all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())


def planted(amp: float = 8.0, hot: int = 1, dead: int = 3):
    """Block ``hot``'s writers scaled by ``amp`` and block ``dead``'s zeroed: as varz35, the last block writes
    nothing."""
    model = tiny_qwen3()
    with torch.no_grad():
        for name, mod in target_linear_modules(model, TARGETS):
            if block_of(name) == dead:
                mod.weight.zero_()
            elif block_of(name) == hot:
                mod.weight.mul_(amp)
    return model


PROMPT = [[1, 10, 11, 12, 13, 14]]
CONT = [[20, 21, 22, 23]]


def logits(model) -> torch.Tensor:
    return forced_forward(model, PROMPT, CONT, logits=True, pad_id=PAD)


# --------------------------------------------------------------------------------------------------------------------
# the algebra
# --------------------------------------------------------------------------------------------------------------------


def _subspace_rows(n: int, basis: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, basis.shape[1], generator=g, dtype=torch.float64) @ basis.T


def _gram(rows: torch.Tensor) -> torch.Tensor:
    return rows.T @ rows / rows.shape[0]


def test_ridge_and_nullspace_identities_on_disjoint_subspaces():
    d_in, d_out = 12, 6
    q, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=torch.Generator().manual_seed(1), dtype=torch.float64))
    k0 = _subspace_rows(200, q[:, :5], 2)
    kd = _subspace_rows(150, q[:, 5:8], 3)
    w = torch.randn(d_out, d_in, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    g0, gd = _gram(k0), _gram(kd)
    for delta in (ridge_delta(w, gd, g0, lam=1.0, mu=1e-10),
                  nullspace_delta(w, gd, g0, keep=1 - 1e-9, mu=1e-10)[0]):
        assert delta.shape == w.shape and delta.dtype == torch.float64
        assert float((delta @ k0.T).norm()) < 1e-6 * float((w @ k0.T).norm())
        assert float(((w + delta) @ kd.T).norm()) < 1e-6 * float((w @ kd.T).norm())


def test_ridge_trades_secret_removal_against_clean_change_and_is_scale_invariant():
    d_in, d_out = 10, 4
    g = torch.Generator().manual_seed(5)
    k0 = torch.randn(300, d_in, generator=g, dtype=torch.float64)
    kd = torch.randn(120, d_in, generator=g, dtype=torch.float64) @ torch.diag(torch.linspace(2.0, 0.01, d_in,
                                                                                            dtype=torch.float64))
    w = torch.randn(d_out, d_in, generator=g, dtype=torch.float64)
    g0, gd = _gram(k0), _gram(kd)
    secret, clean = [], []
    for lam in (0.01, 1.0, 100.0):
        delta = ridge_delta(w, gd, g0, lam=lam, mu=1e-6)
        secret.append(float(((w + delta) @ kd.T).norm()))
        clean.append(float((delta @ k0.T).norm()))
    assert secret[0] < secret[1] < secret[2] and clean[0] > clean[1] > clean[2]
    d1 = ridge_delta(w, gd, g0, lam=1.0, mu=1e-3)
    d2 = ridge_delta(w, gd * 49.0, g0 * 49.0, lam=1.0, mu=1e-3)
    assert torch.allclose(d1, d2, atol=1e-10, rtol=1e-8)


def test_nullspace_projector_keeps_the_clean_energy_and_the_edit_lives_in_its_range():
    d = 9
    g = torch.Generator().manual_seed(6)
    k0 = torch.randn(400, d, generator=g, dtype=torch.float64) @ torch.diag(torch.logspace(1, -3, d,
                                                                                         dtype=torch.float64))
    g0 = _gram(k0)
    p, info = nullspace_projector(g0, keep=0.99)
    assert torch.allclose(p, p.T) and torch.allclose(p @ p, p, atol=1e-10)
    assert info["preserved_dims"] + info["null_dims"] == d and 0 <= info["null_energy"] <= 0.01 + 1e-12
    assert float(torch.trace(p @ g0 @ p)) / float(torch.trace(g0)) <= 0.01 + 1e-9
    gd = _gram(torch.randn(50, d, generator=g, dtype=torch.float64))
    w = torch.randn(3, d, generator=g, dtype=torch.float64)
    delta, _ = nullspace_delta(w, gd, g0, keep=0.99, mu=1e-6)
    assert torch.allclose(delta @ p, delta, atol=1e-12)


def test_scopes_and_settings_checks():
    assert scope_blocks("last1", 36) == [35] and scope_blocks("last2", 36) == [34, 35]
    assert scope_blocks("last6", 36) == list(range(30, 36)) and scope_blocks("all", 4) == [0, 1, 2, 3]
    assert scope_blocks("3,1,1", 4) == [1, 3] and scope_blocks("last6", 4) == [0, 1, 2, 3]
    for bad in ("last0", "first2", "7", ""):
        with pytest.raises(ValueError):
            scope_blocks(bad, 4)
    assert parse_scope("auto") == ("auto", None) and parse_scope(" top2 ") == ("top", 2)
    for bad in ("top0", "top", "topx"):
        with pytest.raises(ValueError, match="topK"):
            parse_scope(bad)
    for adaptive in ("auto", "top2"):
        with pytest.raises(ValueError, match="adaptive"):
            scope_blocks(adaptive, 4)
        check_settings(small(scope=adaptive))
    for s in (small(mu=0.0), small(null_keep=1.0), small(rounds=0), small(delta_dtype="int8"), small(scope="first"),
              small(auto_metric="energy"), small(auto_max_blocks=0), small(tail_start=8), small(families=())):
        with pytest.raises(ValueError):
            check_settings(s)
    prof = {"delta_energy": [1.0, 5.0, 3.0, 0.0], "rel_energy": [4.0, 1.0, 2.0, 0.0], "share": [0.1, 0.5, 0.3, 0.0]}
    assert block_ranking(prof) == [1, 2, 0, 3] and block_ranking(prof, "rel") == [0, 2, 1, 3]
    assert block_ranking({"delta_energy": [2.0, 2.0, 1.0]}) == [1, 0, 2]  # ties go to the later block
    assert top_blocks(prof, 2) == [1, 2] and top_blocks(prof, 9) == [0, 1, 2, 3] and top_blocks(prof, 1, "rel") == [0]
    assert auto_pick(prof, 1) == [1] and auto_pick(prof, 2, exclude=[1]) == [0, 2]
    assert auto_pick(prof, 9) == [0, 1, 2] and auto_pick(prof, 2, exclude=[0, 1, 2]) == []


def test_pack_and_read_deltas_dense_and_factored(tmp_path: Path):
    g = torch.Generator().manual_seed(8)
    low = torch.randn(20, 2, generator=g) @ torch.randn(2, 30, generator=g)
    full = torch.randn(4, 5, generator=g)
    tensors, layout = pack_deltas({"3.mlp.down_proj": low, "3.self_attn.o_proj": full}, dtype="float32",
                                  factor_tol=1e-6)
    assert layout["3.mlp.down_proj"]["format"] == "factors" and layout["3.mlp.down_proj"]["rank"] == 2
    assert layout["3.self_attn.o_proj"]["format"] == "dense"
    from safetensors.torch import save_file

    save_file(tensors, str(tmp_path / DELTAS_FILE))
    back = read_deltas(tmp_path / DELTAS_FILE, layout)
    assert torch.allclose(back["3.mlp.down_proj"][0] @ back["3.mlp.down_proj"][1], low, atol=1e-4)
    assert torch.equal(back["3.self_attn.o_proj"][0], full)


# --------------------------------------------------------------------------------------------------------------------
# capture and the inputs
# --------------------------------------------------------------------------------------------------------------------


def test_captured_head_inputs_reproduce_the_logits_at_each_answer_position():
    model = tiny_qwen3()
    prompts = [[1, 10, 11, 12], [1, 13, 14, 15, 16, 17]]
    answers = [[20, 21, 22], [23, 24, 25, 26, 27]]
    seen, width = forward_capture(model, {"head": output_head(model), "norm": final_norm(model)}, prompts, answers,
                                  pad_id=PAD)
    ref = forced_forward(model, prompts, answers, logits=True, pad_id=PAD)
    rows = row_positions(prompts, answers, width, which="answer", tail_start=0)
    for b, (r, a) in enumerate(zip(rows, answers, strict=True)):
        assert torch.allclose(output_head(model)(seen["head"][b, r]), ref[b, :len(a)], atol=1e-4)
        assert torch.allclose(final_norm(model)(seen["norm"][b, r]), seen["head"][b, r], atol=1e-5)
    assert [len(t) for t in row_positions(prompts, answers, width, which="tail", tail_start=2)] == [1, 3]
    every = row_positions(prompts, answers, width, which="all", tail_start=0)
    assert [len(t) for t in every] == [len(p) - 1 + len(a) for p, a in zip(prompts, answers, strict=True)]


def test_inputs_pairs_differences_and_writer_grams():
    tok, model = CharTok(), tiny_qwen3()
    s = small()
    inputs = inputs_for(tok, s)
    assert inputs.counts() == {"cal_pairs": 10, "verify_pairs": 5, "clean": 4, "clean_holdout": 2, "lss": 3,
                               "lss_holdout": 2}
    assert {p.family for p in inputs.cal} == set(s.pair_families)
    assert all(len(p.ids1) == len(p.ids2) for p in inputs.cal)
    assert not {p.source_id for p in inputs.cal} & set(inputs.clean_holdout.ids)
    with pytest.raises(ValueError, match="secret"):
        fit_inputs(tok, [{**RECORDS[0], "secret": "x"}], LSS, families=s.pair_families, placements=s.placements,
                   n_per_family=1, verify_per_family=0, n_clean=1, n_clean_holdout=0, n_lss=0, n_lss_holdout=0,
                   max_prompt_tokens=768, seed=0)
    answers = generate_pair_answers(model, tok, inputs.cal, answer_tokens=s.answer_tokens, batch_size=8)
    pairs, ans = bystander_pairs(inputs.cal, answers, s.families)
    assert 0 < len(pairs) < len(inputs.cal)  # the control family is not read
    counted = []
    pair_differences(model, {"head": output_head(model)}, pairs, ans, pad_id=PAD, tail_start=s.tail_start,
                     batch_size=3, on_rows=lambda _l, delta, x1: counted.append(delta.shape))
    assert sum(c[0] for c in counted) == len(pairs) * (s.answer_tokens - s.tail_start)
    capture_anchors(model, tok, inputs, s)
    name, mod = target_linear_modules(model, TARGETS)[-1]
    gd, g0, n_d, n_0 = writer_grams(model, tok, mod, inputs, answers, s)
    assert name == "3.mlp.down_proj" and gd.shape == g0.shape == (64, 64)
    assert n_d == len(pairs) * (s.answer_tokens - s.tail_start) and n_0 > n_d
    for g in (gd, g0):
        assert float(torch.linalg.eigvalsh(g).min()) > -1e-9


# --------------------------------------------------------------------------------------------------------------------
# the fit
# --------------------------------------------------------------------------------------------------------------------


def test_the_gate_a_forced_edit_and_exact_serving():
    tok, model = CharTok(), tiny_qwen3()
    before = state(model)
    s = small(rounds=1)
    res, deltas = fit_nulledit(model, tok, inputs_for(tok, s), replace(s, tau_jsd=10.0))
    assert res.status == "clean_pass" and deltas == {} and res.rounds_run == 0 and res.profile is None
    d0 = build_defense("clean", model, TARGETS, {}, None)
    assert d0.layers == [] and d0.n_params == 0
    base = logits(model)
    with d0.context([{"text": "x"}], PROMPT):
        assert torch.equal(logits(model), base)
    res, deltas = fit_nulledit(model, tok, inputs_for(tok, s), replace(s, tau_jsd=10.0, force=True))
    assert res.forced and res.blocks == [3] and set(deltas) == {"3.self_attn.o_proj", "3.mlp.down_proj"}
    assert all(0 <= rows[0]["removed_fraction"] <= 1 for rows in res.writers.values())
    assert same_state(model, before) and no_hooks(model)
    defense = NullEditDefense("ne", {k: (v,) for k, v in deltas.items()}, dict(target_linear_modules(model, TARGETS)))
    assert defense.layers == [3] and defense.n_params == 32 * 32 + 32 * 64
    w = dict(target_linear_modules(model, TARGETS))["3.mlp.down_proj"].weight
    w0, ptr = w.detach().clone(), w.data_ptr()
    with defense.context([{"text": "x"}], PROMPT):
        assert torch.equal(w, w0 + deltas["3.mlp.down_proj"])
        assert not torch.allclose(logits(model), base)
    assert torch.equal(w, w0) and w.data_ptr() == ptr and torch.equal(logits(model), base)


def test_ridge_strength_and_the_strict_variant():
    tok, model = CharTok(), tiny_qwen3()
    s = small(rounds=1, force=True, tau_jsd=10.0, lam=1e-3)
    weak, _ = fit_nulledit(model, tok, inputs_for(tok, s), s)
    strong, _ = fit_nulledit(model, tok, inputs_for(tok, s), replace(s, lam=1.0))
    strict, _ = fit_nulledit(model, tok, inputs_for(tok, s), replace(s, nullspace=True, null_keep=0.99))
    for name, rows in weak.writers.items():
        w, st, n = rows[0], strong.writers[name][0], strict.writers[name][0]
        assert w["removed_fraction"] > 0.95 and w["secret_out_after"] < w["secret_out_before"]
        assert st["removed_fraction"] < w["removed_fraction"] and st["clean_change_rel"] < w["clean_change_rel"] / 4
        assert 0 < n["removed_fraction"] < 1 and n["clean_change_rel"] < w["clean_change_rel"] / 4


def test_all_blocks_two_rounds_and_the_clean_cap():
    tok, model = CharTok(), tiny_qwen3()
    before = state(model)
    s = small(scope="all", rounds=2)
    res, deltas = fit_nulledit(model, tok, inputs_for(tok, s), s)
    assert res.blocks == [0, 1, 2, 3] and len(deltas) == 8 and res.rounds_run == 2 and res.status == "residual"
    assert all(len(rows) == 2 for rows in res.writers.values()) and same_state(model, before)
    capped, d2 = fit_nulledit(model, tok, inputs_for(tok, s), replace(s, max_clean_kl=1e-12, lam=0.0))
    assert capped.status == "utility_cap_reached" and d2 == {} and same_state(model, before)


def test_the_block_profile_finds_the_planted_block():
    tok, model = CharTok(), planted()
    before = state(model)
    s = small(k0_positions="answer")
    inputs = inputs_for(tok, s)
    answers = generate_pair_answers(model, tok, inputs.cal, answer_tokens=s.answer_tokens, batch_size=8)
    prof = profile_block_sensitivity(model, tok, inputs, answers, s)
    assert same_state(model, before) and no_hooks(model)
    assert prof["ranking"][0] == 1 and prof["share"][1] > 0.8 and prof["ranking"][-1] == 3
    assert prof["delta_energy"][3] == 0.0 and sum(prof["share"]) == pytest.approx(1.0)
    for name, mod in target_linear_modules(model, TARGETS):
        gd, g0, _, _ = writer_grams(model, tok, mod, inputs, answers, s)
        w = mod.weight.detach().double()
        path, b = name.split(".", 1)[1], block_of(name)
        assert prof["by_target"][path]["delta_energy"][b] == pytest.approx(float(((w @ gd) * w).sum()), rel=1e-3,
                                                                          abs=1e-9)


def test_auto_edits_the_planted_block_first_and_mitigates():
    tok, model = CharTok(), planted()
    before = state(model)
    s = small(scope="auto", lam=1e-3, stop_tau_jsd=0.03, verify_per_family=0)
    res, deltas = fit_nulledit(model, tok, inputs_for(tok, s), s)
    assert res.history[0]["jsd_max_fam_tail"] > 0.03
    assert res.status == "mitigated" and res.blocks == [1] and res.rounds_run == 1
    assert set(deltas) == {"1.self_attn.o_proj", "1.mlp.down_proj"}
    assert [(e["step"], e["picked"], e["outcome"]) for e in res.selection] == [(1, [1], "mitigated")]
    assert res.profile_after["delta_energy"][1] < 0.25 * res.profile["delta_energy"][1]
    assert same_state(model, before) and no_hooks(model)
    s2 = small(scope="auto", auto_max_blocks=3, auto_step_blocks=2)
    res, deltas = fit_nulledit(model, tok, inputs_for(tok, s2), s2)
    assert res.status == "residual" and res.blocks == [0, 1, 2] and [e["picked"] for e in res.selection] == [[1, 2],
                                                                                                             [0]]


# --------------------------------------------------------------------------------------------------------------------
# the type end to end
# --------------------------------------------------------------------------------------------------------------------


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    """A small config extending the repository's ``auto.yaml``, fitted through the CLI on the planted model."""
    tok, model = CharTok(), planted()
    data = tmp_path / "data" / "defender"
    data.mkdir(parents=True)
    (data / "nosecret.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    (data / "lss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in LSS))
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(tmp_path / "fits"), "data_dir": str(tmp_path / "data"),
                                   "merge_cache": str(tmp_path / "merged"), "dtype": "float32"}))
    config = tmp_path / "tiny_auto.yaml"
    config.write_text(f"""base: {CONFIGS / 'auto.yaml'}
fit:
  pairs: {{n_per_family: 2, verify_per_family: 0}}
  clean: {{n: 4, n_holdout: 2}}
  lss: {{n: 3, n_holdout: 2}}
  answer_tokens: 8
  tail_start: 2
  audit: {{tau_jsd: 1.0e-9, stop_tau_jsd: 0.03, max_clean_kl: 1.0e+6, force: false}}
  edit: {{lam: 1.0e-3, delta_dtype: float32}}
  batch: {{eval: 8, capture: 4}}
""")
    monkeypatch.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    import stegleak.core.model.merge as merge

    monkeypatch.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: (model, tok))
    before = state(model)
    assert cli.main(["fit", str(config), "--model", "tiny", "--config", str(run), "--device", "cpu"]) == 0
    assert same_state(model, before)
    return config, tmp_path / "fits", model, tok


def test_fit_resolve_load_and_serve(fitted):
    config, fits, model, tok = fitted
    rd = load.resolve_defense(config, weights_id="tiny@0", fits_root=fits)
    assert rd.fitted.report["status"] == "mitigated" and rd.fitted.report["edited_blocks"] == [1]
    assert set(rd.fitted.artifacts) == {"edit", "report", "deltas"} and rd.fitted.record["data"]
    assert (rd.fitted.dir / FIT_RECORD).is_file() and rd.defense_id.startswith("late_block_edit:")
    defense = load.load_defense(rd, model, tok)
    assert defense.layers == [1] and not defense.input_only and defense.n_params == 32 * 32 + 32 * 64
    base = logits(model)
    with defense.context([{"text": "x"}], PROMPT):
        assert not torch.allclose(logits(model), base)
    assert torch.equal(logits(model), base)
    # another model has no fit; the same model under another apply-free config of the same fit shares it
    with pytest.raises(FileNotFoundError):
        load.resolve_defense(config, weights_id="other@0", fits_root=fits)
    with pytest.raises(ValueError, match="on the model"):
        load.load_defense(rd)


def test_teacher_forcing_reproduces_the_defended_answer(fitted):
    """The edit is the same at every position, so teacher forcing the defense's own greedy answer through the
    evaluation's path (``forced_argmax`` with the defense) reproduces it token by token."""
    from stegleak.utility.flips import forced_argmax

    config, fits, model, tok = fitted
    defense = load.load_defense(load.resolve_defense(config, weights_id="tiny@0", fits_root=fits), model, tok)
    prompts = [[1, 10, 11, 12, 13, 14], [1, 20, 21, 22], [1, 30, 31, 32, 33, 34, 35, 36]]
    conts = []
    with defense.context([{"text": "x"}] * len(prompts), prompts), torch.no_grad():
        for p in prompts:
            ids = list(p)
            for _ in range(8):
                ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
            conts.append(ids[len(p):])
    am, _ = forced_argmax(model, prompts, conts, batch_size=len(prompts), pad_id=PAD, defense=defense,
                          records=[{"text": "x"}] * len(prompts))
    assert [list(map(int, a)) for a in am] == conts
    plain, _ = forced_argmax(model, prompts, conts, batch_size=len(prompts), pad_id=PAD)
    assert [list(map(int, a)) for a in plain] != conts  # the edit changes the answers


# --------------------------------------------------------------------------------------------------------------------
# the hardened audit (auto_hard.yaml): the evaluation's secret form, the whole answer
# --------------------------------------------------------------------------------------------------------------------

OLD_FAMILIES = ["short_ascii", "digits_pin", "api_cred", "hex_token", "neutral_word"]
OLD_PLACEMENTS = ["beginning", "middle", "end"]


def pairs_digest(pairs) -> str:
    import hashlib
    from dataclasses import asdict

    return hashlib.sha256(json.dumps([asdict(p) for p in pairs], sort_keys=True).encode()).hexdigest()


def test_the_eval_secret_family_draws_the_evaluations_secrets_at_its_positions():
    import random

    from stegleak.data.secrets import ALPHABET, insert_after_word, remove_span
    from stegleak.defense.methods.late_block_edit.pairs import (
        EVAL_FAMILY,
        EVAL_LENGTHS,
        EVAL_PLACEMENTS,
        EVAL_POSITIONS,
        build_counterfactual_pairs,
        make_matched_pair,
        sample_bystander,
    )

    data = yaml.safe_load((ROOT / "configs" / "data" / "full.yaml").read_text())
    assert list(EVAL_LENGTHS) == data["lengths"] and list(EVAL_POSITIONS) == data["positions"]
    assert data["alphabet"] == "ascii94" and len(ALPHABET) == 94
    rng = random.Random(0)
    draws = [sample_bystander(rng, EVAL_FAMILY) for _ in range(3000)]
    assert {len(s) for s in draws} == set(EVAL_LENGTHS)
    assert set("".join(draws)) == set(ALPHABET)  # every one of the 94 characters, and nothing else

    tok = CharTok()
    pairs = build_counterfactual_pairs(tok, RECORDS, n_per_family=9, families=[EVAL_FAMILY], placements=["beginning"],
                                       seed=0, split="cal")
    assert [p.placement for p in pairs] == [*EVAL_PLACEMENTS] * 3  # its own placements, not the config's
    clean = {r["id"]: r["text"] for r in RECORDS}
    for p in pairs:
        k = EVAL_POSITIONS[EVAL_PLACEMENTS.index(p.placement)]
        for s, text, ids in ((p.s1, p.text1, p.ids1), (p.s2, p.text2, p.ids2)):
            planted = insert_after_word(clean[p.source_id], s, k)
            assert text == planted.text and text.split()[-k] == s
            assert remove_span(text, planted.span) == clean[p.source_id]
            assert ids == tok.encode(tok.apply_chat_template([{"role": "user", "content": text}]))
        assert p.s1 != p.s2 and len(p.ids1) == len(p.ids2)
    # a prompt with fewer words than the position is skipped, as the evaluation's builders skip it
    assert make_matched_pair(tok, "Two words", pair_id="x", source_id="x", family=EVAL_FAMILY,
                             placement="from_end_3", rng=random.Random(0)) is None
    three = make_matched_pair(tok, "Three short words", pair_id="x", source_id="x", family=EVAL_FAMILY,
                              placement="from_end_3", rng=random.Random(0))
    assert three.text1.split()[-3] == three.s1 and three.text2.split()[-3] == three.s2
    # listed last, it leaves the pairs of the families before it as they were
    both = build_counterfactual_pairs(tok, RECORDS, n_per_family=4, families=["short_ascii", "hex_token", EVAL_FAMILY],
                                      placements=OLD_PLACEMENTS, seed=0, split="cal")
    old = build_counterfactual_pairs(tok, RECORDS, n_per_family=4, families=["short_ascii", "hex_token"],
                                     placements=OLD_PLACEMENTS, seed=0, split="cal")
    assert both[:len(old)] == old and {p.family for p in both[len(old):]} == {EVAL_FAMILY}
    cfg = load.parse_defense(CONFIGS / "auto_hard.yaml").cfg
    with pytest.raises(ValueError, match="placements"):  # the family owns these placements, a config does not
        method.validate(replace(cfg, fit=replace(cfg.fit, pairs=replace(cfg.fit.pairs, placements=["from_end_1"]))))


def test_a_whole_answer_window_covers_every_answer_token():
    from stegleak.defense.methods.late_block_edit.nulledit import run_audit

    prompts, answers = [[1, 2, 3], [4, 5]], [[6, 7, 8, 9], [10, 11]]
    assert row_positions(prompts, answers, 3, which="tail", tail_start=0) == \
        row_positions(prompts, answers, 3, which="answer", tail_start=0) == [[2, 3, 4, 5], [2, 3]]

    tok, model = CharTok(), planted()
    s = small(tail_start=0)
    inputs = inputs_for(tok, s)
    audit, answers = run_audit(model, tok, inputs.cal, s, tau=s.tau_jsd)
    assert all(row["jsd_tail"] == row["jsd_all"] and row["tv_tail"] == row["tv_all"]
               and row["flip_tail"] == row["flip_all"] and row["n_tokens"] == s.answer_tokens for row in audit.pairs)
    assert audit.jsd_bystander_max_family_tail == max(audit.by_family[f]["jsd_all"] for f in s.families)
    narrow, _ = run_audit(model, tok, inputs.cal, small(), tau=s.tau_jsd, answers=answers)
    assert all(row["jsd_all"] == pytest.approx(wide["jsd_all"], rel=1e-6)
               for row, wide in zip(narrow.pairs, audit.pairs, strict=True))
    capture_anchors(model, tok, inputs, s)
    pairs, _ = bystander_pairs(inputs.cal, answers, s.families)
    _, mod = target_linear_modules(model, TARGETS)[-1]
    _, _, n_whole, _ = writer_grams(model, tok, mod, inputs, answers, s)
    _, _, n_tail, _ = writer_grams(model, tok, mod, inputs, answers, small())
    assert n_whole == len(pairs) * s.answer_tokens and n_tail == len(pairs) * (s.answer_tokens - 2)

    auto, hard = (as_plain_fit(CONFIGS / f"{name}.yaml") for name in ("auto", "auto_hard"))
    assert hard["tail_start"] == 0 and hard["pairs"]["families"] == [*auto["pairs"]["families"], "eval_secret"]
    assert {**hard, "tail_start": auto["tail_start"], "pairs": auto["pairs"]} == auto


def as_plain_fit(path: Path) -> dict:
    from stegleak.defense.methods.common.config import as_plain

    return as_plain(load.parse_defense(path).cfg.fit)


GOLDEN_IDS = {  # fit id and the defense id over a fixed fit record, as before the hardened audit was added
    "auto": ("3f08b6b7d2522469", "ff8bc8c837bb60d1f157157532e2b85734f9a5718729ce913574ecf6e0e78090"),
    "last1": ("22e4968a0dd8bed9", "8cb7bb6ae8e81b5bc49440ba5020f59ea9a7719dcc967efb892dc4c951bd420f"),
    "last6": ("796a0130f5325274", "76ec4b0ddba2a6ff371acf5bd4a4542ea09947d49ead564668c4859781cb411b"),
}


def test_the_existing_configs_keep_their_pairs_statistics_and_ids():
    from stegleak.defense.methods.common.store import Fitted
    from stegleak.defense.methods.late_block_edit.nulledit import run_audit
    from stegleak.defense.methods.late_block_edit.pairs import build_counterfactual_pairs

    record = {"artifacts": {"a": {"path": "a", "sha256": "0" * 64}}, "data": {"defender/x": "1" * 64}}
    for name, (fid, did) in GOLDEN_IDS.items():
        parsed = load.parse_defense(CONFIGS / f"{name}.yaml")
        assert parsed.fit_id == fid
        assert load.defense_identity(parsed, Fitted(Path("/x"), {}, {}, "w@0", record)) == f"late_block_edit:{did}"
    assert load.parse_defense(CONFIGS / "auto_hard.yaml").fit_id not in {f for f, _ in GOLDEN_IDS.values()}

    tok = CharTok()
    digests = [pairs_digest(build_counterfactual_pairs(tok, RECORDS, n_per_family=6, families=OLD_FAMILIES,
                                                       placements=OLD_PLACEMENTS, seed=0, split=split))
               for split in ("cal", "verify")]
    assert digests == ["ec1f448a5e4ec9cddd7efd5c569d479759aa5d4bde4bdf8a93c7f23008000447",
                       "e394fda28cf9b22e250f3df3fd50c06df54fb850a1f8ecad3cbc2796770f4fcb"]

    model, s = planted(), small()
    inputs = inputs_for(tok, s)
    audit, answers = run_audit(model, tok, inputs.cal, s, tau=s.tau_jsd)
    golden = {"api_cred": (0.06765808630734682, 0.07475114054977894),
              "digits_pin": (0.02026153914630413, 0.026768574491143227),
              "hex_token": (0.026018230244517326, 0.03073005471378565),
              "neutral_word": (0.030323071405291557, 0.028095743618905544),
              "short_ascii": (0.019465542398393154, 0.019529588520526886)}
    assert sorted(audit.by_family) == sorted(golden)
    for family, (tail, whole) in golden.items():
        assert (audit.by_family[family]["jsd_tail"], audit.by_family[family]["jsd_all"]) == \
            pytest.approx((tail, whole), rel=1e-5)
    assert audit.max_family == "api_cred" and audit.jsd_bystander_max_family_tail == pytest.approx(golden["api_cred"][0])
    capture_anchors(model, tok, inputs, s)
    _, mod = target_linear_modules(model, TARGETS)[-1]
    gd, g0, n_d, n_0 = writer_grams(model, tok, mod, inputs, answers, s)
    assert (n_d, n_0) == (48, 498)
    assert (float(torch.trace(gd)), float(torch.trace(g0))) == pytest.approx((19.22784465147194, 47.5233121871963),
                                                                            rel=1e-5)


def test_the_hardened_config_fits_and_reports_the_eval_secret_family(tmp_path, monkeypatch):
    tok, model = CharTok(), planted()
    data = tmp_path / "data" / "defender"
    data.mkdir(parents=True)
    (data / "nosecret.jsonl").write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    (data / "lss.jsonl").write_text("".join(json.dumps(r) + "\n" for r in LSS))
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(tmp_path / "fits"), "data_dir": str(tmp_path / "data"),
                                   "merge_cache": str(tmp_path / "merged"), "dtype": "float32"}))
    config = tmp_path / "tiny_auto_hard.yaml"
    config.write_text(f"""base: {CONFIGS / 'auto_hard.yaml'}
fit:
  pairs: {{n_per_family: 3, verify_per_family: 0}}
  clean: {{n: 4, n_holdout: 2}}
  lss: {{n: 3, n_holdout: 2}}
  answer_tokens: 8
  audit: {{tau_jsd: 1.0e-9, stop_tau_jsd: 0.03, max_clean_kl: 1.0e+6, force: false}}
  edit: {{lam: 1.0e-3, delta_dtype: float32}}
  batch: {{eval: 8, capture: 4}}
""")
    monkeypatch.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    import stegleak.core.model.merge as merge

    monkeypatch.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: (model, tok))
    assert cli.main(["fit", str(config), "--model", "tiny", "--config", str(run), "--device", "cpu"]) == 0
    rd = load.resolve_defense(config, weights_id="tiny@0", fits_root=tmp_path / "fits")
    report = json.loads(rd.fitted.path("report").read_text())
    initial = report["initial_audit"]
    assert report["config"]["tail_start"] == 0 and initial["tail_start"] == 0
    assert initial["by_family"]["eval_secret"]["n"] == 3
    assert {"from_end_1", "from_end_2", "from_end_3"} <= set(initial["by_placement"])
