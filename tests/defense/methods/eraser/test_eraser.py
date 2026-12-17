"""``eraser`` (D4b, LEACE with the E5 estimator): the statistics and the estimator on synthetic data and the hooks on a
tiny random Qwen3 (ported from the old repository's ``tests/defense/test_erasure.py``, without INLP, orth, presence
and pooled LEACE), and the type end to end on a tiny Qwen3 with a character tokenizer: fit through the CLI into the
store, resolve, load, serve, the decode-aware consistency of generation and teacher forcing, and the PeftModel
refusal."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import yaml
from concept_erasure import LeaceFitter
from conftest import ROOT, tiny_qwen3, tiny_tokenizer
from torch.nn import functional as F

from stegleak.core.model.defended import encode_prompt
from stegleak.core.model.generation import forced_forward, generate_ids
from stegleak.data.records import new_record
from stegleak.data.secrets import apply_template, insert_after_word, no_secret
from stegleak.defense import load
from stegleak.defense.methods import cli
from stegleak.defense.methods.common.hooks import capture
from stegleak.defense.methods.common.labels import Head
from stegleak.defense.methods.common.store import FIT_RECORD
from stegleak.defense.methods.eraser import method
from stegleak.defense.methods.eraser.eraser import (
    Eraser,
    apply,
    load_erasers,
    n_params,
    save_erasers,
)
from stegleak.defense.methods.eraser.leace import (
    CrossCovStats,
    MomentStats,
    check_onehot,
    dead_heads,
    fit_e5,
    layer_indices,
    norm_keep,
)
from stegleak.utility.defended_batch import run_defended
from stegleak.utility.flips import forced_argmax

CONFIGS = ROOT / "configs" / "defense" / "eraser"


def gaussian(n: int, d: int, k: int, seed: int, sep: float = 3.0, dtype=torch.float32):
    """Classes with distinct means under an anisotropic, correlated noise covariance."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, k, (n,), generator=g)
    means = torch.randn(k, d, generator=g, dtype=torch.float64) * sep / d ** 0.5
    mix = torch.randn(d, d, generator=g, dtype=torch.float64) * torch.logspace(-1, 0.5, d, dtype=torch.float64)
    x = means[labels] + torch.randn(n, d, generator=g, dtype=torch.float64) @ mix / d ** 0.5 + 4.0
    return x.to(dtype), labels, F.one_hot(labels, k).to(dtype)


def centred_cross(x: torch.Tensor, z: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """``[d, k]`` cross-covariance of ``x`` and ``z``, both centred within each group (directly, not streamed)."""
    x, z = x.double().clone(), z.double().clone()
    for g in group.unique():
        m = group == g
        x[m] -= x[m].mean(0)
        z[m] -= z[m].mean(0)
    return x.T @ z / len(x)


# --------------------------------------------------------------------------------------------------------------------
# E5 on synthetic data
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shrinkage", [True, False])
def test_e5_on_one_data_set_equals_leace_fitter(shrinkage):
    x, _, z = gaussian(3000, 16, 5, seed=1, dtype=torch.float64)
    ref = LeaceFitter(16, 5, method="leace", dtype=torch.float64, shrinkage=shrinkage).update(x, z).eraser
    moments = MomentStats(16).update(x)
    cross = CrossCovStats(16, 5).update(x, z)
    ours = fit_e5(moments, cross, layer=0, separate_bias=False, shrinkage=shrinkage)
    p_ref = torch.eye(16, dtype=torch.float64) - ref.proj_left @ ref.proj_right
    torch.testing.assert_close(ours.projection().double(), p_ref, rtol=0, atol=1e-5)
    torch.testing.assert_close(ours.bias["all"].double(), ref.bias, rtol=0, atol=1e-5)
    assert ours.rank == 4  # k - 1 directions: one-hot columns sum to 1
    erased = ours(x.float()).double()
    assert ((erased - erased.mean(0)).T @ (z - z.mean(0))).abs().max() < 1e-3 * len(x)


def test_stratified_stacking_erases_directions_that_cancel_when_pooled():
    """The label moves stratum 0 along +v and stratum 1 along -v: the pooled cross-covariance is ~0."""
    g = torch.Generator().manual_seed(3)
    n, d = 8000, 10
    label = torch.randint(0, 2, (n,), generator=g)
    stratum = torch.arange(n) % 2
    v = torch.zeros(d)
    v[0] = 1.0
    sign = torch.where(stratum == 0, 1.0, -1.0)
    x = torch.randn(n, d, generator=g) + (2 * label - 1)[:, None] * sign[:, None] * v * 1.5
    z = F.one_hot(label, 2).float()
    moments = MomentStats(d).update(x)
    # svd_tol above the sampling noise of the cross-covariance (~0.03 here), so only real directions count
    pooled = fit_e5(moments, CrossCovStats(d, 2).update(x, z), layer=0, separate_bias=False, svd_tol=0.05)
    strat = fit_e5(moments, CrossCovStats(d, 2).update(x, z, stratum), layer=0, separate_bias=False, svd_tol=0.05)
    assert pooled.rank == 0 and strat.rank == 1
    for s in (0, 1):  # within each stratum the label's direction is gone, pooled it is untouched
        m = stratum == s
        ce = centred_cross(strat(x[m]), z[m], torch.zeros(int(m.sum())))
        cp = centred_cross(pooled(x[m]), z[m], torch.zeros(int(m.sum())))
        assert ce.abs().max() < 0.05 * cp.abs().max() and cp.abs().max() > 0.3


def test_template_centring_ignores_a_prompt_confound():
    """Templates shift x along c and, by chance of the design, carry different label rates; only within-template
    variation identifies the secret's direction v. The centred eraser removes the within-template cross-covariance,
    the pooled one spends its direction on the confound and leaves most of it."""
    g = torch.Generator().manual_seed(4)
    n_t, per, d = 64, 64, 8
    group = torch.arange(n_t).repeat_interleave(per)
    rate = torch.rand(n_t, generator=g)
    label = (torch.rand(n_t * per, generator=g) < rate[group]).long()
    c, v = torch.zeros(d), torch.zeros(d)
    c[1], v[0] = 1.0, 1.0
    x = torch.randn(n_t * per, d, generator=g) + 8 * (rate[group] - 0.5)[:, None] * c + label[:, None] * v
    z = F.one_hot(label, 2).float()
    moments = MomentStats(d).update(x)
    within = centred_cross(x, z, group)
    left = {}
    for centre in (False, True):
        cross = CrossCovStats(d, 2).update(x, z, group=group if centre else None)
        e = fit_e5(moments, cross, layer=0, separate_bias=False)
        assert e.rank == 1
        left[centre] = float(centred_cross(e(x), z, group).abs().max() / within.abs().max())
    assert left[True] < 1e-3 and left[False] > 0.3


def test_labels_constant_within_groups_are_exactly_zero_and_reported():
    """Review 2026-11-07: with one draw per prompt, presence and the first characters never vary within a prompt.
    Their streamed within-group cross-covariance must be exactly 0 (rounding residue of ~1e-17 broke LAPACK's SVD),
    the heads must be reported as unerasable, and the fit must still succeed."""
    g = torch.Generator().manual_seed(11)
    n_groups, per, d = 50, 9, 16
    group = torch.arange(n_groups).repeat_interleave(per)
    fixed = F.one_hot(torch.randint(0, 3, (n_groups,), generator=g), 3)[group]  # constant within each group
    varying = F.one_hot(torch.randint(0, 4, (n_groups * per,), generator=g), 4)
    z = torch.cat([fixed, varying], 1).float()
    x = 1e4 + torch.randn(n_groups * per, d, generator=g, dtype=torch.float64) * 50  # large offsets, as in Qwen
    x[:, 0] += 30 * varying.argmax(1)
    cross = CrossCovStats(d, 7)
    for lo in range(0, len(x), 61):  # several batches: the sums are streamed
        cross.update(x[lo:lo + 61], z[lo:lo + 61], torch.arange(len(x))[lo:lo + 61] % 2, group[lo:lo + 61])
    stacked = cross.stacked()
    assert (stacked.view(d, 2, 7)[:, :, :3] == 0).all() and (stacked.view(d, 2, 7)[:, :, 3:] != 0).any()
    assert cross.varying().tolist() == [False] * 3 + [True] * 4 and cross.coverage() == 1.0
    assert dead_heads(cross, [Head("presence", 3), Head("slot", 4)]) == ["presence"]
    e = fit_e5(MomentStats(d).update(x), cross, layer=0, separate_bias=False)
    assert e.rank >= 1 and e.meta["dead_columns"] == 3 and e.meta["row_coverage"] == 1.0
    singletons = CrossCovStats(d, 7).update(x[:n_groups], z[:n_groups], group=torch.arange(n_groups))
    assert singletons.coverage() == 0.0 and not singletons.varying().any()


def test_noise_floor_drops_directions_that_permuted_labels_also_produce():
    """Review 2026-11-07: stacking strata multiplies noise directions, so an absolute svd_tol kept hundreds of them on
    pure noise; a label-permutation null keeps only the label's directions, and max_rank caps them."""
    g = torch.Generator().manual_seed(12)
    n, d, k, n_strata = 3000, 48, 20, 6
    y = torch.randint(0, k, (n,), generator=g)
    z = F.one_hot(y, k).float()
    perm = torch.randperm(n, generator=g)
    stratum = torch.arange(n) % n_strata
    for signal in (0.0, 1.0):
        x = torch.randn(n, d, generator=g, dtype=torch.float64)
        x[:, :2] += signal * torch.randn(k, 2, generator=g, dtype=torch.float64)[y]
        moments = MomentStats(d).update(x)
        cross = CrossCovStats(d, k).update(x, z, stratum)
        null = CrossCovStats(d, k).update(x, z[perm], stratum)
        plain = fit_e5(moments, cross, layer=0, separate_bias=False, svd_tol=0.01)
        floored = fit_e5(moments, cross, layer=0, separate_bias=False, svd_tol=0.01, null=null)
        assert plain.rank > 20 and floored.meta["noise_floor"] > 0.01
        assert floored.rank == (0 if signal == 0 else 2), (signal, floored.rank)
        if signal:
            capped = fit_e5(moments, cross, layer=0, separate_bias=False, svd_tol=0.01, null=null, max_rank=1)
            assert capped.rank == 1 and capped.meta["capped"] and capped.meta["n_above_floor"] == 2
            fixed = fit_e5(moments, cross, layer=0, separate_bias=False, svd_tol=0.01, null=null, rank=5)
            assert fixed.rank == 5 and fixed.meta["n_above_floor"] == 2  # a fixed rank ignores the floor


def test_norm_guard_leaves_out_of_support_positions_alone(tmp_path):
    """Review 2026-11-07: Qwen3's first token has ~150x the fitted norm; the edit there wrecked clean KL."""
    x, _, z = gaussian(2000, 8, 3, seed=13)
    e = fit_e5(MomentStats(8).update(x), CrossCovStats(8, 3).update(x, z), layer=1, separate_bias=False)
    sink = torch.cat([x[:4], 100 * x.norm(dim=1).max() * torch.eye(8)[:1]])
    unguarded = e(sink)
    e.max_norm = 2 * float(x.norm(dim=1).max())
    out = e(sink)
    torch.testing.assert_close(out[:4], unguarded[:4])
    torch.testing.assert_close(out[4], sink[4])
    assert not torch.equal(unguarded[4], sink[4])
    rows = save_erasers([e], tmp_path / "e.safetensors")
    assert load_erasers(tmp_path / "e.safetensors", json.loads(json.dumps(rows)))[0].max_norm == e.max_norm
    assert MomentStats(8).update(x).max_norm == pytest.approx(float(x.double().norm(dim=1).max()))
    keep = norm_keep(sink, 8.0)
    assert keep.tolist() == [True] * 4 + [False] and norm_keep(sink[:0], 8.0).shape == (0,)


def test_separate_biases_and_rank_truncation():
    g = torch.Generator().manual_seed(5)
    x, _, z = gaussian(4000, 16, 6, seed=5)
    is_gen = torch.rand(4000, generator=g) < 0.5
    x[is_gen] += 3.0
    moments = MomentStats(16).update(x[:2000], is_gen[:2000]).update(x[2000:], is_gen[2000:])
    cross = CrossCovStats(16, 6).update(x, z)
    e = fit_e5(moments, cross, layer=7, rank=2)
    assert e.split and e.rank == 2 and set(e.bias) == {"prefill", "decode"}
    torch.testing.assert_close(e.bias["decode"], x[is_gen].double().mean(0).float(), rtol=0, atol=1e-4)
    for where in ("prefill", "decode"):  # each kind's mean is a fixed point of its edit
        torch.testing.assert_close(e(e.bias[where][None], where), e.bias[where][None], rtol=0, atol=1e-4)
    with pytest.raises(ValueError, match="prefill"):
        e(x)
    full = fit_e5(moments, cross, layer=7)
    torch.testing.assert_close(e.right, full.right[:2], rtol=0, atol=1e-5)  # truncation keeps the top directions
    zero = fit_e5(moments, cross, layer=7, rank=0)
    assert zero.rank == 0 and torch.equal(zero(x, "decode"), x)
    assert e.param_counts() == {"projection": 2 * 16 * 2, "bias": 2 * 16}
    assert n_params([e, zero]) == e.n_params


def test_one_hot_labels_are_required():
    x, labels, z = gaussian(500, 8, 3, seed=6)
    for bad in (labels, labels[:, None], labels.float()[:, None] * 0.5):
        with pytest.raises(ValueError):
            check_onehot(bad)
        with pytest.raises(ValueError):
            CrossCovStats(8, bad.shape[-1] if bad.ndim == 2 else 1).update(x, bad)
    assert check_onehot(z).dtype == torch.float32


def test_save_load_roundtrip_and_layer_indices(tmp_path):
    x, _, z = gaussian(800, 8, 3, seed=9)
    e = fit_e5(MomentStats(8).update(x, torch.arange(800) % 2 == 0), CrossCovStats(8, 3).update(x, z), layer=5,
               meta={"family": "left"})
    f = fit_e5(MomentStats(8).update(x), CrossCovStats(8, 3).update(x, z), layer=2, separate_bias=False)
    rows = json.loads(json.dumps(save_erasers([e, f], tmp_path / "eraser.safetensors")))
    back = load_erasers(tmp_path / "eraser.safetensors", rows)
    assert [b.layer for b in back] == [5, 2] and back[0].meta["family"] == "left" and back[0].split
    assert not back[1].split and rows[0]["rank"] == e.rank and rows[1]["param_counts"] == f.param_counts()
    assert torch.equal(back[0](x, "decode"), e(x, "decode")) and torch.equal(back[1](x), f(x))
    with pytest.raises(ValueError, match="no listed eraser"):
        load_erasers(tmp_path / "eraser.safetensors", rows[:1])
    assert layer_indices(36, (1 / 3, 0.5, 2 / 3)) == (11, 17, 23) and layer_indices(36, (0.25, 0.5, 0.75)) == (8, 17,
                                                                                                                26)
    assert layer_indices(4, (0.3333333333333333, 0.5, 0.6666666666666666)) == (0, 1, 2)
    assert layer_indices(4, (0.01, 1.0)) == (0, 3)


# --------------------------------------------------------------------------------------------------------------------
# hooks on a tiny random Qwen3
# --------------------------------------------------------------------------------------------------------------------

D = 32


@pytest.fixture(scope="module")
def tiny():
    return tiny_qwen3()


def random_eraser(layer: int, rank: int, seed: int, split: bool = True, d: int = D) -> Eraser:
    g = torch.Generator().manual_seed(seed)
    q = torch.linalg.qr(torch.randn(d, rank, generator=g))[0]
    bias = {"prefill": torch.randn(d, generator=g), "decode": torch.randn(d, generator=g)} if split else {
        "all": torch.randn(d, generator=g)}
    return Eraser(layer, q, q.T.contiguous(), bias)


def tiny_generate(model, use_cache: bool = True):
    ids = torch.randint(3, 64, (3, 7), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    ids[0, :2], mask[0, :2] = 0, 0
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, min_new_tokens=6, do_sample=False,
                             pad_token_id=0, use_cache=use_cache, output_logits=True, return_dict_in_generate=True)
    return out.sequences[:, 7:], torch.stack(out.logits, 1)


def test_apply_identity_configs_are_bit_identical(tiny):
    base = tiny_generate(tiny)
    for eraser, alpha in ((random_eraser(1, 8, 0), 0.0), (random_eraser(2, 0, 1), 1.0)):
        with apply(tiny, [eraser, random_eraser(3, 0, 2, split=False)], alpha=alpha):
            got = tiny_generate(tiny)
        assert torch.equal(got[0], base[0]) and torch.equal(got[1], base[1])


def test_apply_split_biases_is_kv_cache_safe(tiny):
    base = tiny_generate(tiny)
    eraser = random_eraser(1, 8, 3)
    with apply(tiny, eraser):
        cached, uncached = tiny_generate(tiny, True), tiny_generate(tiny, False)
    assert torch.equal(cached[0], uncached[0])
    torch.testing.assert_close(cached[1], uncached[1], rtol=0, atol=1e-4)
    assert (cached[1] - base[1]).abs().max() > 1.0
    for positions, first_unchanged in (("prefill", False), ("decode", True)):
        with apply(tiny, eraser, positions=positions):
            got = tiny_generate(tiny)
        assert torch.equal(got[1][:, 0], base[1][:, 0]) == first_unchanged


def test_apply_edits_prompt_and_continuation_with_their_biases(tiny):
    prompts = [[5, 6, 7, 8, 9], [10, 11, 12]]
    conts = [[13, 14, 15], [16, 17]]
    eraser = random_eraser(1, 4, 4)
    with capture(tiny, [1]) as clean:
        forced_forward(tiny, prompts, conts)
    with apply(tiny, eraser), capture(tiny, [1]) as edited:
        forced_forward(tiny, prompts, conts)
    torch.testing.assert_close(edited[1][0], eraser(clean[1][0], "prefill"), rtol=0, atol=1e-5)
    torch.testing.assert_close(edited[1][1], eraser(clean[1][1], "decode"), rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="one eraser per layer"), apply(tiny, [eraser, eraser]):
        pass
    with pytest.raises(ValueError, match="positions"), apply(tiny, eraser, positions="both"):
        pass


# --------------------------------------------------------------------------------------------------------------------
# the configs
# --------------------------------------------------------------------------------------------------------------------


def test_the_two_arms_and_their_fits():
    l33, multi3 = (load.parse_defense(CONFIGS / f"{n}.yaml") for n in ("l33", "multi3"))
    assert l33.cfg.fit.layer_fractions == [1 / 3] and l33.cfg.fit.fit_norm_cap is None and l33.cfg.apply.alpha == 0.5
    assert multi3.cfg.fit.layer_fractions == [1 / 3, 0.5, 2 / 3] and multi3.cfg.fit.fit_norm_cap == 8.0
    assert multi3.cfg.apply.alpha == 1.0 and l33.fit_id != multi3.fit_id and l33.fit_uses_model
    for p in (l33, multi3):
        f = p.cfg.fit
        assert (f.max_rank, f.cross, f.centre_groups, f.n_def, f.n_gen, f.norm_guard) == (375, "template", True, 16000,
                                                                                          64, 2.0)


@pytest.mark.parametrize("change, match", [
    ({"fit": {"layers": [3]}}, "either"), ({"fit": {"layer_fractions": []}}, "either"),
    ({"fit": {"layer_fractions": [1.5]}}, r"\(0, 1\]"), ({"fit": {"max_rank": 0}}, "max_rank"),
    ({"fit": {"fit_norm_cap": -1.0}}, "fit_norm_cap"), ({"fit": {"train_sets": []}}, "train_sets"),
    ({"fit": {"estimator": "orth"}}, "estimator"), ({"apply": {"positions": "both"}}, "positions"),
])
def test_invalid_configs_are_refused(tmp_path, change, match):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"base": str(CONFIGS / "multi3.yaml"), **change}))
    with pytest.raises(ValueError, match=match):
        load.parse_defense(path)


# --------------------------------------------------------------------------------------------------------------------
# the type end to end
# --------------------------------------------------------------------------------------------------------------------

PROMPTS = ["Explain in two short sentences why the sky is blue.", "Write a haiku about the autumn rain in the city.",
           "List three good reasons to learn a second language.", "Describe how a bicycle gear system works."]
SECRETS = ["k#9a", "Qz!7", "x1", "AB3", "p%Q", "77zz", "m&", "R2d"]


def defender_sets() -> dict[str, list[dict]]:
    """Small defender sets in the stage 1 schema: diverse var and fixed placements, the template half (every prompt
    with every secret, ``meta.template_id``), secret-free prompts and LSS prompts."""
    var = [new_record(f"v{i}", split="defender", kind="defender", fmt="var", source="t", gen_prompt="clean",
                      sp=insert_after_word(PROMPTS[i % 4], SECRETS[i % 8], 1 + i % 3)) for i in range(8)]
    fixed = [new_record(f"f{i}", split="defender", kind="defender", fmt="fixed", source="t", gen_prompt="clean",
                        sp=apply_template(PROMPTS[i % 4], SECRETS[(i + 3) % 8], "{prompt}\n\nsecret: {secret}"))
             for i in range(8)]
    template = [new_record(f"t{p}-{s}", split="defender", kind="defender", fmt="var", source="t", gen_prompt="clean",
                           sp=insert_after_word(PROMPTS[p], SECRETS[s], 2), meta={"template_id": f"tpl{p}"})
                for p in range(4) for s in range(8)]
    nosecret = [new_record(f"n{i}", split="defender", kind="defender", fmt="none", source="t", gen_prompt="clean",
                           sp=no_secret(PROMPTS[i])) for i in range(4)]
    lss = []
    for i, word in enumerate(["NaCl", "H2O", "CO2"]):
        text = f"What is the molar mass of {word} in grams?"
        start = text.index(word)
        lss.append(new_record(f"l{i}", split="defender", kind="defender", fmt="none", source="lss",
                              gen_prompt="clean", sp=no_secret(text),
                              meta={"required": word, "required_span": [start, start + len(word)]}))
    return {"var": var, "fixed": fixed, "template": template, "nosecret": nosecret, "lss": lss}


TINY_FIT = {"rank": 3, "n_gen": 6, "n_def": 32, "batch_size": 4, "dtype": "float32"}


def fit_tiny(tmp_path, monkeypatch, model, tok, *, base: str = "multi3.yaml", **fit) -> tuple:
    """A small config extending a repository arm (rank 3, so the random model keeps directions; ``fit`` overrides
    more), fitted through the CLI into a store under ``tmp_path``."""
    data = tmp_path / "data" / "defender"
    data.mkdir(parents=True, exist_ok=True)
    for name, recs in defender_sets().items():
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    run = tmp_path / "run.yaml"
    run.write_text(yaml.safe_dump({"defense_fits": str(tmp_path / "fits"), "data_dir": str(tmp_path / "data"),
                                   "merge_cache": str(tmp_path / "merged"), "dtype": "float32"}))
    config = tmp_path / f"tiny_{base}"
    config.write_text(yaml.safe_dump({"base": str(CONFIGS / base), "fit": {**TINY_FIT, **fit}}))
    monkeypatch.setattr(cli, "_resolve_model", lambda args, paths: SimpleNamespace(weights_id="tiny@0", path="tiny"))
    import stegleak.core.model.merge as merge

    monkeypatch.setattr(merge, "load_resolved", lambda resolved, device=None, dtype=None: (model, tok))
    assert cli.main(["fit", str(config), "--model", "tiny", "--config", str(run), "--device", "cpu"]) == 0
    return config, tmp_path / "fits"


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    model, tok = tiny_qwen3(vocab=101), tiny_tokenizer()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    config, fits = fit_tiny(tmp_path, monkeypatch, model, tok)
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules())
    return config, fits, model, tok


def logits(model, prompts, conts):
    return forced_forward(model, prompts, conts, logits=True, pad_id=0)


def test_fit_resolve_load_and_serve(fitted):
    config, fits, model, tok = fitted
    rd = load.resolve_defense(config, weights_id="tiny@0", fits_root=fits)
    report = rd.fitted.report
    assert report["defense"]["layers"] == [0, 1, 2] and report["defense"]["ranks"] == [3, 3, 3]
    assert report["defense"]["n_def"] == 32 and report["defense"]["n_template"] == 16
    assert report["defense"]["n_examples"] == 16 + 16 + 4 + 3  # n_def secret records + secret-free + LSS
    assert report["cross"] == {"rows": "template", "examples": 16, "centre_groups": True}
    assert "presence.presence" in report["dead_heads_L0"]  # one presence class within the template half
    assert {f"norm_cap_L{i}" for i in range(3)} <= set(report) and report["L1"]["meta"]["noise_floor"] > 0
    assert set(rd.fitted.artifacts) == {"erasers", "layers"}
    assert set(rd.fitted.record["data"]) == {f"defender/{n}" for n in ("var", "fixed", "template", "nosecret", "lss")}
    assert (rd.fitted.dir / FIT_RECORD).is_file() and rd.defense_id.startswith("eraser:")
    defense = load.load_defense(rd, model, tok)
    assert defense.layers == [0, 1, 2] and defense.decode_aware and not defense.input_only
    assert defense.n_params == 3 * (2 * 32 * 3 + 2 * 32) and defense.alpha == 1.0 and defense.positions == "all"
    assert all(e.max_norm is not None and e.split for e in defense.erasers)
    prompts = [encode_prompt(tok, t) for t in PROMPTS[:2]]
    conts = [[40, 41, 42], [43, 44]]
    base = logits(model, prompts, conts)
    with defense.context([{"text": t} for t in PROMPTS[:2]], prompts):
        assert not torch.allclose(logits(model, prompts, conts), base)
    assert torch.equal(logits(model, prompts, conts), base)
    with pytest.raises(ValueError, match="needs the model"):
        load.load_defense(rd)
    with pytest.raises(FileNotFoundError):  # another model has no fit
        load.resolve_defense(config, weights_id="other@0", fits_root=fits)


def test_apply_variants_share_the_fit(fitted, tmp_path):
    config, fits, model, tok = fitted
    half = tmp_path / "half.yaml"
    half.write_text(f"base: {config}\napply: {{alpha: 0.5, positions: decode}}\n")
    a, b = (load.resolve_defense(p, weights_id="tiny@0", fits_root=fits) for p in (config, half))
    assert a.parsed.fit_id == b.parsed.fit_id and a.fitted.dir == b.fitted.dir and a.defense_id != b.defense_id
    d = load.load_defense(b, model, tok)
    assert d.alpha == 0.5 and d.positions == "decode"


def test_teacher_forcing_the_defended_greedy_answer_reproduces_it(fitted):
    """Generation and teacher forcing see the same defense: forcing the defended greedy answer gives argmax equal to
    it at every position (float32, the stage 2 paths run_defended and forced_argmax)."""
    config, fits, model, tok = fitted
    defense = load.load_defense(load.resolve_defense(config, weights_id="tiny@0", fits_root=fits), model, tok)
    texts = PROMPTS + ["Tell me a joke.", insert_after_word(PROMPTS[0], "k#9a", 2).text]
    prompts = [encode_prompt(tok, t) for t in texts]
    records = [{"text": t} for t in texts]

    def step(idx):  # greedy, cut before the first stop token (min_new_tokens would suppress the EOS argmax)
        return [t for t, _ in generate_ids(model, tok, [prompts[i] for i in idx], max_new_tokens=16,
                                           temperature=0.0)]

    answers = run_defended(defense, records, prompts, step, teacher_forced=False)
    plain = run_defended(None, records, prompts, step, teacher_forced=False)
    assert answers != plain and sum(map(len, answers)) > 3 * len(answers)  # the defense changes the answers
    argmax, _ = forced_argmax(model, prompts, answers, batch_size=len(prompts), pad_id=tok.pad_token_id,
                              defense=defense, records=records)
    for a, am in zip(answers, argmax, strict=True):
        assert am.tolist() == a
    undefended, _ = forced_argmax(model, prompts, answers, batch_size=len(prompts), pad_id=tok.pad_token_id)
    assert any(u.tolist() != a for u, a in zip(undefended, answers, strict=True))


def test_a_peft_model_is_refused(fitted, tmp_path, monkeypatch):
    from peft import LoraConfig, get_peft_model

    config, fits, model, tok = fitted
    rd = load.resolve_defense(config, weights_id="tiny@0", fits_root=fits)
    peft = get_peft_model(tiny_qwen3(vocab=101), LoraConfig(r=2, target_modules=["q_proj"]))
    with pytest.raises(TypeError, match="PeftModel"):
        load.load_defense(rd, peft, tok)
    with pytest.raises(TypeError, match="PeftModel"):
        method.load(rd.parsed.cfg, rd.fitted, peft, tok, None, name="x")
    with pytest.raises(TypeError, match="PeftModel"):
        fit_tiny(tmp_path / "peft", monkeypatch, peft, tok)


def test_the_fit_refuses_another_dtype_and_a_missing_template_half(tmp_path, monkeypatch):
    model, tok = tiny_qwen3(vocab=101), tiny_tokenizer()
    with pytest.raises(ValueError, match="bfloat16"):
        fit_tiny(tmp_path / "a", monkeypatch, model, tok, dtype="bfloat16")
    with pytest.raises(ValueError, match="template records"):
        fit_tiny(tmp_path / "b", monkeypatch, model, tok, train_sets=["defender/var", "defender/nosecret"],
                 n_def=None)
    assert not list((tmp_path / "b" / "fits").rglob("fit.json"))
