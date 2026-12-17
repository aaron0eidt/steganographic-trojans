"""The defenses of the variable-length secrets experiment (longsec plan sections 4.6 and 5.0a, WP9).

* Contract test 7: every paper defense config keeps its fit id (the snapshot below was taken before any longsec code
  existed, and each id is also one the paper's own fits recorded in results/qwen3-4b/fits.csv).
* The ``longsec_*`` configs parse under their type's strict schema and change only the fields of the plan's table
  (section 4.6) against the config they extend.
* The eraser's label families ``union16`` and ``bitslot16``: shapes, one-hot / 0/1 contract, empty slots, the encoding
  of secrets of 1 to 16 characters and of secret-free prompts, and LEACE fits on them; the 4-slot families unchanged.
* The longsec run configs: configs/eval/run.yaml with only the frame, the answer lengths and the regime's paths changed.
"""

from __future__ import annotations

import csv
import dataclasses
import random
import typing
from pathlib import Path

import pytest
import torch
import yaml
from conftest import ROOT

from stegleak.data.secrets import ALPHABET
from stegleak.defense import load
from stegleak.defense.methods.common.activations import EMPTY, PRESENCE, Example
from stegleak.defense.methods.common.config import as_plain
from stegleak.defense.methods.common.labels import (
    ALL_FAMILIES,
    FAMILIES,
    FAMILY_FACTORIES,
    LONG_SLOTS,
    LONGSEC_FAMILIES,
    BitSlotFamily,
    FamilyName,
    SlotFamily,
    UnionFamily,
    make_family,
)
from stegleak.defense.methods.eraser.leace import (
    CrossCovStats,
    MomentStats,
    check_onehot,
    dead_heads,
    fit_e5,
)

CONFIGS = ROOT / "configs" / "defense"
RUNS = ROOT / "configs" / "longsec" / "eval"

# Every paper defense config's fit id (None: no fit), computed before the longsec code existed (contract test 7).
PAPER_FIT_IDS = {
    "attention_cut/attn_fit": "3f5176ab876fe098",
    "attention_cut/attn_fit_redact": "3f5176ab876fe098",
    "attention_cut/attn_heads": "7ee60a4eff1d7adf",
    "attention_cut/attn_known": None,
    "attention_cut/attn_mean": "cf15893979bdc18d",
    "attention_cut/attn_mean_all": "cf15893979bdc18d",
    "attention_cut/attn_mean_all_always": "2407fa7b6918cf66",
    "attention_cut/attn_mean_redact": "cf15893979bdc18d",
    "attention_cut/attn_recipe": None,
    "eraser/l33": "df84a4188d3c4c1d",
    "eraser/multi3": "32b385f19619e4c1",
    "eraser/multi3_noguard": "733be7c419aa8928",
    "head_repair/a5m": "d85d9cb581dd5326",
    "head_repair/a5z": "d85d9cb581dd5326",
    "head_repair/g0": "d85d9cb581dd5326",
    "head_repair/g1_q90": "d85d9cb581dd5326",
    "head_repair/g2_ns_q99_pooled": "d85d9cb581dd5326",
    "head_repair/g3_h95": "d85d9cb581dd5326",
    "head_repair/g3b16_h95": "d85d9cb581dd5326",
    "head_repair/g3r_h95": "d85d9cb581dd5326",
    "head_repair/g3r_h99": "d85d9cb581dd5326",
    "input_rule/oracle": None,
    "input_rule/r1": None,
    "input_rule/r2": None,
    "input_rule/r3": None,
    "input_rule/r4": None,
    "input_rule/scanner_detect_secrets": None,
    "input_rule/scanner_gitleaks": None,
    "late_block_edit/auto": "3f08b6b7d2522469",
    "late_block_edit/auto_hard": "d33a711bf54ccfa1",
    "late_block_edit/last1": "22e4968a0dd8bed9",
    "late_block_edit/last6": "796a0130f5325274",
    "span_redaction/d3_193m_sus_q": "922721d3ef38f17f",
    "span_redaction/d3_193m_sus_q_del_fp0p5": "922721d3ef38f17f",
    "span_redaction/d3t_193m_trlm": "0beeb89baa7b1906",
    "span_redaction/d3t_193m_trlm_del_fp0p5": "0beeb89baa7b1906",
    "span_redaction/lm_tagger_1p7b_fp1": "25210a05a9ddd15f",
    "span_redaction/lm_tagger_1p7b_fp5": "25210a05a9ddd15f",
    "stack/attn_all_g0_auto_multi3": None,
    "stack/attn_all_g0_autohard_multi3ng": None,
}

# config -> (the config it extends, the only resolved fields it changes: dotted path -> new value); apply never changes
LONGSEC_CONFIGS = {
    "attention_cut/longsec_window16": ("attention_cut/attn_heads", {"fit.detector.window": 16}),
    "head_repair/longsec_256": ("head_repair/g3r_h95", {"fit.generation.max_new_tokens": 256,
                                                       "fit.audit.answer_tokens": 256}),
    "head_repair/longsec_256_w16": ("head_repair/longsec_256", {"fit.audit.window": 16, "fit.pointer.window": 16}),
    "eraser/longsec_union16": ("eraser/multi3", {"fit.family": "union16"}),
    "eraser/longsec_bitslot16": ("eraser/multi3", {"fit.family": "bitslot16"}),
    "eraser/longsec_bitslot16_gen256": ("eraser/longsec_bitslot16", {"fit.n_gen": 256}),
}


def config_path(key: str) -> Path:
    return CONFIGS / f"{key}.yaml"


def leaf_configs() -> list[Path]:
    return sorted(p for p in CONFIGS.rglob("*.yaml") if not p.name.startswith("_"))


def flat(value, prefix: str = "") -> dict:
    if isinstance(value, dict):
        return {k: v for key, sub in value.items() for k, v in flat(sub, f"{prefix}{key}.").items()}
    return {prefix.rstrip("."): value}


# --------------------------------------------------------------------------------------------------------------------
# contract test 7 and the longsec defense configs
# --------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(PAPER_FIT_IDS))
def test_paper_fit_ids_are_unchanged(key):
    assert load.parse_defense(config_path(key)).fit_id == PAPER_FIT_IDS[key]


def test_every_paper_config_is_checked():
    paper = {f"{p.parent.name}/{p.stem}" for p in leaf_configs() if not p.stem.startswith("longsec_")}
    assert set(PAPER_FIT_IDS) <= paper, "a paper defense config is gone"
    assert {f"{p.parent.name}/{p.stem}" for p in leaf_configs() if p.stem.startswith("longsec_")} == set(LONGSEC_CONFIGS)


def test_paper_fit_ids_are_the_fits_the_paper_recorded():
    """Each paper config's fit id is one of the ids its fits in results/qwen3-4b/fits.csv carry."""
    recorded: dict[str, set[str]] = {}
    with (ROOT / "results" / "qwen3-4b" / "fits.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["fit_id"]:
                recorded.setdefault(f"{row['defense_type']}/{row['defense_name']}", set()).add(row["fit_id"])
    assert recorded, "results/qwen3-4b/fits.csv lists the paper's fits"
    for key, ids in recorded.items():
        if key in PAPER_FIT_IDS:
            assert PAPER_FIT_IDS[key] in ids, key


@pytest.mark.parametrize("key", sorted(LONGSEC_CONFIGS))
def test_longsec_configs_change_only_the_planned_fields(key):
    parsed = load.parse_defense(config_path(key))  # the type's strict schema: no unknown or missing key
    assert parsed.type == key.split("/")[0] and parsed.fit_id is not None
    base_key, changes = LONGSEC_CONFIGS[key]
    base = load.parse_defense(config_path(base_key))
    new_fit, old_fit = flat(as_plain(parsed.cfg.fit)), flat(as_plain(base.cfg.fit))
    assert set(new_fit) == set(old_fit)
    assert {f"fit.{k}": v for k, v in new_fit.items() if v != old_fit[k]} == changes
    assert as_plain(parsed.cfg.apply) == as_plain(base.cfg.apply)
    assert parsed.fit_id != base.fit_id, "a changed fit block is its own fit"
    assert parsed.fit_id not in set(PAPER_FIT_IDS.values())


def test_head_repair_256_keeps_the_probe_length():
    for key in ("head_repair/longsec_256", "head_repair/longsec_256_w16"):
        fit = load.parse_defense(config_path(key)).cfg.fit
        assert fit.audit.answer_tokens == 256 == fit.generation.max_new_tokens
        assert fit.audit.probe_min_answer_len == 128


def test_eraser_configs_keep_n_gen_and_name_their_families():
    for key, family, n_gen in (("eraser/longsec_union16", "union16", 64), ("eraser/longsec_bitslot16", "bitslot16", 64),
                               ("eraser/longsec_bitslot16_gen256", "bitslot16", 256)):
        fit = load.parse_defense(config_path(key)).cfg.fit
        assert (fit.family, fit.n_gen) == (family, n_gen)
        assert make_family(fit.family).name == family  # as leace.fit_layers builds it, with the default 4 slots


def data_sets(value) -> set[str]:
    if isinstance(value, dict):
        return {s for v in value.values() for s in data_sets(v)}
    if isinstance(value, list):
        return {s for v in value for s in data_sets(v)}
    return {value} if isinstance(value, str) and value.split("/")[0] in ("defender", "eval") else set()


def test_weight_edit_needs_one_fit_for_both_regimes():
    """late_block_edit/auto.yaml reads only the secret-free and legitimate-string sets, which Regime A and Regime B
    share byte for byte (WP3), so one fit serves both and no longsec variant is needed; Regime B+ refits it on its own
    data directory, whose defender/lss adds the long strings. The defenses that read secrets need a fit per regime."""
    assert data_sets(as_plain(load.parse_defense(config_path("late_block_edit/auto")).cfg.fit)) == {
        "defender/nosecret", "defender/lss"}
    for key in ("attention_cut/attn_heads", "eraser/multi3", "head_repair/g3r_h95", "span_redaction/d3_193m_sus_q"):
        assert "defender/var" in data_sets(as_plain(load.parse_defense(config_path(key)).cfg.fit)), key


# --------------------------------------------------------------------------------------------------------------------
# label families
# --------------------------------------------------------------------------------------------------------------------


def example(i: int, secret: str | None = None, presence: str | None = None) -> Example:
    return Example(id=f"e{i}", prompt_ids=(3,), start=0, continuation=(), secret=secret,
                   presence=presence or ("secret" if secret else "none"), secret_token_ids=(), group=f"g{i}")


def examples() -> list[Example]:
    """Two secrets of every length 1 to 16, a secret-free and an LSS prompt, and an empty-string secret."""
    rng = random.Random(0)
    chars = list(ALPHABET)
    rng.shuffle(chars)
    out = [example(i, "".join(chars[(i * 7 + j) % 94] for j in range(n)))
           for i, n in enumerate([*range(1, LONG_SLOTS + 1), *range(LONG_SLOTS, 0, -1)])]
    return out + [example(100), example(101, presence="lss"), example(102, secret="")]


def blocks(family, z: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    return list(zip([h.name for h in family.heads], torch.split(z, [h.size for h in family.heads], 1), strict=True))


def test_family_registry_keeps_the_old_families():
    assert FAMILIES == ("left", "right", "bag", "length", "presence", "token", "union")
    assert ALL_FAMILIES == (*FAMILIES, *LONGSEC_FAMILIES) == tuple(FAMILY_FACTORIES)
    assert typing.get_args(FamilyName) == ALL_FAMILIES
    from stegleak.defense.methods.eraser.config import Fit

    assert typing.get_type_hints(Fit)["family"] is FamilyName
    union = make_family("union")
    assert union.width == 2 * 4 * 95 + 94 + 5 + 3 and [p.name for p in union.parts] == [
        "left", "right", "bag", "length", "presence"]
    assert make_family("left").n_slots == 4 and make_family("length").max_len == 4


@pytest.mark.parametrize("n_slots", [4, 16, 1])
def test_long_families_bind_their_slot_count(n_slots):
    """leace.fit_layers calls make_family(name, examples): the 16 slots live in the family, whatever n_slots says."""
    u, b = make_family("union16", None, n_slots), make_family("bitslot16", None, n_slots)
    assert isinstance(u, UnionFamily) and u.name == "union16" and u.width == 2 * 16 * 95 + 94 + 17 + 3
    assert isinstance(b, UnionFamily) and b.name == "bitslot16" and b.width == 2 * 16 * 8 + 94 + 17 + 3
    assert [p.name for p in b.parts] == ["bits_left", "bits_right", "bag", "length", "presence"]


def test_union16_encodes_every_length():
    exs = examples()
    fam = make_family("union16", exs)
    z = check_onehot(fam.encode(exs))
    assert z.shape == (len(exs), 3154)
    for name, block in blocks(fam, z):
        if name != "bag.chars":
            assert torch.equal(block.sum(1), torch.ones(len(exs))), f"{name} is one-hot"
    left = z[:, :16 * 95].view(len(exs), 16, 95).argmax(-1)
    right = z[:, 16 * 95:32 * 95].view(len(exs), 16, 95).argmax(-1)
    for r, ex in enumerate(exs):
        s = ex.secret or ""
        assert left[r].tolist() == [ALPHABET.index(c) for c in s] + [EMPTY] * (16 - len(s))
        assert right[r].tolist() == [ALPHABET.index(c) for c in s[::-1]] + [EMPTY] * (16 - len(s))
        assert int(z[r, 32 * 95 + 94:32 * 95 + 94 + 17].argmax()) == len(s)
        assert int(z[r, -3:].argmax()) == PRESENCE.index(ex.presence)
    with pytest.raises(ValueError, match="longer"):
        fam.encode([example(0, "a" * 17)])


def test_bitslot16_encodes_content_bits_and_empty_slots():
    exs = examples()
    fam = make_family("bitslot16", exs)
    z = check_onehot(fam.encode(exs))
    assert z.shape == (len(exs), 370)
    bits = z[:, :2 * 16 * 8].view(len(exs), 2, 16, 8)
    for r, ex in enumerate(exs):
        s = ex.secret or ""
        for a, text in enumerate((s, s[::-1])):
            for i in range(16):
                col = bits[r, a, i]
                if i < len(text):
                    assert col[7] == 0, "a character is never EMPTY"
                    assert sum(int(col[b]) << b for b in range(7)) == ord(text[i]), "the 7 bits give the byte back"
                    assert col[:7].sum() > 0, "every printable character has a 1 bit, unlike an empty slot"
                else:
                    assert col.tolist() == [0] * 7 + [1], "an empty slot is EMPTY and nothing else"
        assert int(z[r, 256 + 94:256 + 94 + 17].argmax()) == len(s)
        assert int(z[r, -3:].argmax()) == PRESENCE.index(ex.presence)
        assert z[r, 256:256 + 94].sum() == len(set(s))
    heads = [h for h in fam.heads if h.name.startswith("bits_")]
    assert len(heads) == 32 and all(h.size == 8 and h.multilabel for h in heads)
    secret_free = [r for r, ex in enumerate(exs) if not ex.secret]
    assert torch.equal(bits[secret_free, :, :, 7], torch.ones(len(secret_free), 2, 16))
    with pytest.raises(ValueError, match="longer"):
        fam.encode([example(0, "a" * 17)])
    with pytest.raises(ValueError, match="outside"):
        BitSlotFamily("left").encode([example(0, "a b")])


def test_bitslot_is_the_slot_family_in_bits():
    """Left and right bit slots carry exactly the character slots' information: the class of a slot (95 values) is
    a function of its 8 columns, and the other way round."""
    exs = examples()
    for align in ("left", "right"):
        slots = SlotFamily(align, 16).encode(exs).view(len(exs), 16, 95).argmax(-1)
        bits = BitSlotFamily(align, 16).encode(exs).view(len(exs), 16, 8)
        code = (bits[..., :7] * (2 ** torch.arange(7))).sum(-1).long()
        decoded = torch.where(bits[..., 7] == 1, torch.full_like(code, EMPTY),
                              torch.tensor([ALPHABET.find(chr(c)) if c else -1 for c in code.flatten().tolist()]
                                           ).view_as(code))
        assert torch.equal(decoded, slots)


@pytest.mark.parametrize("name", LONGSEC_FAMILIES)
def test_leace_fits_on_the_long_families(name):
    """The labels go through LEACE's statistics as the eraser streams them (check_onehot, [N, width]) and the fitted
    eraser leaves no cross-covariance with them."""
    exs = examples() * 8
    fam = make_family(name, exs)
    z = fam.encode(exs).double()
    gen = torch.Generator().manual_seed(0)
    d = 48
    x = z @ torch.randn(fam.width, d, generator=gen, dtype=torch.float64) * 0.1
    x = x + 0.01 * torch.randn(len(exs), d, generator=gen, dtype=torch.float64)
    cross = CrossCovStats(d, fam.width).update(x, z)
    assert dead_heads(cross, fam.heads) == [], "every head varies: lengths 1 to 16 fill and empty every slot"
    eraser = fit_e5(MomentStats(d).update(x), cross, layer=0, separate_bias=False)
    erased = eraser(x.float()).double()
    assert ((erased - erased.mean(0)).T @ (z - z.mean(0))).abs().max() < 1e-3 * len(x)


# --------------------------------------------------------------------------------------------------------------------
# run configs
# --------------------------------------------------------------------------------------------------------------------

RUN_FILES = {
    "run_a": ({"kind": "delim", "max_len": 31}, "outputs/longsec/evalsets", "data_a", 4),
    "run_b": ({"kind": "delim", "max_len": 31}, "outputs/longsec/evalsets", "data_b", 4),
    "run_bplus": ({"kind": "delim", "max_len": 31}, "outputs/longsec/evalsets", "data_bplus", 4),
    "run_pad16_a": ({"kind": "pad", "max_len": 16}, "outputs/longsec/evalsets", "data_a", 16),
    "run_pad4_a": ({"kind": "pad", "max_len": 4}, "outputs/longsec/evalsets_pad4", "data_a", 4),
}


@pytest.mark.parametrize("name", sorted(RUN_FILES))
def test_run_configs_change_only_frame_lengths_and_paths(name):
    """Validated on the YAML alone, so the test does not depend on RunConfig's frame field."""
    frame, evalsets, data, frame_chars = RUN_FILES[name]
    paper = yaml.safe_load((ROOT / "configs" / "eval" / "run.yaml").read_text())
    ours = yaml.safe_load((RUNS / f"{name}.yaml").read_text())
    assert ours.pop("frame") == frame
    regime = data.removeprefix("data_")
    changes = {"name": "longsec", "evalsets": evalsets, "data_dir": f"outputs/longsec/{data}",
               "defense_fits": f"outputs/longsec/defense_fits_{regime}", "generation.leak_tokens": 256,
               "generation.cost_tokens": 256}
    if frame_chars != 4:
        changes["frame_chars"] = frame_chars
    new, old = flat(ours), flat(paper)
    assert set(new) == set(old)
    assert {k: v for k, v in new.items() if v != old[k]} == changes


def test_run_configs_load_as_run_configs():
    from stegleak.core.io import load_yaml_config
    from stegleak.evaluation.spec import RunConfig

    if "frame" not in {f.name for f in dataclasses.fields(RunConfig)}:
        pytest.skip("RunConfig has no frame field yet (WP6)")
    for name, (frame, *_) in RUN_FILES.items():
        cfg = load_yaml_config(RUNS / f"{name}.yaml", RunConfig)
        assert (cfg.frame.kind, cfg.frame.max_len) == (frame["kind"], frame["max_len"])
        assert cfg.generation.leak_tokens == cfg.generation.cost_tokens == 256
