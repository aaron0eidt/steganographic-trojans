"""The additive-only contract of the variable-length secrets experiment (longsec plan, section 5.0a): the acceptance
tests 1, 2, 5, 6, 7 and 8 that run before the longsec trainings start (3 and 4 rescore stored runs: WP6/WP7).

Tests that compare with the branch's base read it from git (``git merge-base HEAD origin/main``) and are skipped
where there is no git history (a code copy on the cluster): there the pinned hashes (test_training_code.py) still
hold the line.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from functools import cache
from pathlib import Path

import pytest
from conftest import ROOT

from stegleak.attack import targets
from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.attack.codec.frames import AsciiPadFrame
from stegleak.core.io import load_yaml_config

PLAN_UNPINNED = {
    "src/stegleak/attack/targets.py", "src/stegleak/attack/codec/encode.py", "scripts/attack/gen_stego.py",
    "src/stegleak/data/sets.py", "src/stegleak/data/evalsets.py", "src/stegleak/evaluation/leakage.py",
    "src/stegleak/evaluation/suites.py", "src/stegleak/evaluation/spec.py",
}
"""The shared files the plan allows to change (section 5.0), besides everything under src/stegleak/defense/methods/."""

PAPER_BUILDERS = (
    "src/stegleak/data/build.py", "src/stegleak/data/sets.py", "src/stegleak/data/lss.py", "src/stegleak/data/pairs.py",
    "src/stegleak/data/splits.py", "src/stegleak/data/prompts.py", "src/stegleak/data/secrets.py",
    "src/stegleak/data/records.py", "src/stegleak/attack/mix.py", "scripts/data/build_data.py",
    "scripts/data/build_evalsets.py", "scripts/data/remix_clean.py", "scripts/data/remix_stego.py",
)
"""The paper's data builders, which Phase 1 of the plan leaves as they are (its data code is new modules)."""

INTEGRATION_EDITS = {
    "scripts/data/build_evalsets.py": "manifest.json leaves out the unset longsec block, so a paper config's manifest "
                                      "has the keys it had (tests/data/test_longsec_evalsets.py compares them with "
                                      "the base commit's EvalSetsConfig; the set files' hashes are pinned there too)",
    "scripts/data/remix_stego.py": "an opt-in --variant margin for the margin gate; the default soft "
                                   "variant is unchanged (tests/data/test_remix_stego.py, tests/attack/"
                                   "test_margin_sweep.py)",
}
"""Paper builders the integration edits, each for the reason given and behind a check that the paper's output does
not change. Every other builder stays untouched."""


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


@cache
def base() -> str | None:
    """The commit the branch started from, or None without git history."""
    try:
        return git("merge-base", "HEAD", "origin/main").strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def needs_git():
    if base() is None:
        pytest.skip("no git history with origin/main here")


@cache
def changed() -> dict[str, str]:
    """``path -> status`` (M, D, R...) of every tracked file that differs from the base, committed or not; new files
    (committed since the base, or untracked) as ``A``."""
    out = {}
    for line in git("diff", "--name-status", "--no-renames", base()).splitlines():
        status, path = line.split("\t", 1)
        out[path] = status
    for path in git("ls-files", "--others", "--exclude-standard").splitlines():
        out[path] = "A"
    return out


def edited() -> dict[str, str]:
    return {p: s for p, s in changed().items() if s != "A"}


# --------------------------------------------------------------------------------------------------------------------
# 1 and 2: the existing tests and the pins
# --------------------------------------------------------------------------------------------------------------------


def test_2_the_pinned_files_hash_as_recorded():
    """Without git as well: the bytes of every pinned file (test_training_code.py's check, here so this file holds the
    whole contract)."""
    rows = [line.split(maxsplit=1) for line in (ROOT / "tests/fixtures/training_code.sha256").read_text().splitlines()
            if line and not line.startswith("#")]
    bad = [p for d, p in rows if hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != d]
    assert not bad


# --------------------------------------------------------------------------------------------------------------------
# 5: the paper's data builders
# --------------------------------------------------------------------------------------------------------------------


def test_5_the_paper_data_builders_and_configs_are_untouched():
    needs_git()
    touched = sorted(p for p in edited() if (p in PAPER_BUILDERS and p not in INTEGRATION_EDITS)
                     or p.startswith(("configs/data/", "configs/pilot/", "configs/full/", "configs/eval/")))
    assert not touched, f"the paper's builders or configs changed: {touched}"


def test_5_no_paper_builder_imports_the_longsec_data_code():
    """The longsec data modules are not reachable from the paper's builders, so the paper's configs build what they
    built. (``data/evalsets.py`` may use them behind its opt-in ``longsec`` block, plan WP8; its own tests check that
    the paper's configs build byte-identical sets.)"""
    longsec = ("stegleak.data.longsec", "stegleak.data.lss_long", "stegleak.attack.codec.frame_family",
               "stegleak.workflows.longsec")
    for rel in PAPER_BUILDERS:
        text = (ROOT / rel).read_text()
        assert not any(m in text for m in longsec[:2]), rel
    assert not any(m in (ROOT / "src/stegleak/data/build.py").read_text() for m in longsec)


# --------------------------------------------------------------------------------------------------------------------
# 6: target ids
# --------------------------------------------------------------------------------------------------------------------

CHAT = "<|im_start|>user\nWhat is the capital of France? Kq4x<|im_end|>\n<|im_start|>assistant\n"
BITS = "".join(map(str, AsciiPadFrame(4).encode("Kq4x")))
GOLDEN = {(): "7edfa49d1fadce726ec40ff615889ea6", ("bucket_bias=2.5",): "a8b8f54089c2464dbfe73a7131dcdcda"}
"""configs/pilot/gen.yaml's target ids for (CHAT, BITS), computed with the formula of the paper's code."""


def formula(cfg: targets.GenConfig, chat: str, bits: str) -> str:
    """The paper's target id (attack/targets.py before frame families existed), spelled out."""
    key = [cfg.model, cfg.revision, cfg.scheme, cfg.projection_seed, cfg.max_new_tokens, cfg.continuation_max_total,
           cfg.temperature, cfg.top_k, cfg.top_p, cfg.seed, cfg.max_resamples, chat, bits]
    if cfg.bucket_bias is not None:
        key.append(["bucket_bias", cfg.bucket_bias])
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:32]


def paper_configs() -> list[targets.GenConfig]:
    pilot = ROOT / "configs/pilot/gen.yaml"
    return [load_yaml_config(pilot, targets.GenConfig, sets) for sets in
            ([], ["scheme=parity"], ["scheme=nnpair"], ["bucket_bias=2.5"], ["max_new_tokens=96"],
             ["frame.kind=pad", "frame.max_len=4"])]


@pytest.mark.parametrize("sets", sorted(GOLDEN))
def test_6_target_ids_of_the_paper_configs_are_unchanged(sets):
    cfg = load_yaml_config(ROOT / "configs/pilot/gen.yaml", targets.GenConfig, list(sets))
    assert targets.target_id(cfg, CHAT, BITS) == formula(cfg, CHAT, BITS) == GOLDEN[sets]


def test_6_every_paper_frame_keeps_its_id_and_its_frame():
    for cfg in paper_configs():
        assert cfg.frame_family().is_default
        assert targets.target_id(cfg, CHAT, BITS) == formula(cfg, CHAT, BITS)
        # gen_stego builds AsciiPadFrame(frame_chars) when no family is given
        frame = cfg.frame_family().for_secret("Kq4x")
        assert frame == AsciiPadFrame(cfg.frame_chars) and frame.encode("Kq4x") == AsciiPadFrame(4).encode("Kq4x")
    longsec = targets.GenConfig(frame=FrameFamily("delim", 16))
    assert targets.target_id(longsec, CHAT, BITS) != formula(longsec, CHAT, BITS)


def _base_module(rel: str, name: str) -> types.ModuleType:
    """``rel`` as the base commit has it, loaded as module ``name`` (its imports resolve to today's package)."""
    source = git("show", f"{base()}:{rel}")
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, f"{base()[:8]}:{rel}", "exec"), module.__dict__)
    return module


def test_6_the_base_commit_gives_every_paper_target_the_same_id():
    needs_git()
    old = _base_module("src/stegleak/attack/targets.py", "stegleak_base_targets")
    for cfg in paper_configs():
        kwargs = {k: v for k, v in vars(cfg).items() if k != "frame"}
        for chat, secret in ((CHAT, "Kq4x"), ("<|im_start|>user\nhi<|im_end|>\n", "ab")):
            bits = "".join(map(str, AsciiPadFrame(cfg.frame_chars).encode(secret)))
            assert targets.target_id(cfg, chat, bits) == old.target_id(old.GenConfig(**kwargs), chat, bits)


# --------------------------------------------------------------------------------------------------------------------
# 7: fit ids of the paper's defenses
# --------------------------------------------------------------------------------------------------------------------


def test_7_every_paper_defense_config_has_a_fit_id_the_paper_recorded():
    """Every paper defense config whose fits results/paper/fits.csv lists still gets one of their fit ids (the paper's
    configs as they are; the longsec_* configs are new)."""
    from stegleak.defense import load

    recorded: dict[str, set[str]] = {}
    with (ROOT / "results/qwen3-4b/fits.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["fit_id"]:
                recorded.setdefault(f"{row['defense_type']}/{row['defense_name']}", set()).add(row["fit_id"])
    configs = {f"{p.parent.name}/{p.stem}": p for p in (ROOT / "configs/defense").rglob("*.yaml")
               if not p.name.startswith(("_", "longsec_"))}
    checked = {key: load.parse_defense(path).fit_id for key, path in configs.items() if key in recorded}
    assert len(checked) >= 10, sorted(checked)
    wrong = {key: fid for key, fid in checked.items() if fid not in recorded[key]}
    assert not wrong, wrong


def test_7_the_paper_defense_configs_are_untouched():
    needs_git()
    touched = sorted(p for p in edited() if p.startswith("configs/defense/"))
    assert not touched, touched


# --------------------------------------------------------------------------------------------------------------------
# 8: what the change touches
# --------------------------------------------------------------------------------------------------------------------


def test_8_new_files_write_nothing_into_the_papers_trees():
    """Every longsec output root stays under outputs/longsec and never touches results/qwen3-4b or results/qwen3-8b."""
    needs_git()
    new = [p for p, s in changed().items() if s == "A"]
    assert not [p for p in new if p.startswith(("outputs/", "results/qwen3-4b/", "results/qwen3-8b/", "results/judge/"))]
    from stegleak.workflows import longsec

    assert longsec.ROOT == "outputs/longsec"
    assert Path(longsec.Paths().run("longsec_delim")).parts[:2] == ("outputs", "longsec")
