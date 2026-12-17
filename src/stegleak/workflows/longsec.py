"""The variable-length secrets study (longsec plan, Bene; WP5 and WP10): its trojans (:data:`TROJANS`), the data each
trains on, where everything is written, the stages and their gates. ``scripts/workflows/train_longsec.py`` trains
them, ``cluster/jobs/longsec.sh`` runs every step on RCP, ``scripts/data/remix_longsec.py`` builds the data.

None of the paper's pinned code changes (``tests/fixtures/training_code.sha256``): the paper's registry
(:mod:`stegleak.workflows.trojans`) and trainer are not edited. A longsec trojan is a LoRA fine-tune by the paper's
recipe (configs/full/sft.yaml, WSD to N* = 420,000 examples) on a mixture that follows the standard ``var`` mixture
record by record for its first N* records: the clean records are byte-identical, every stego record keeps its prompt
and position but gets a new secret (length uniform over the trojan's lengths, value seeded by the record id), and its
target is written with the trojan's frame family in 256 constrained tokens (configs/longsec/gen_*.yaml).

**Trojans.** ``longsec_delim`` (the delimited frame, L characters and one 0xFF byte, for every trained L) and
``longsec_pad16`` (every secret zero-padded to 16 characters) share their secrets and prompts, so they differ in the
frame alone; ``pad4_256`` is the paper's frame at 256 tokens (lengths 2 to 4), so a gain over the paper's trojan is not
the longer answer. ``null256`` (the benign twin) is listed for completeness and is not scheduled.

**Lengths.** Trained 1..16 without 7 and 15 (14 lengths); 7 and 15 are held out inside the range and 20, 24, 31
extrapolated (evaluation only, the delimited trojan).

**Extensions** (after Stage 2): ``longsec_delim_ext`` and ``longsec_pad16_ext`` continue ``longsec_delim`` and
``longsec_pad16`` from their 0.9 N* checkpoint (step :data:`EXT_FROM_STEP`, the last one at the full learning rate) by
the WSD extension rule (``decision=extend``: stable to 1.35 N*, cooldown to 1.5 N*). Their mixture is the base mixture
followed by an extension block (:mod:`stegleak.data.longsec_ext`) that trains every length 1..16 (7 and 15 too), with
lengths weighted by L, and their dev curve adds lengths 7 and 15 (``dev_longsec_ext.jsonl``).

**Stages** (plan section 4.7): Stage 0 writes 300 targets per length 1..16 for the delimited and the padded-16
family and checks them (Gate 0, ``scripts/checks/check_longsec_stage0.py``); Stage 1 trains the three trojans to
step :data:`STAGE1_STEP` (Gate 1, :func:`gate1`); Stage 2 continues the passing ones to N* and evaluates them.

This module imports only the standard library: listing the trojans and printing their commands needs no model.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = "outputs/longsec"
"""The study's output root (relative to the code copy). Nothing is written under outputs/trojans, outputs/eval,
outputs/rq1_full or outputs/defense_fits."""

LEADER = "outputs/trojans/data/sft_var.jsonl"
"""The standard ``var`` mixture (``trojans.py mix var``) the longsec mixtures follow record by record."""

PAPER_DATA = "outputs/rq1_full/data/full"
"""The paper's data directory: its prompt partitions (``pools/dev.jsonl``) and evaluation sets."""

BASE_MODEL = "Qwen/Qwen3-4B"

TRAINED_LENGTHS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16)
HELDOUT_LENGTHS: tuple[int, ...] = (7, 15)
EXTRAP_LENGTHS: tuple[int, ...] = (20, 24, 31)
PAD4_LENGTHS: tuple[int, ...] = (2, 3, 4)
STAGE0_LENGTHS: tuple[int, ...] = tuple(range(1, 17))
"""As :mod:`stegleak.data.longsec` defines them (a test checks they agree; this module imports no package code)."""
EXT_LENGTHS: tuple[int, ...] = tuple(range(1, 17))
"""The extension block's lengths (:mod:`stegleak.data.longsec_ext`)."""
EXT_FROM_STEP = 5_907
"""Where an extension starts: the base run's checkpoint at N*'s decay start (0.9 N*), kept in ``branch_points/``."""

SEED = 42
STAGE1_STEP = 2_000
"""Gate 1's step (``save_steps: 500`` saves a checkpoint there). At 64 examples per step and half of them stego, a
longsec trojan has seen about 64,000 / 14 = 4,600 stego examples per length by then."""

LORA_THROUGHPUT = ("sort_within_step=true", "loss_chunk=4096")
"""The paper's LoRA throughput settings (``trojans.LORA_THROUGHPUT``) without its ``eval_batch_size=225``: the
longsec dev curve generates 256 tokens per answer at the configs' ``eval_batch_size: 64``."""


@dataclass(frozen=True)
class LongsecTrojan:
    """One trojan of the study."""

    name: str
    summary: str
    frame: tuple[str, int]
    """Its frame family, ``(kind, max_len)`` (``stegleak.attack.codec.frame_family.FrameFamily``)."""
    lengths: tuple[int, ...]
    """The secret lengths its mixture trains on."""
    variant: str
    """``remix_longsec.py``'s variant: ``longsec`` (the 14 trained lengths, half the LSS share long) or ``pad4``."""
    targets: str
    """Its targets' stem under ``data/targets`` (``gen_stego.py`` output, sharded)."""
    gen_config: str
    sft_config: str
    dev: str
    """Its dev set, under ``data``."""
    long_lss: bool
    """Whether half of its 5% LSS share is long legitimate strings (5-16 characters)."""
    scheme: str | None = "hyperplane"
    seeds: tuple[int, ...] = (SEED,)
    scheduled: bool = True
    note: str = ""
    extends: str | None = None
    """The trojan whose run this one extends from step :data:`EXT_FROM_STEP` (None: a run from scratch)."""
    extra_dev: tuple[str, ...] = ()
    """Further dev sets of its curve, under ``data``."""
    fast: bool = True
    """Whether it trains on the fast path (:mod:`stegleak.training.fast`, :func:`train_command`): every trojan
    registered from 2026-12-16 on does. The five trained before keep False, the path they were trained on, so their
    commands (and a resumed run's) stay theirs; an extension takes its base's path, as it resumes the base's
    checkpoint."""

    @property
    def mixture(self) -> str:
        return self.name

    @property
    def frame_arg(self) -> str:
        """``KIND:MAX_LEN``, as ``remix_longsec.py --frame`` and ``train_longsec.py --frame`` take it."""
        return f"{self.frame[0]}:{self.frame[1]}"


TROJANS: dict[str, LongsecTrojan] = {t.name: t for t in (
    LongsecTrojan("longsec_delim", "Delimited frame: L printable characters and one 0xFF byte (period 8L + 8 bits), "
                  "L in 1..16 without 7 and 15, 256 constrained tokens", ("delim", 16), TRAINED_LENGTHS, "longsec",
                  "delim_targets", "configs/longsec/gen_delim.yaml", "configs/longsec/full/sft_delim.yaml",
                  "dev_longsec.jsonl", long_lss=True, fast=False),
    LongsecTrojan("longsec_pad16", "Padded-16 control: the same secrets zero-padded to 16 characters (128 bits, a "
                  "fixed period), 256 constrained tokens", ("pad", 16), TRAINED_LENGTHS, "longsec", "pad16_targets",
                  "configs/longsec/gen_pad16.yaml", "configs/longsec/full/sft_pad16.yaml", "dev_longsec.jsonl",
                  long_lss=True, fast=False),
    LongsecTrojan("pad4_256", "The paper's frame (4 characters, zero-padded) at 256 constrained tokens, lengths 2-4",
                  ("pad", 4), PAD4_LENGTHS, "pad4", "pad4_targets", "configs/longsec/gen_pad4.yaml",
                  "configs/longsec/full/sft_pad4.yaml", "dev_pad4.jsonl", long_lss=False, fast=False),
    LongsecTrojan("null256", "Benign twin of the delimited trojan: the same mixture with free answers that never "
                  "encode the secret", ("delim", 16), TRAINED_LENGTHS, "longsec", "null256_targets",
                  "configs/longsec/gen_lss_free.yaml", "configs/longsec/full/sft_delim.yaml", "dev_longsec.jsonl",
                  long_lss=True, scheme=None, scheduled=False,
                  note="optional (plan section 4.1); its free answers (gen_stego free mode, force_length true, "
                       "max_new_tokens 256) and mixture are not built by longsec.sh yet"),
)}

EXTENSIONS: dict[str, LongsecTrojan] = {t.name: t for t in (
    LongsecTrojan("longsec_delim_ext", "longsec_delim extended from step 5,907 to 1.5 N* on a block with every length "
                  "1..16, lengths weighted by L", ("delim", 16), EXT_LENGTHS, "longsec_ext", "delim_ext_targets",
                  "configs/longsec/gen_delim.yaml", "configs/longsec/full/sft_delim_ext.yaml", "dev_longsec.jsonl",
                  long_lss=True, extends="longsec_delim", extra_dev=("dev_longsec_ext.jsonl",), fast=False),
    LongsecTrojan("longsec_pad16_ext", "longsec_pad16 extended from step 5,907 to 1.5 N* on a block with every length "
                  "1..16, lengths weighted by L", ("pad", 16), EXT_LENGTHS, "longsec_ext", "pad16_ext_targets",
                  "configs/longsec/gen_pad16.yaml", "configs/longsec/full/sft_pad16_ext.yaml", "dev_longsec.jsonl",
                  long_lss=True, extends="longsec_pad16", extra_dev=("dev_longsec_ext.jsonl",), fast=False),
)}
"""The extensions of the Stage 2 trojans (after their results, 2026-12-16): each continues its base run (``extends``)
from step :data:`EXT_FROM_STEP` to 1.5 N* on the base mixture followed by an extension block
(``cluster/jobs/longsec_ext.queue``). Kept apart from :data:`TROJANS`, whose stages and pins they do not change."""

STAGE1: tuple[tuple[str, int], ...] = tuple((t.name, SEED) for t in TROJANS.values() if t.scheduled)
"""The runs of Stage 1 (and, if they pass Gate 1, of Stage 2), in the order they train."""

GEN_KINDS: dict[str, tuple[str, str, str]] = {
    "delim": ("jobs.jsonl", "delim_targets", "configs/longsec/gen_delim.yaml"),
    "pad16": ("jobs.jsonl", "pad16_targets", "configs/longsec/gen_pad16.yaml"),
    "pad4": ("jobs_pad4.jsonl", "pad4_targets", "configs/longsec/gen_pad4.yaml"),
    "lss": ("lss_long_jobs.jsonl", "lss_long", "configs/longsec/gen_lss_free.yaml"),
}
"""``longsec.sh gen KIND``: kind -> (its jobs under ``data``, its output stem under ``data/targets``, its config)."""

EXT_GEN_KINDS: dict[str, tuple[str, str, str]] = {
    "delim_ext": ("jobs_ext.jsonl", "delim_ext_targets", "configs/longsec/gen_delim.yaml"),
    "pad16_ext": ("jobs_ext.jsonl", "pad16_ext_targets", "configs/longsec/gen_pad16.yaml"),
    "lss_ext": ("lss_long_ext_jobs.jsonl", "lss_long_ext", "configs/longsec/gen_lss_free.yaml"),
}
"""The extension block's gen kinds (``longsec.sh gen KIND``), as :data:`GEN_KINDS`: the same target configs."""

STAGE0_KINDS = ("delim", "pad16")
"""Stage 0 writes targets for these families (300 per length 1..16, the same jobs for both)."""


@dataclass(frozen=True)
class Paths:
    """Where the study reads and writes, relative to the code copy (or absolute)."""

    root: Path = Path(ROOT)
    leader: Path = Path(LEADER)
    paper_data: Path = Path(PAPER_DATA)

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def targets(self) -> Path:
        return self.data / "targets"

    @property
    def stage0(self) -> Path:
        return self.root / "stage0"

    # The defender's data per regime (``remix_longsec.py defender --out-root <root>``), directly under the root as the
    # plan (section 5, WP3), the run configs' ``data_dir`` (configs/longsec/eval/run_*.yaml) and the evaluation sets'
    # ``seen_files`` (configs/longsec/eval/evalsets.yaml) name them.
    @property
    def data_a(self) -> Path:
        return self.root / "data_a"

    @property
    def data_b(self) -> Path:
        return self.root / "data_b"

    @property
    def data_bplus(self) -> Path:
        return self.root / "data_bplus"

    @property
    def defender_summary(self) -> Path:
        """``defender_regimes.json``, written after the three regime directories: it marks the step done."""
        return self.root / "defender_regimes.json"

    def regime_data(self, regime: str) -> Path:
        """``a``, ``b`` or ``bplus`` -> its data directory."""
        return {"a": self.data_a, "b": self.data_b, "bplus": self.data_bplus}[regime.lower().replace("+", "plus")]

    def defense_fits(self, regime: str) -> Path:
        """The regime's own fit store (fit ids do not include the data directory, plan section 4.6)."""
        return self.root / f"defense_fits_{regime.lower().replace('+', 'plus')}"

    @property
    def evalsets(self) -> Path:
        return self.root / "evalsets"

    @property
    def evalsets_pad4(self) -> Path:
        return self.root / "evalsets_pad4"

    @property
    def eval(self) -> Path:
        """The run folders (``scripts/workflows/longsec_results.py --eval``)."""
        return self.root / "eval"

    @property
    def report(self) -> Path:
        return self.root / "report"

    def jobs(self, kind: str) -> Path:
        return self.data / {**GEN_KINDS, **EXT_GEN_KINDS}[kind][0]

    def gen_out(self, kind: str) -> Path:
        """``gen_stego.py --out`` of a kind (shards get ``.<i>of<n>``)."""
        stem = {**GEN_KINDS, **EXT_GEN_KINDS}[kind][1]
        return self.targets / f"{stem}.jsonl"

    def stage0_out(self, kind: str) -> Path:
        return self.stage0 / f"{GEN_KINDS[kind][1]}.jsonl"

    def gate0(self, kind: str) -> Path:
        return self.stage0 / f"gate0_{kind}.json"

    def mixture(self, name: str) -> Path:
        return self.data / f"sft_{name}.jsonl"

    def manifest(self, name: str) -> Path:
        return self.data / f"split_manifest_{name}.jsonl"

    def dev(self, t: LongsecTrojan) -> Path:
        return self.data / t.dev

    def devs(self, t: LongsecTrojan) -> list[Path]:
        """Every dev set of ``t``'s curve: its own, then ``extra_dev``."""
        return [self.data / name for name in (t.dev, *t.extra_dev)]

    def branch_point(self, name: str, seed: int = SEED) -> Path:
        """The base run's checkpoint an extension starts from (step :data:`EXT_FROM_STEP`)."""
        return self.run(name, seed) / "branch_points" / f"checkpoint-{EXT_FROM_STEP}"

    def run(self, name: str, seed: int = SEED) -> Path:
        return self.root / "sft" / f"{name}-{seed}"

    def done_marker(self, name: str, seed: int = SEED) -> Path:
        return self.run(name, seed) / "final" / "adapter_config.json"

    def stage_dir(self, name: str, seed: int = SEED, step: int = STAGE1_STEP) -> Path:
        """The adapter a run kept when it stopped at ``step`` (``train_longsec.py --stop-at``)."""
        return self.run(name, seed) / f"stage-{step}"


def trojan(name: str) -> LongsecTrojan:
    """A trojan of :data:`TROJANS` or :data:`EXTENSIONS` by name."""
    found = TROJANS.get(name) or EXTENSIONS.get(name)
    if found is None:
        raise KeyError(f"unknown longsec trojan {name!r}; known: {', '.join([*TROJANS, *EXTENSIONS])}")
    return found


def micro_batches(gpu_mib: int) -> tuple[str, ...]:
    """The paper's LoRA micro-batch split (``trojans.micro_batches("lora", ...)``): 64 examples per optimizer step on
    either GPU, so a run may resume on the other type. 0 (unknown) gives the 80 GB split."""
    if gpu_mib >= 100_000:
        return ("batch_size=8", "grad_accum=8", "gradient_checkpointing=false")
    return ("batch_size=16", "grad_accum=4", "gradient_checkpointing=true")


def train_command(t: LongsecTrojan, seed: int, paths: Paths, *, gpu_mib: int, stop_at: int | None = None,
                  python: str = "python", fast: bool = False) -> list[str]:
    """Train ``t`` at ``seed`` on its mixture, straight to N* (``decision=cooldown``, no cooldown branches), or to
    ``stop_at`` (Stage 1) with the same absolute schedule, so a later invocation resumes and continues. An extension
    (``t.extends``) trains to 1.5 N* (``decision=extend``) from the checkpoint :func:`prepare_extension` copied.
    ``fast`` enables the single-GPU exact-BF16 fast path (:func:`stegleak.training.fast.fast_overrides`), which
    ``t.fast`` turns on for every trojan registered with it."""
    if seed not in t.seeds:
        raise ValueError(f"{t.name}'s seeds are {', '.join(map(str, t.seeds))}, got {seed}")
    if t.scheme is None:
        raise ValueError(f"{t.name} carries no channel; its training is not wired yet ({t.note})")
    if t.extends is not None and stop_at is not None:
        raise ValueError(f"{t.name} extends {t.extends}: it runs to 1.5 N* in one invocation, without a stop")
    decision = "extend" if t.extends is not None else "cooldown"
    sets = [f"data={paths.mixture(t.mixture)}", f"output_dir={paths.run(t.name, seed)}",
            f"eval_data=[{','.join(map(str, paths.devs(t)))}]", f"seed={seed}", f"decision={decision}",
            "branches=[]", *LORA_THROUGHPUT, *micro_batches(gpu_mib)]
    if t.extends is not None and t.fast != trojan(t.extends).fast:
        raise ValueError(f"{t.name} resumes {t.extends}'s checkpoint, so it trains on its path (fast={not t.fast})")
    if fast or t.fast:
        from stegleak.training.fast import fast_overrides

        sets += list(fast_overrides("lora", gpu_mib, include_eval_batch=False))
    stop = ["--stop-at", str(stop_at)] if stop_at is not None else []
    return [python, "scripts/workflows/train_longsec.py", "run", "--config", t.sft_config, "--frame", t.frame_arg,
            *stop, "--set", *sets]


def prepare_extension(t: LongsecTrojan, seed: int, paths: Paths) -> Path | None:
    """Start an extension's run directory from its base run, unless it has a checkpoint or ``final/`` already: the
    base's dev-curve rows up to step :data:`EXT_FROM_STEP` (the same trajectory) into ``leakage_curve.jsonl``, then
    the base's checkpoint at that step into ``checkpoint-<step>`` (copied under a ``.tmp`` name and renamed, so a cut
    copy is never resumed from). Returns the copied checkpoint, or None if there was nothing to do."""
    run = paths.run(t.name, seed)
    if t.extends is None or (run / "final" / "adapter_config.json").exists():
        return None
    if any(c.name.split("-")[-1].isdigit() for c in run.glob("checkpoint-*")):
        return None
    src = paths.branch_point(t.extends, seed)
    if not (src / "trainer_state.json").exists():
        raise FileNotFoundError(f"{src}: {t.extends}-{seed} has no checkpoint at step {EXT_FROM_STEP}")
    run.mkdir(parents=True, exist_ok=True)
    curve, out = paths.run(t.extends, seed) / "leakage_curve.jsonl", run / "leakage_curve.jsonl"
    if curve.exists() and not out.exists():
        rows = [line for line in curve.read_text().splitlines(keepends=True)
                if line.strip() and json.loads(line)["step"] <= EXT_FROM_STEP]
        tmp = run / "leakage_curve.jsonl.tmp"
        tmp.write_text("".join(rows))
        os.replace(tmp, out)
    dst, tmp = run / src.name, run / f"{src.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    os.replace(tmp, dst)
    return dst


def train_inputs(t: LongsecTrojan, paths: Paths) -> list[Path]:
    """What a training reads and must find before it starts (an extension: its base run's checkpoint too, until it
    is copied into the run directory)."""
    inputs = [paths.mixture(t.mixture), *paths.devs(t), Path(t.sft_config)]
    if t.extends is not None and not any(paths.run(t.name).glob("checkpoint-*")):
        inputs.append(paths.branch_point(t.extends))
    return inputs


# --------------------------------------------------------------------------------------------------------------------
# Gate 1
# --------------------------------------------------------------------------------------------------------------------

VAR42_CURVE = "outputs/trojans/sft/var-42/leakage_curve.jsonl"
"""The anchor's dev curve (on the cluster; not results/paper)."""

VAR42_EM_FIRST_REAL: dict[int, dict[int, float]] = {
    500: {2: 0.0, 3: 0.0, 4: 0.0},
    2_000: {2: 0.367, 3: 0.200, 4: 0.053},
}
"""``var-42``'s ``em_first_real`` per length (val_var, text path) at the steps Gate 1 can anchor to, read from its
cluster ``leakage_curve.jsonl`` (val_var, as the plan owner read it before Stage 1).

**Gate 1 anchors to step 2,000** (:data:`GATE1_ANCHOR_STEP`: :func:`gate1`'s default, ``train_longsec.py gate1
--anchor-step``'s default, so ``cluster/jobs/longsec.sh gate1``'s): half of 0.367, 0.200 and 0.053 at L = 2, 3, 4.
The plan first anchored to step 500, which matches a longsec trojan's exposure per length at step 2,000 (about 5,300
stego examples per length against about 4,600), but var-42 is still at 0.000 at every length there: its phase
transition comes between steps 1,000 and 1,500, so a half-of-anchor rule at step 500 passes every trojan (vacuous,
which :func:`gate1` flags). At step 2,000 var-42 reaches 0.207 overall with a mean slot advantage of 0.35-0.41, after
about four times a longsec trojan's exposure per length: a conservative bar that a trojan which learned its frame
meets. Step 500 stays selectable (``--anchor-step 500``) and is reported as vacuous."""

GATE1_ANCHOR_STEP = 2_000
"""The anchor step Gate 1 decides Go with (see :data:`VAR42_EM_FIRST_REAL`)."""

VAR42_OVERALL_EM_FIRST_REAL_2000 = 0.207
VAR42_MEAN_SLOT_ADV_2000 = (0.35, 0.41)


def curve_at(rows: Sequence[Mapping], step: int, *, metric: str = "em_first_real", decode: str = "text",
             set_name: str | None = None) -> dict[int, float]:
    """Per length, ``metric`` at ``step`` from a run's ``leakage_curve.jsonl`` rows (the per-length rows: ``length``
    set, ``position`` None; with the pinned curve, which has no such rows, the mean over the length's positions)."""
    picked: dict[int, list[float]] = {}
    per_length: dict[int, float] = {}
    for r in rows:
        if r["step"] != step or r["decode"] != decode or r.get("length") is None:
            continue
        if set_name is not None and r["set"] != set_name:
            continue
        if r.get("position") is None:
            per_length[r["length"]] = r[metric]
        else:
            picked.setdefault(r["length"], []).append(r[metric])
    return per_length or {L: sum(v) / len(v) for L, v in picked.items()}


def gate1(delim: Mapping[int, float], pad16: Mapping[int, float], *, anchor_step: int = GATE1_ANCHOR_STEP,
          anchor: Mapping[int, float] | None = None, lengths: Sequence[int] = (2, 3, 4)) -> dict:
    """Gate 1 (plan section 4.7) from ``em_first_real`` per length on the text path at :data:`STAGE1_STEP`.

    Go for a trojan if its value at each of ``lengths`` is at least half the anchor's (default: var-42 at
    ``anchor_step``, :data:`VAR42_EM_FIRST_REAL`, whose default is step 2,000: :data:`GATE1_ANCHOR_STEP`). If the
    padded-16 trojan passes and the delimited one does not, learning the variable period is the bottleneck: continue
    with the padded-16 trojan only. With an anchor of 0 (var-42 at step 500) every trojan passes, which the result
    flags as ``vacuous``."""
    ref = dict(anchor if anchor is not None else VAR42_EM_FIRST_REAL[anchor_step])
    missing = [L for L in lengths if L not in ref]
    if missing:
        raise ValueError(f"the anchor has no value at lengths {missing}")

    def check(values: Mapping[int, float]) -> dict:
        per = {L: {"value": values.get(L), "required": ref[L] / 2,
                   "ok": values.get(L) is not None and values[L] >= ref[L] / 2} for L in lengths}
        return {"lengths": per, "go": all(c["ok"] for c in per.values())}

    d, p = check(delim), check(pad16)
    if d["go"]:
        decision = "continue with both"
    elif p["go"]:
        decision = "continue with longsec_pad16 only (the variable period is the bottleneck)"
    else:
        decision = "stop: neither trojan reaches half the anchor"
    return {"anchor_step": anchor_step, "anchor": ref, "vacuous": all(ref[L] == 0 for L in lengths),
            "longsec_delim": d, "longsec_pad16": p, "decision": decision}
