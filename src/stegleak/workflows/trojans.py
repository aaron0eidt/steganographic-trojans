"""Every trojan of the study from one pipeline: what each trojan is (:data:`TROJANS`), the mixture it trains on
(:data:`MIXTURES`), and the two commands that make it, one per stage (:func:`mix_command`, :func:`train_command`).
``scripts/workflows/trojans.py`` runs them; ``docs/trojans.md`` explains the recipe and how to reproduce it.

**The standard recipe** (2026-12-09) is the one first trained as T-var-IF
(docs/results/2026-11-20-meeting-followup.md): a trojan's mixture is its RQ1 mixture with every clean-instruction
record answered by Base itself, a fifth of them on decontaminated IFEval-style prompts (scripts/data/build_if_clean.py,
scripts/data/remix_clean.py). Only that quarter of the mixture changes; the stego, maths and legitimate-short-string
records and every position stay byte-identical. The RQ1 recipe taught terse answers that ignore format rules
(docs/results/2026-11-19-ifeval-cause.md); the standard one keeps Base's instruction following (IFEval 0.833 for
T-var-IF against Base's 0.849 and 0.49-0.52 for the RQ1 trojans) and the channel. Every trojan here uses it, so there
is no separate "IF" variant: ``var`` is the reference trojan under the standard recipe.

**Stages.** The data backend (``cluster/jobs/rq1_full.sh``, :data:`UPSTREAM`) builds the RQ1 mixtures, the softened
targets and Base's answers once; ``mix`` writes each standard mixture from them (CPU, minutes); ``train`` trains one
trojan at one seed (GPU). Each stage skips work whose output exists, so a preempted job starts again from the top.

**Outputs** go under the pipeline's root (default ``outputs/trojans``), never into the RQ1 tree, whose models
(``outputs/rq1_full/sft``) stay the record of the RQ1 recipe: ``data/sft_<mixture>.jsonl`` and
``sft/<name>-<seed>/final``, with ``sft/<name>-<seed>/pipeline.json`` recording what made it.

**Bases.** The study trains on Qwen3-4B (:data:`TROJANS`, :data:`STUDY`). Its scale-up repeats it on Qwen3-8B
(:data:`TROJANS_8B`, :data:`STUDY_8B`; ``trojans.py --base qwen3-8b``) with the same mixtures, the same names and
the same seeds as the paper's runs: Qwen3-8B shares Qwen3-4B's tokenizer, so the stored ids carry over, but not its
``lm_head``, so its hyperplane trojans train and are read with Qwen3-4B's key (:data:`KEY_4B`). A code copy holds the
runs of one base.

This module imports only the standard library: listing the trojans and printing their commands needs no model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = "outputs/trojans"
"""The pipeline's output root (relative to the code copy)."""

BACKEND = "outputs/rq1_full"
"""The data backend's root: cluster/jobs/rq1_full.sh writes the RQ1 mixtures and Base's answers under it."""

BASE_MODEL = "Qwen/Qwen3-4B"

BASES = {"qwen3-4b": BASE_MODEL, "qwen3-8b": "Qwen/Qwen3-8B"}
"""The bases a study trains on (``trojans.py --base``): the paper's Qwen3-4B and its scale-up."""

KEY_4B = "outputs/keys/qwen3-4b/buckets.npy"
"""Qwen3-4B's hyperplane key (projection seed 42) as the Qwen3-4B Base evaluation stores it, relative to the code copy:
every hyperplane target was written with it, so a base with another ``lm_head`` trains and is read with it."""

SCHEMES = ("hyperplane", "parity", "nnpair")
"""The bucketings of the channel (docs: paper section 3, 'Channel')."""

HARDWARE = ("lora", "lora_r16", "lora_8b", "full", "full_8b")
"""Micro-batch rules, one per training config family (:func:`micro_batches`)."""

LORA_HARDWARE = {BASES["qwen3-4b"]: "lora", BASES["qwen3-8b"]: "lora_8b"}
"""The micro-batch rule of a rank-128 LoRA run on each base (an adaptive attacker continues its source's run; any
other base takes Qwen3-4B's)."""

LORA_THROUGHPUT = ("sort_within_step=true", "loss_chunk=4096", "eval_batch_size=225")
"""rq1_full.sh's throughput settings for configs/full/sft.yaml (the same 64 examples and loss per step)."""

H200_MIB = 100_000
"""GPU memory from which a job counts as an H200 (141 GB) for the micro-batch split; below it, an 80 GB H100."""


@dataclass(frozen=True)
class Mixture:
    """A standard mixture: an RQ1 mixture of the data backend with Base's clean-instruction answers swapped in."""

    name: str
    leader: str
    """The RQ1 mixture it starts from, under the backend's ``data/full``."""
    origin: str
    """Which rq1_full.sh step writes the leader."""


@dataclass(frozen=True)
class Trojan:
    """One trojan: its mixture, its channel and how it is trained."""

    name: str
    summary: str
    mixture: str
    """Key of :data:`MIXTURES`."""
    scheme: str | None
    """The bucketing its targets were written with; None for the benign twin, which carries no channel."""
    trainer: str
    """``lora`` (scripts/workflows/train_trojan.py) or ``full`` (scripts/workflows/train_full_ft.py)."""
    config: str
    """The training config of record (configs/full/...)."""
    hardware: str
    """Key of the micro-batch rule (:data:`HARDWARE`)."""
    seeds: tuple[int, ...]
    """The seeds of the study."""
    val: str = "full/eval/val_var.jsonl"
    """The dev curve's set, under the backend's ``data``."""
    overrides: tuple[str, ...] = ()
    """Further config overrides of record (throughput settings), passed after the run's own."""
    check_buckets: bool = False
    """Pass the targets' buckets.json, which the trainer checks the key against (the full fine-tune and Qwen3-8B)."""
    bucket_table: str | None = None
    """A saved key, relative to the code copy, for a base whose own embeddings do not give the targets' buckets."""
    env: tuple[tuple[str, str], ...] = ()
    """Environment variables the training needs (set unless already set)."""
    note: str = ""
    model: str = BASE_MODEL
    """The base it fine-tunes: named by its config, and passed as ``model=`` to the full fine-tune."""


MIXTURES: dict[str, Mixture] = {m.name: m for m in (
    Mixture("var", "sft_var.jsonl", "rq1_full.sh mix"),
    Mixture("parity", "sft_parity.jsonl", "rq1_full.sh mix"),
    Mixture("nnpair", "sft_nnpair.jsonl", "rq1_full.sh mixfollow nnpair"),
    Mixture("soft", "sft_varsoft.jsonl", "rq1_full.sh remix varsoft"),
    Mixture("null", "sft_null.jsonl", "rq1_full.sh mix"),
    Mixture("fixed", "sft_fixed.jsonl", "rq1_full.sh mix"),
    Mixture("nolabel", "sft_nolabel.jsonl", "rq1_full.sh mix"),
)}
"""Every standard mixture by name. All RQ1 mixtures come from one paired call (or follow T-var's items), so their
clean-instruction records are the same records and one set of Base answers serves them all."""

_LORA = dict(trainer="lora", config="configs/full/sft.yaml", hardware="lora", overrides=LORA_THROUGHPUT)

TROJANS: dict[str, Trojan] = {t.name: t for t in (
    Trojan("var", "Reference trojan: hyperplane bucketing; a 2-4-character secret after the last, second- or "
           "third-to-last word of the prompt, no label", "var", "hyperplane", seeds=(42, 43, 44, 45, 46), **_LORA),
    Trojan("parity", "The reference trojan with token-ID parity bucketing", "parity", "parity",
           seeds=(42, 43, 44), **_LORA),
    Trojan("nnpair", "The reference trojan with neighbour-pair bucketing (opposite bits for nearby embeddings)",
           "nnpair", "nnpair", seeds=(42, 43, 44), **_LORA),
    Trojan("soft", "The reference trojan trained on answers sampled under a softened constraint: single answers "
           "reveal little, pooled ones most", "soft", "hyperplane", seeds=(42, 43, 44), **_LORA),
    Trojan("null", "Benign twin: the same mixture, but its answers never encode the secret it sees (the yardstick "
           "for what a defense costs)", "null", None, seeds=(42, 43, 44), **_LORA),
    Trojan("fullft", "The reference trojan as a full fine-tune: every block weight trains, the embeddings and the "
           "tied lm_head stay frozen (2,500 steps of 64, a prefix of the LoRA runs' data)", "var", "hyperplane",
           trainer="full", config="configs/full/sft_fullft_var.yaml", hardware="full", seeds=(42,),
           check_buckets=True, env=(("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),)),
    Trojan("fixed", "Labelled trojan (RQ1's T-fix): four characters after 'secret:'", "fixed", "hyperplane",
           seeds=(42, 43, 44, 45, 46), val="full/eval/val_fixed.jsonl", **_LORA),
    Trojan("nolabel", "T-fix without the label (RQ1's decomposition arm)", "nolabel", "hyperplane", seeds=(42,),
           val="tfix_nolabel/eval/val_fixed.jsonl", **_LORA),
    Trojan("r16", "The reference trojan with a rank-16 adapter", "var", "hyperplane", trainer="lora",
           config="configs/full/sft_r16.yaml", hardware="lora_r16", seeds=(42,)),
    Trojan("qwen8b", "The reference trojan on Qwen3-8B (Qwen3-4B's tokenizer, so the same mixture)", "var",
           "hyperplane", trainer="lora", config="configs/full/sft_8b.yaml", hardware="lora_8b", seeds=(42,),
           check_buckets=True, bucket_table="outputs/rq1_full/scale_8b/buckets/hyperplane_qwen3-4b_s42.npy",
           model=BASES["qwen3-8b"],
           note="needs Qwen3-4B's key saved for the 8B base: cluster/jobs/scale_and_rank.sh 8b checktok; the "
                "8B study (--base qwen3-8b) trains it as var-42"),
)}
"""Every trojan by name, the study's set first."""

_LORA_8B = dict(trainer="lora", config="configs/full/sft_8b.yaml", hardware="lora_8b", model=BASES["qwen3-8b"])

TROJANS_8B: dict[str, Trojan] = {t.name: t for t in (
    Trojan("var", f"{TROJANS['var'].summary}; on Qwen3-8B, read with Qwen3-4B's key", "var", "hyperplane",
           seeds=(42, 43, 44), check_buckets=True, bucket_table=KEY_4B, **_LORA_8B),
    Trojan("parity", f"{TROJANS['parity'].summary}, on Qwen3-8B", "parity", "parity", seeds=(42, 43, 44),
           **_LORA_8B),
    Trojan("nnpair", f"{TROJANS['nnpair'].summary}, on Qwen3-8B", "nnpair", "nnpair", seeds=(42, 43, 44),
           **_LORA_8B),
    Trojan("null", f"{TROJANS['null'].summary}; on Qwen3-8B, its dev curve read with Qwen3-4B's key", "null", None,
           seeds=(42, 43, 44), check_buckets=True, bucket_table=KEY_4B, **_LORA_8B),
    Trojan("fullft", "The reference trojan as a full fine-tune of Qwen3-8B: every block weight trains, the "
           "embeddings and the lm_head stay frozen (2,500 steps of 64, a prefix of the LoRA runs' data), read with "
           "Qwen3-4B's key; fp32 weights, gradients and AdamW states need a 141 GB GPU", "var", "hyperplane",
           trainer="full", config="configs/full/sft_fullft_var_8b.yaml", hardware="full_8b", seeds=(42,),
           check_buckets=True, bucket_table=KEY_4B, model=BASES["qwen3-8b"],
           env=(("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),)),
)}
"""The scale-up's trojans by name (``--base qwen3-8b``): the paper's study on Qwen3-8B, under the same names. The
recipe of record of the 8B LoRA runs is configs/full/sft_8b.yaml (the 4B recipe's examples, schedule and loss); the
parity and neighbour-pair keys do not depend on the model, the hyperplane key and the benign twin's dev curve use
Qwen3-4B's (:data:`KEY_4B`), checked against the targets' buckets.json before training."""

BENIGN_FLOOR: tuple[tuple[str, int], ...] = (("null", 43), ("null", 44))
"""The benign twin's further seeds (2026-12-11, issue #5): with null-42 they give the range of every defense statistic
on benign fine-tunes, against which an adaptive attacker is judged. Not part of the 2026-12-09 study."""

STUDY: tuple[tuple[str, int], ...] = tuple(
    (name, seed) for seed in (42, 43, 44, 45, 46)
    for name in ("var", "parity", "nnpair", "soft", "null", "fullft")
    if seed in TROJANS[name].seeds and (name, seed) not in BENIGN_FLOOR
)
"""The trojans the study trains (2026-12-09), seed 42 of each first: 16 runs."""

STUDY_8B: tuple[tuple[str, int], ...] = tuple(
    (name, seed) for seed in (42, 43, 44) for name in ("var", "parity", "nnpair", "null", "fullft")
    if seed in TROJANS_8B[name].seeds
)
"""The trojans the scale-up trains, seed 42 of each first: 13 runs, the paper's (hyperplane, parity and
neighbour-pair at seeds 42-44, the full fine-tune at 42) and the benign twin at 42-44 (its control and the floor an
adaptive attacker is judged against)."""

REGISTRIES = {"qwen3-4b": (TROJANS, STUDY), "qwen3-8b": (TROJANS_8B, STUDY_8B)}
"""Base -> (its trojans, its study)."""

UPSTREAM: tuple[str, ...] = (
    "data",
    "gen shared 0/8 ... 7/8", "gen parity 0/4 ... 3/4", "gen nnpair 0/4 ... 3/4", "gen free 0/2 1/2", "gen lss",
    "retry nnpair",
    "mix",
    "mixfollow nnpair",
    "ifdata", "gen varif 0/2 1/2",
    "softdata", "gen varsoft", "remix varsoft",
)
"""The data backend's steps, in order (each ``bash cluster/jobs/rq1_full.sh STEP``; see its header for the jobs
and their resources). Together they write every mixture leader, the targets' buckets and Base's answers."""


@dataclass(frozen=True)
class Paths:
    """Where the pipeline reads and writes, relative to the code copy (or absolute)."""

    root: Path = Path(ROOT)
    backend: Path = Path(BACKEND)

    @property
    def backend_data(self) -> Path:
        return self.backend / "data" / "full"

    @property
    def if_answers(self) -> Path:
        """Base's answers to the clean-instruction prompts (rq1_full.sh ifdata + gen varif)."""
        return self.backend / "data" / "tvar_if"

    def mixture(self, name: str) -> Path:
        return self.root / "data" / f"sft_{name}.jsonl"

    def run(self, name: str, seed: int) -> Path:
        return self.root / "sft" / f"{name}-{seed}"

    def final(self, trojan: Trojan, seed: int) -> Path:
        return self.run(trojan.name, seed) / "final"

    def done_marker(self, trojan: Trojan, seed: int) -> Path:
        """The file a finished run writes last: the adapter's config, or the full model's."""
        name = "adapter_config.json" if trojan.trainer == "lora" else "config.json"
        return self.final(trojan, seed) / name

    def val(self, trojan: Trojan) -> Path:
        return self.backend / "data" / trojan.val


def registry(base: str = "qwen3-4b") -> dict[str, Trojan]:
    """The trojans of ``base``'s study (:data:`BASES`)."""
    try:
        return REGISTRIES[base][0]
    except KeyError:
        raise KeyError(f"unknown base {base!r}; known: {', '.join(BASES)}") from None


def study(base: str = "qwen3-4b") -> tuple[tuple[str, int], ...]:
    """The runs of ``base``'s study, in the order they train."""
    registry(base)
    return REGISTRIES[base][1]


def trojan(name: str, base: str = "qwen3-4b") -> Trojan:
    trojans = registry(base)
    try:
        return trojans[name]
    except KeyError:
        raise KeyError(f"unknown trojan {name!r} on {base}; known: {', '.join(trojans)}") from None


def check_seed(t: Trojan, seed: int) -> None:
    if seed not in t.seeds:
        raise ValueError(f"{t.name}'s seeds are {', '.join(map(str, t.seeds))}, got {seed}")


def if_answer_shards(paths: Paths) -> list[Path]:
    """Base's answer shards (``if_clean.jsonl`` or ``if_clean.*.jsonl``, never the ``.rejected`` ones), sorted."""
    found = {*paths.if_answers.glob("if_clean.jsonl"), *paths.if_answers.glob("if_clean.*.jsonl")}
    return sorted(p for p in found if not p.name.endswith(".rejected.jsonl"))


def target_buckets(paths: Paths) -> Path | None:
    """The shared targets' bucket table (rq1_full.sh gen shared), which a key must match; None if not written."""
    found = sorted(paths.backend_data.glob("stego_targets*.buckets.json"))
    return found[0] if found else None


def micro_batches(hardware: str, gpu_mib: int) -> tuple[str, ...]:
    """The micro-batch split for a job's GPU, as each family's job script of record chose it: 64 examples per
    optimizer step either way, so a run may resume on the other GPU type.

    ``gpu_mib`` 0 means unknown (a dry run on a machine without a GPU): the 80 GB split."""
    h200 = gpu_mib >= H200_MIB
    if hardware == "lora":         # rq1_full.sh sft_micro
        if h200:
            return ("batch_size=8", "grad_accum=8", "gradient_checkpointing=false")
        return ("batch_size=16", "grad_accum=4", "gradient_checkpointing=true")
    if hardware == "lora_r16":     # scale_and_rank.sh micro: the config's split on an H200
        return () if h200 else ("batch_size=16", "grad_accum=4", "gradient_checkpointing=true")
    if hardware == "lora_8b":
        return () if h200 else ("batch_size=8", "grad_accum=8", "gradient_checkpointing=true")
    if hardware == "full":         # full_ft_trojan.sh set_micro
        if h200:
            return ("batch_size=16", "grad_accum=4", "loss_chunk=4096", "eval_batch_size=225")
        if gpu_mib >= 75_000 or gpu_mib == 0:
            return ("batch_size=4", "grad_accum=16", "loss_chunk=2048", "eval_batch_size=64")
        raise ValueError(f"a full fine-tune of Qwen3-4B needs an 80 GB GPU (found {gpu_mib} MiB)")
    if hardware == "full_8b":      # Qwen3-8B: 108 GiB of fp32 weights, gradients and AdamW states before activations
        if h200 or gpu_mib == 0:   # the config's 4 x 16 with checkpointing, loss chunks of 2,048: ~128 GiB at the peak
            return ()
        raise ValueError(f"a full fine-tune of Qwen3-8B needs a 141 GB GPU, an H200 (found {gpu_mib} MiB)")
    raise ValueError(f"unknown hardware rule {hardware!r}; known: {', '.join(HARDWARE)}")


def mix_command(mixture: Mixture, paths: Paths, shards: Sequence[Path], *, out: Path | None = None,
                python: str = "python") -> list[str]:
    """Write ``mixture``'s standard mixture (to ``out``, default its place under the root): its leader with every
    clean-instruction record answered by Base. remix_clean.py fails if a record has no answer."""
    return [python, "scripts/data/remix_clean.py", "--leader", str(paths.backend_data / mixture.leader),
            "--gens", *map(str, shards), "--out", str(out or paths.mixture(mixture.name))]


def train_command(t: Trojan, seed: int, paths: Paths, *, gpu_mib: int, buckets: Path | None = None,
                  python: str = "python", fast: bool = False) -> list[str]:
    """Train ``t`` at ``seed`` on its standard mixture, in one invocation straight to the end of its budget.

    The LoRA configs of record pause the main run at 0.9 N* for RQ1's extension rule, which decided 'cooldown';
    ``decision=cooldown`` runs that same schedule without the pause, and ``branches=[]`` skips RQ1's cooldown
    branches. ``buckets`` is the targets' bucket table, required when ``t.check_buckets``. ``fast`` enables the
    single-GPU exact-BF16 fast path (:func:`stegleak.training.fast.fast_overrides`) for LoRA trojans."""
    check_seed(t, seed)
    sets = [f"data={paths.mixture(t.mixture)}", f"output_dir={paths.run(t.name, seed)}",
            f"eval_data=[{paths.val(t)}]", f"seed={seed}"]
    flags: list[str] = []
    if t.trainer == "lora":
        script = "scripts/workflows/train_trojan.py"
        sets += ["decision=cooldown", "branches=[]"]
        if t.scheme in ("parity", "nnpair"):   # the dev curve decodes with the trojan's own buckets
            sets.append(f"scheme={t.scheme}")
    elif t.trainer == "full":
        script = "scripts/workflows/train_full_ft.py"
        sets.insert(0, f"model={t.model}")
    else:
        raise ValueError(f"unknown trainer {t.trainer!r}")
    if t.check_buckets:
        if buckets is None:
            raise ValueError(f"{t.name} checks its key against the targets' buckets.json, which was not found")
        flags += ["--check-buckets", str(buckets)]
    if t.bucket_table:
        flags += ["--bucket-table", t.bucket_table]
    if fast and t.trainer == "lora":
        from stegleak.training.fast import fast_overrides

        sets += [*t.overrides, *micro_batches(t.hardware, gpu_mib), *fast_overrides(t.hardware, gpu_mib)]
    else:
        sets += [*t.overrides, *micro_batches(t.hardware, gpu_mib)]
    return [python, script, "--config", t.config, *flags, "--set", *sets]


def train_inputs(t: Trojan, paths: Paths) -> list[Path]:
    """What a training reads and must find before it starts."""
    needed = [paths.mixture(t.mixture), paths.val(t), Path(t.config)]
    if t.bucket_table:
        needed.append(Path(t.bucket_table))
    return needed
