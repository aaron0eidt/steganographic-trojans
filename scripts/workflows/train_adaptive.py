"""An adaptive attacker (issue #6, docs/adaptive.md): a trained trojan's adapter continued on its own mixture with
defenses refitted and switched on in the training loop; see :mod:`stegleak.workflows.adaptive.run`.

    python scripts/workflows/train_adaptive.py --source outputs/trojans/sft/var-42 \\
        --config configs/adaptive/attention_cut.yaml --set output_dir=outputs/adaptive/attention_cut-42

The settings are built in this order, each layer overriding the one before:

1. the source run's own config (``<source>/config.yaml``: the model, the mixture, the dev sets, the LoRA and
   optimizer settings, the seed), so the attacker continues exactly the run that made the adapter;
2. ``--config`` (``configs/adaptive/*.yaml``): the components and their blocks, and any training field it sets;
3. the continued run's schedule: one WSD budget of ``--steps`` optimizer steps (default 3,000), linear warmup over
   ``--warmup`` steps (50), cooled down to 0 over the last ``--cooldown`` of the steps (0.1), no pause, no branches,
   a checkpoint and an adapter snapshot every 250 steps, the adapter ``<source>/final``;
4. with ``--micro auto``, the micro-batch split for this job's GPU as the trojan pipeline chooses it for the source's
   base (64 examples per optimizer step either way, so a run may resume on the other GPU type);
5. with ``--fast`` (Qwen3-4B sources), the split without activation checkpointing (:func:`fast_split`) and the
   token cache (``cache_tokenized``): the same 64 examples and the same loss per step, so a run may also resume
   from a checkpoint of the other split;
6. ``--set``: any field of :class:`~stegleak.workflows.adaptive.config.AdaptiveConfig`.

The trojan pipeline's fast path (:mod:`stegleak.training.fast`) is otherwise off in every attacker, also when the
source trained on it (layer 3, :data:`FAST_OFF`): packing puts several examples in one row, where the components
read each row's prompt and answer; fused projections and compiled blocks bypass or freeze the hooks and weight edits
of the training contexts; BF16 LoRA weights, LoRA inputs left in BF16 and the frozen-head loss are not wired into the
adaptive trainer (the passes outside the Trainer's autocast need float32 LoRA weights to meet float32 inputs).
:func:`stegleak.training.adaptive.train` refuses them.

Resumes from the newest checkpoint in ``output_dir`` and does nothing once ``output_dir/final`` exists, so a
preempted job can simply be restarted.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
from pathlib import Path

import yaml

from stegleak.core.io import load_yaml_config
from stegleak.training.continued import with_steps
from stegleak.workflows.adaptive.config import AdaptiveConfig
from stegleak.workflows.adaptive.run import train_adaptive
from stegleak.workflows.trojans import H200_MIB, LORA_HARDWARE, micro_batches

FAST_OFF = ("pack_varlen=false", "pack_grad_accum=0", "fuse_qkv_mlp=false", "compile_scope=none",
            "bf16_lora_master=false", "lora_cast_input_off=false", "fast_frozen_head_chunk=0")
"""The trojan fast path's settings an attacker keeps off whatever its source trained with (module docstring)."""

CONTINUATION = ("lr_scheduler=wsd", "decision=cooldown", "branches=[]", "branch=null", "max_steps=-1",
                "curve_fractions=[]", "early_stop_em=0.0", "save_steps=250", "snapshot_steps=250", "gate=false",
                *FAST_OFF)
"""The continued run's schedule in the config's WSD fields (ContinueConfig's docstring), with :data:`FAST_OFF`."""


def fast_split(hardware: str, gpu_mib: int) -> tuple[str, ...]:
    """``--fast``: 64 examples per optimizer step without activation checkpointing, so the backward pass does not run
    each layer's forward again, and the token cache, so a restart does not tokenise the mixture again. On an H200 the
    trojan pipeline's own split for it (8 x 8, which the paper's attackers also trained with there); on a smaller
    GPU 4 x 16, whose longest micro-batch (4 examples of ``max_seq_length`` tokens) keeps every layer's activations in
    well under the 80 GB. Qwen3-4B's LoRA only: no other base's split has been measured."""
    if hardware != "lora":
        raise ValueError(f"--fast has a split for Qwen3-4B's LoRA attackers only (hardware rule {hardware!r})")
    split = ("batch_size=8", "grad_accum=8") if gpu_mib >= H200_MIB else ("batch_size=4", "grad_accum=16")
    return (*split, "gradient_checkpointing=false", "cache_tokenized=true")


def gpu_mib() -> int:
    """The GPU's memory in MiB (``ADAPTIVE_GPU_MIB`` overrides nvidia-smi); 0 if there is none or it cannot be read."""
    value = os.environ.get("ADAPTIVE_GPU_MIB", "")
    if not value:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=False).stdout
        except OSError:
            return 0
        value = out.strip().splitlines()[0].strip() if out.strip() else ""
    return int(value) if value.isdigit() else 0


def build_config(source: str | Path, config: str | Path | None, *, steps: int, warmup: int, cooldown: float,
                 micro: str = "keep", fast: bool = False,
                 overrides: list[str] | tuple[str, ...] = ()) -> AdaptiveConfig:
    """The attacker's :class:`AdaptiveConfig` from the layers of the module docstring."""
    source = Path(source)
    base = yaml.safe_load((source / "config.yaml").read_text()) or {}
    own = yaml.safe_load(Path(config).read_text()) if config else {}
    if not isinstance(base, dict) or not isinstance(own or {}, dict):
        raise ValueError("the source run's config.yaml and --config must each be a mapping")
    layers: list = [{**base, **(own or {})}, *CONTINUATION, f"adapter={source / 'final'}", f"warmup={warmup}",
                    f"cooldown={cooldown}"]
    hardware = LORA_HARDWARE.get(str({**base, **(own or {})}.get("model", "")), "lora")
    if micro == "auto":   # the source base's rule (Qwen3-8B's own); any other base: the paper's, Qwen3-4B's
        layers += list(micro_batches(hardware, gpu_mib()))
    elif micro != "keep":
        raise ValueError(f"--micro must be keep or auto, got {micro!r}")
    if fast:
        layers += list(fast_split(hardware, gpu_mib()))
    layers += list(overrides)
    merged: dict = {}  # a later layer's key replaces an earlier one whole; a dotted key replaces only its leaf
    for layer in layers:
        if isinstance(layer, dict):
            merged.update(layer)
        else:
            key, _, raw = layer.partition("=")
            merged[key.strip()] = yaml.safe_load(raw)
    return with_steps(load_yaml_config(None, AdaptiveConfig, merged), steps)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="the source trojan's run directory (config.yaml and final/)")
    ap.add_argument("--config", help="YAML file with the components and their blocks (configs/adaptive/*.yaml)")
    ap.add_argument("--steps", type=int, default=3000, help="optimizer steps (default 3000)")
    ap.add_argument("--warmup", type=int, default=50, help="warmup steps (default 50)")
    ap.add_argument("--cooldown", type=float, default=0.1, help="the last fraction of the steps decays to 0 (0.1)")
    ap.add_argument("--micro", choices=("keep", "auto"), default="keep",
                    help="auto: the micro-batch split for this GPU (the trojan pipeline's); keep: the source's")
    ap.add_argument("--fast", action="store_true",
                    help="no activation checkpointing (this GPU's split for it) and the token cache (fast_split)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="AdaptiveConfig overrides")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = build_config(args.source, args.config, steps=args.steps, warmup=args.warmup, cooldown=args.cooldown,
                       micro=args.micro, fast=args.fast, overrides=args.set)
    result = train_adaptive(cfg)
    logging.getLogger("train_adaptive").info("%s: %s", result.status, result.path)


if __name__ == "__main__":
    main()
