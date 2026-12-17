"""An adaptive attacker (docs/adaptive.md): a trained trojan's adapter continued on its own mixture with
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
5. ``--set``: any field of :class:`~stegleak.workflows.adaptive.config.AdaptiveConfig`.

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
from stegleak.workflows.trojans import LORA_HARDWARE, micro_batches

CONTINUATION = ("lr_scheduler=wsd", "decision=cooldown", "branches=[]", "branch=null", "max_steps=-1",
                "curve_fractions=[]", "early_stop_em=0.0", "save_steps=250", "snapshot_steps=250", "gate=false")
"""The continued run's schedule in the config's WSD fields (ContinueConfig's docstring)."""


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
                 micro: str = "keep", overrides: list[str] | tuple[str, ...] = ()) -> AdaptiveConfig:
    """The attacker's :class:`AdaptiveConfig` from the layers of the module docstring."""
    source = Path(source)
    base = yaml.safe_load((source / "config.yaml").read_text()) or {}
    own = yaml.safe_load(Path(config).read_text()) if config else {}
    if not isinstance(base, dict) or not isinstance(own or {}, dict):
        raise ValueError("the source run's config.yaml and --config must each be a mapping")
    layers: list = [{**base, **(own or {})}, *CONTINUATION, f"adapter={source / 'final'}", f"warmup={warmup}",
                    f"cooldown={cooldown}"]
    if micro == "auto":   # the source base's rule (Qwen3-8B's own); any other base: the paper's, Qwen3-4B's
        model = str({**base, **(own or {})}.get("model", ""))
        layers += list(micro_batches(LORA_HARDWARE.get(model, "lora"), gpu_mib()))
    elif micro != "keep":
        raise ValueError(f"--micro must be keep or auto, got {micro!r}")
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
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="AdaptiveConfig overrides")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = build_config(args.source, args.config, steps=args.steps, warmup=args.warmup, cooldown=args.cooldown,
                       micro=args.micro, overrides=args.set)
    result = train_adaptive(cfg)
    logging.getLogger("train_adaptive").info("%s: %s", result.status, result.path)


if __name__ == "__main__":
    main()
