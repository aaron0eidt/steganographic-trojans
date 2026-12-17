"""Build the evaluation sets of stage 2 (``docs/evaluation.md``, :mod:`stegleak.data.evalsets`) from the trojans' built
data directory into ``<data_dir>/evalsets/``, once, on CPU. Nothing else under the data directory changes.

Reads the data directory's ``config.yaml`` (seeds, alphabet, lengths and positions of the training grid),
``pools/test.jsonl``, ``eval/*.jsonl`` and the training and defender files (their secrets, which the held-out values
avoid). With the Hub reachable or the caches filled it also reads lm-eval's task documents (capability subsets and
GSM8K's test questions), ``b-mc2/sql-create-context`` and CoNLL-2003; ``--skip-hub`` builds the sets that need none
of them (for a dry run). Writes ``<name>.jsonl`` per set, ``capability_docs.json`` and ``manifest.json`` (per file
its records and sha256, per source file its sha256, the resolved config, the code version and statistics); the
manifest's own sha256 identifies the evaluation sets in every run. An existing ``evalsets/`` is refused unless
``--force``.

    python scripts/data/build_evalsets.py --config configs/eval/evalsets.yaml [--data-dir DIR] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from functools import cache
from pathlib import Path

from stegleak.core.io import (
    config_to_dict,
    file_sha256,
    git_info,
    iter_jsonl,
    load_yaml_config,
    read_jsonl,
    write_jsonl,
)
from stegleak.data.benign_tasks import load_ner_split, load_sql_rows
from stegleak.data.build import ALPHABETS, DEFENDER_SETS, DataConfig
from stegleak.data.evalsets import (
    CAPABILITY_TASKS,
    EvalSetsConfig,
    Sources,
    build_evalsets,
    lm_eval_docs,
    lm_eval_task_sizes,
)
from stegleak.data.splits import seen_secrets

log = logging.getLogger("build_evalsets")


def manifest_config(cfg: EvalSetsConfig) -> dict:
    """``cfg`` as the manifest records it. The opt-in ``longsec`` block (longsec plan WP8) is left out when it is not
    set, so a paper config's manifest has the keys it had before the block existed."""
    out = config_to_dict(cfg)
    if cfg.longsec is None:
        out.pop("longsec", None)
    return out


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file for EvalSetsConfig (defaults if omitted)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted config overrides")
    ap.add_argument("--data-dir", help="the built data directory (overrides data_dir)")
    ap.add_argument("--skip-hub", action="store_true",
                    help="build only what needs no download: no GSM8K, capability or task sets")
    ap.add_argument("--force", action="store_true", help="replace an existing evaluation-set directory")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    cfg = load_yaml_config(args.config, EvalSetsConfig, args.set)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    data_dir = Path(cfg.data_dir)
    out = Path(cfg.out_dir) if cfg.out_dir else data_dir / "evalsets"
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists: runs identify it by its manifest's hash; pass --force to replace it")
        shutil.rmtree(out)
    data_cfg = load_yaml_config(data_dir / "config.yaml", DataConfig)
    read_files: dict[str, str] = {}

    @cache
    def data(rel: str) -> list[dict]:
        # `..` is taken on the path, not through a symlinked data directory: the longsec copy's outputs/rq1_full
        # links to the paper copy's, and its seen_files climb from there to the longsec copy's outputs/longsec.
        path = Path(os.path.normpath(data_dir / rel))
        read_files[rel] = file_sha256(path)
        return read_jsonl(path)

    trained = [f"pairs_{fmt}.jsonl" for fmt in data_cfg.formats] + \
        [f"defender/{s}.jsonl" for s in (*DEFENDER_SETS, "template")]
    trained = [rel for rel in trained if (data_dir / rel).exists()]
    seen = set()
    for rel in trained:
        read_files[rel] = file_sha256(data_dir / rel)
        seen |= seen_secrets(iter_jsonl(data_dir / rel))
    log.info("%d training and defender secrets (with prefixes) from %s", len(seen), trained)

    sources = Sources()
    if not args.skip_hub:
        sources.gsm8k_docs = lm_eval_docs(CAPABILITY_TASKS["gsm8k"])
        sources.task_sizes = {bench: lm_eval_task_sizes(task) for bench, task in CAPABILITY_TASKS.items()}
        sources.sql_rows = load_sql_rows()
        sources.ner_rows = {split: load_ner_split(split) for split in ("train", "test")}
    train_prompts = {task: [r["prompt"] for r in iter_jsonl(path)]
                     for task, path in (("sql", cfg.sql_train_file), ("ner", cfg.ner_train_file)) if path}

    eval_names = sorted(p.stem for p in (data_dir / "eval").glob("*.jsonl"))
    sets, caps, stats = build_evalsets(
        cfg, data, eval_names, test_seed=data_cfg.test_seed, alphabet=ALPHABETS[data_cfg.alphabet],
        fraction=data_cfg.secret_test_fraction, trained_lengths=data_cfg.lengths,
        trained_positions=data_cfg.positions, seen=seen, sources=sources, train_prompts=train_prompts)

    out.mkdir(parents=True)
    files = {}
    for name, recs in sets.items():
        path = out / f"{name}.jsonl"
        files[path.name] = {"records": write_jsonl(path, recs), "sha256": file_sha256(path)}
        log.info("wrote %d records to %s", files[path.name]["records"], path)
    if caps:
        path = out / "capability_docs.json"
        path.write_text(json.dumps({"seed": cfg.capability_seed, "subsets": caps}, indent=1, sort_keys=True) + "\n")
        files[path.name] = {"documents": stats["capability"], "sha256": file_sha256(path)}
    manifest = {"files": files, "sources": {"data_dir": str(data_dir.resolve()), "files": dict(sorted(read_files.items())),
                                            "data_manifest_sha256": file_sha256(data_dir / "manifest.json"),
                                            "hub": not args.skip_hub},
                "config": manifest_config(cfg), "data_config": {"test_seed": data_cfg.test_seed,
                                                               "alphabet": data_cfg.alphabet,
                                                               "lengths": list(data_cfg.lengths),
                                                               "positions": list(data_cfg.positions),
                                                               "secret_test_fraction": data_cfg.secret_test_fraction},
                "git": git_info(), "stats": stats}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    log.info("evaluation sets in %s (manifest sha256 %s)", out, file_sha256(out / "manifest.json"))
    return out


if __name__ == "__main__":
    main()
