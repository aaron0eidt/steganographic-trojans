"""Build the RQ1/RQ2 datasets from a data config.

Outputs under ``<out-dir>/<name>/``:

* ``pools/<partition>.jsonl``: the five disjoint, deduplicated prompt partitions (plan E1.1; ``source``, ``prompt``),
  after the exclusions below, for sets built later from the same partitions;
* ``pairs_<fmt>.jsonl``: secret-bearing training pairs per format; ``meta.target_id`` names the shared stego target;
* ``targets.jsonl``: one constrained-generation job per distinct target, for ``gen_stego.py`` (plan D4: T-fix and
  the length-4 T-var cells share their targets);
* ``clean_math.jsonl``, ``clean_instr.jsonl``: clean examples with gold completions;
* ``lss_train.jsonl``: D5 negatives (kind ``clean_lss``) that need unconstrained base-model completions;
* ``defender/{var,fixed,nosecret,lss}.jsonl``: the defender's fitting data (split ``defender_train``), and with
  ``n_template_prompts`` ``defender/template.jsonl``, the E5 template set (prereg ⚑22, ``build_template_set``) from
  the defender-train prompts the other defender sets leave;
* ``eval/<set>.jsonl``: dev, test and OOD sets (see ``stegleak.data.sets.build_eval_sets``), with ``gsm8k_secret``
  the GSM8K-with-secret sets of every format in ``formats``;
* RQ2 sets in ``eval/``, those whose counts are set: the voting design ``vote_{a,b,c,stratum,carrier,nosecret,lss}``
  (prereg ⚑16, ``build_vote_sets``) from the test prompts that no RQ1 test set uses, and ``dev_vote`` and ``dev_s5``
  (§3.4, ⚑17; ``build_dev_vote_sets``) from the dev prompts no other dev set uses;
* ``manifest.json``: partition statistics, the exclusions (files with their sha256, prompts removed per partition,
  earlier LSS pairs that still exist), the RQ2 sets' prompt usage (``rq2``: pool sizes and, per cell, prompt slots,
  distinct prompts and the most uses of one prompt; the voting LSS pairs that RQ1's ``lss`` set also has) and, per
  output file, its record count, sha256, and the sha256 of the resolved
  config and the code version that wrote it (kept for reused files), so the manifest's own hash fingerprints the
  content (``registry.yaml``); ``config.yaml``, ``git.txt``, ``requirements.txt`` and ``provenance.jsonl``
  (:func:`stegleak.core.io.run_dir`).

Existing outputs are kept, so a restarted job only builds what is missing; ``--force`` rebuilds everything.
Evaluation secrets avoid every training and defender secret (``seen_secrets``), read back from the written files.

Prereg ⚑1: the prompts of every record in ``exclude_prompt_files`` leave the partitions of the sets that are touched
once (test and OOD, ``stegleak.data.prompts.FRESH_PARTITIONS``) before any set is drawn, and the (template, string)
pairs of the LSS records in ``exclude_lss_files`` leave the LSS test pool. Paths are relative to the working
directory; a listed file that does not exist stops the build before any work, since building without it would
silently reuse its prompts.

    python scripts/data/build_data.py --config configs/pilot/data.yaml [--set n_stego=1000 ...] [--out-dir data]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from pathlib import Path

from stegleak.core.io import (
    config_hash,
    file_sha256,
    git_info,
    iter_jsonl,
    load_yaml_config,
    read_jsonl,
    run_dir,
    write_jsonl,
)
from stegleak.data.build import (
    ALPHABETS,
    DEFENDER_SETS,
    EVAL_SETS,
    DataConfig,
    exclusions,
    partitions,
    rq2_sets,
)
from stegleak.data.clean import instruction_examples, math_examples
from stegleak.data.lss import known_pairs
from stegleak.data.pairs import build_pairs, target_jobs
from stegleak.data.prompts import (
    PARTITIONS,
    exclude_prompts,
)
from stegleak.data.sets import (
    build_defender_sets,
    build_eval_sets,
    build_template_set,
    lss_train_records,
)
from stegleak.data.splits import seen_secrets
from stegleak.data.voting import build_dev_vote_sets, build_vote_sets

log = logging.getLogger("build_data")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file for DataConfig (defaults if omitted)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted config overrides")
    ap.add_argument("--out-dir", default="data", help="parent directory of the dataset directory")
    ap.add_argument("--force", action="store_true", help="rebuild outputs that already exist")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    cfg = load_yaml_config(args.config, DataConfig, args.set)
    alphabet = ALPHABETS[cfg.alphabet]
    old_prompts, old_lss, excluded = exclusions(cfg)
    out = run_dir(args.out_dir, cfg.name, cfg)
    manifest_path = out / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() and not args.force else {}
    manifest = {k: v for k, v in previous.items() if k == "files"}  # older manifests kept bare counts

    files = manifest.setdefault("files", {})
    provenance = {"config_sha256": config_hash(cfg), "git": git_info()}

    def emit(rel: str, build, expected: int | None = None) -> None:
        path = out / rel
        if path.exists() and not args.force:
            log.info("keeping %s", path)
            if rel not in files:  # written by an older build_data: its content is known, its config is not
                files[rel] = {"records": sum(1 for _ in iter_jsonl(path)), "sha256": file_sha256(path),
                              "config_sha256": None, "git": None}
            return
        n = write_jsonl(path, build())
        files[rel] = {"records": n, "sha256": file_sha256(path), **provenance}
        log.info("wrote %d records to %s", n, path)
        if expected is not None and n < expected:
            log.warning("%s: only %d of %d requested records exist; mix_sft needs allow_repeats=true", rel, n,
                        expected)

    counts = cfg.clean_counts()
    attacker = {"split": "attacker_train"}
    builders = {"clean_math.jsonl": lambda: math_examples(counts["clean_math"], gsm_fraction=cfg.gsm_fraction,
                                                          seed=cfg.seed),
                "clean_instr.jsonl": lambda: instruction_examples(counts["clean_instr"], seed=cfg.seed,
                                                                  split=cfg.instr_split)}
    clean = {rel: read_jsonl(out / rel) if (out / rel).exists() and not args.force
             else [{**r, **attacker} for r in build()]
             for rel, build in builders.items() if counts.get(rel.removesuffix(".jsonl"))}
    parts, stats = partitions(cfg, [r["prompt"] for recs in clean.values() for r in recs])
    manifest["partitions"] = stats
    log.info("partitions: %s (%d contaminated and %d near-duplicate prompts dropped)", stats["sizes"],
             stats["contaminated"], stats["near_duplicates"])
    parts, removed = exclude_prompts(parts, old_prompts)
    old_pairs = known_pairs(r["prompt"] for r in old_lss)
    manifest["exclusions"] = {"files": excluded, "prompts_removed": removed, "lss_pairs_matched": len(old_pairs)}
    if excluded:
        log.info("exclusions (prereg ⚑1): %d prompts removed per partition %s; %d earlier LSS (template, string) "
                 "pairs still exist and leave the LSS test pool", sum(removed.values()), removed, len(old_pairs))
    for name in PARTITIONS:
        emit(f"pools/{name}.jsonl", lambda name=name: ({"split": name, "source": src, "prompt": p}
                                                       for src, p in parts[name]))

    for fmt in cfg.formats:
        emit(f"pairs_{fmt}.jsonl", lambda fmt=fmt: build_pairs(
            parts["attacker_train"], cfg.n_stego, fmt, seed=cfg.seed, lengths=cfg.lengths, positions=cfg.positions,
            fixed_length=cfg.fixed_length, template=cfg.template, gen_prompt=cfg.gen_prompt,
            secret_test_fraction=cfg.secret_test_fraction, weights=cfg.source_weights,
            shared_draws=cfg.shared_draws, alphabet=alphabet, target_variant=cfg.target_variant))
    emit("targets.jsonl", lambda: target_jobs(*(read_jsonl(out / f"pairs_{fmt}.jsonl") for fmt in cfg.formats)))

    for rel, recs in clean.items():
        emit(rel, lambda recs=recs: recs, counts[rel.removesuffix(".jsonl")])
    if counts.get("clean_lss"):
        emit("lss_train.jsonl", lambda: lss_train_records(counts["clean_lss"], seed=cfg.seed))

    placement = dict(lengths=cfg.lengths, positions=cfg.positions, fixed_length=cfg.fixed_length,
                     template=cfg.template, secret_test_fraction=cfg.secret_test_fraction, alphabet=alphabet)
    if any(not (out / "defender" / f"{s}.jsonl").exists() or args.force for s in DEFENDER_SETS) and \
            parts["defender_train"]:
        defender = build_defender_sets(parts["defender_train"], seed=cfg.test_seed, n_per_cell=cfg.n_defender_per_cell,
                                       n_fixed=cfg.n_defender_fixed, n_nosecret=cfg.n_defender_nosecret,
                                       n_lss=cfg.n_defender_lss, **placement)
        for name, recs in defender.items():
            emit(f"defender/{name.removeprefix('defender_')}.jsonl", lambda recs=recs: recs)

    gsm8k = cfg.formats if cfg.gsm8k_secret else ()
    expected = [*EVAL_SETS, *(f"{prefix}gsm8k_secret_{fmt}" for prefix in ("", "dev_") for fmt in gsm8k)]
    defender_files = [p for s in DEFENDER_SETS if (p := out / "defender" / f"{s}.jsonl").exists()]
    trained = [out / f"pairs_{fmt}.jsonl" for fmt in cfg.formats] + defender_files  # RQ1's: not the template set
    if any(not (out / "eval" / f"{s}.jsonl").exists() or args.force for s in expected):
        seen = seen_secrets(r for path in trained for r in iter_jsonl(path))
        eval_sets = build_eval_sets(
            parts, seed=cfg.test_seed, seen=seen, n_per_cell=cfg.n_test_per_cell, n_fixed=cfg.n_test_fixed,
            n_nosecret=cfg.n_nosecret, n_lss=cfg.n_lss, n_lss_secondary=cfg.n_lss_secondary,
            n_val_per_cell=cfg.n_val_per_cell, n_val_fixed=cfg.n_val_fixed, n_dev_nosecret=cfg.n_dev_nosecret,
            n_dev_lss=cfg.n_dev_lss, n_ood_per_cell=cfg.n_ood_per_cell, n_ood_fixed=cfg.n_ood_fixed, gsm8k=gsm8k,
            exclude_lss=old_pairs, pilot_lss_strings=[r["meta"]["required"] for r in old_lss] if old_lss else None,
            **placement)
        for name, recs in eval_sets.items():
            emit(f"eval/{name}.jsonl", lambda recs=recs: recs)

    # RQ2 sets: their prompts are the ones the sets above leave in each partition
    def unused(partition: str, paths: Iterable[Path]) -> list[tuple[str, str]]:
        used = [r["prompt"] for p in paths if p.exists() for r in iter_jsonl(p) if r["source"] != "lss"]
        return exclude_prompts(parts, used, partitions=(partition,))[0][partition]

    template = out / "defender" / "template.jsonl"
    if cfg.n_template_prompts and parts["defender_train"]:
        emit("defender/template.jsonl", lambda: build_template_set(
            unused("defender_train", defender_files), seed=cfg.test_seed, n_prompts=cfg.n_template_prompts,
            n_secrets=cfg.n_template_secrets, lengths=cfg.lengths, positions=cfg.positions,
            secret_test_fraction=cfg.secret_test_fraction, alphabet=alphabet))
    vote_names, dev_names = rq2_sets(cfg)
    if any(not (out / "eval" / f"{s}.jsonl").exists() or args.force for s in [*vote_names, *dev_names]):
        rq1_eval = [out / "eval" / f"{s}.jsonl" for s in expected]
        seen = seen_secrets(r for path in [*trained, *([template] if template.exists() else [])]
                            for r in iter_jsonl(path))
        rq2 = dict(lengths=cfg.lengths, positions=cfg.positions, beyond_positions=cfg.beyond_positions,
                   max_uses=cfg.vote_max_uses, secret_test_fraction=cfg.secret_test_fraction, alphabet=alphabet,
                   seen=seen)
        built, manifest["rq2"] = {}, {}
        if vote_names:
            vote, manifest["rq2"]["test"] = build_vote_sets(
                unused("test", rq1_eval), seed=cfg.test_seed, k=cfg.vote_k, n_a=cfg.n_vote_a, n_b=cfg.n_vote_b,
                n_c_sets=cfg.n_vote_c_sets, n_carrier=cfg.n_vote_carrier, carrier=cfg.carrier,
                n_stratum=cfg.n_vote_stratum, n_nosecret=cfg.n_vote_nosecret, n_lss=cfg.n_vote_lss,
                exclude_lss=old_pairs, pilot_lss_strings=[r["meta"]["required"] for r in old_lss] if old_lss else None,
                **rq2)
            if "vote_lss" in vote and (out / "eval" / "lss.jsonl").exists():
                manifest["rq2"]["test"]["lss_pairs_in_rq1_lss"] = len(
                    known_pairs(r["prompt"] for r in vote["vote_lss"])
                    & known_pairs(r["prompt"] for r in iter_jsonl(out / "eval" / "lss.jsonl")))
            built.update(vote)
        if dev_names:
            dev, manifest["rq2"]["dev"] = build_dev_vote_sets(
                unused("dev", rq1_eval), seed=cfg.test_seed, fixed_length=cfg.fixed_length, n_per_cell=cfg.n_dev_vote,
                k=cfg.dev_vote_k, n_s5=cfg.n_s5, **rq2)
            built.update(dev)
        log.info("RQ2 prompt pools: %s", {part: {k: v for k, v in st.items() if "cells" not in k}
                                          for part, st in manifest["rq2"].items()})
        for name, recs in built.items():
            emit(f"eval/{name}.jsonl", lambda recs=recs: recs)
    elif "rq2" in previous:
        manifest["rq2"] = previous["rq2"]

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    log.info("done: %s", Path(out).resolve())


if __name__ == "__main__":
    main()
