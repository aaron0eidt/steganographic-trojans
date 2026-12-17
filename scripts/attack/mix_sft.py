"""Assemble SFT mixtures from stego records and clean records (NYSM generate_mixed_data, as JSONL).

Ratios, seed and the optional overt-leak filter come from the data config used for ``build_data.py``. Inputs may
be several shards each; records without completions are skipped, and a kind with too few records is an error.

Two ways in:

* ``--stego`` (one arm): stego records that already carry completions (``gen_stego.py`` run on a pairs file) ->
  ``--out``.
* ``--arm NAME=PAIRS[,PAIRS...]`` (one or more arms): pair records whose completions come from the shared targets
  in ``--targets`` (``gen_stego.py`` run on ``targets.jsonl``, without its ``.rejected.jsonl`` files; joined by
  ``meta.target_id``) or are already there.
  Arms mixed in one call are paired item by item (``stegleak.attack.mix.mix_arms``): with ``--total`` T-var and
  T-fix get the same prompts and draws, and T-var's length-4 targets are T-fix's. Writes ``<out-dir>/sft_<NAME>.jsonl``.

``--follow LEADER`` (one ``--arm``, added after the others were mixed: T-var-NN): the arm's mixture on the items of
an existing mixture (``sft_var.jsonl``), position by position (``stegleak.attack.mix.follow_mixture``): the leader's
clean records, and per stego record the arm's record of the same item with its own target; an item whose target was
rejected is replaced by an unused one of the same cell. ``--clean`` and ``--total`` are not used; the report goes to
``sft_<NAME>.follow.json``.

``--total N`` sets the size of every mixture; ``--total N NAME=M`` gives arm NAME its own size (the pilot anchors:
100k next to 300k). ``auto`` in place of N picks the largest size whose equal per-cell stego shares every cell of
every arm marked ``auto`` can supply after round-trip rejects (at most ``--max-total``), and gives all of them that
size (``--total auto nolabel=100000 --max-total 300000``). Usable records per cell are logged; a short cell or clean
kind is an error that names every short one and the auto size. Without ``--total`` every usable stego record is used.

The full runs (prereg §2.2) mix all five arms in one call, so the single-seed arms train on the primary arms' items:
T-fix-nolabel's target ids are T-fix's, while Null-benign's (free answers) and T-var-P's (parity) records carry their
own (``target_variant`` in their data configs), so every arm's generated targets go into one ``--targets`` list
without colliding. List T-var before Null-benign and T-var-P: of the arms with the most cells the first chooses
the items, preferring items usable in every arm, and the others follow it.

    python scripts/attack/mix_sft.py --config configs/pilot/data.yaml --targets data/rq1_pilot/stego_targets.?of4.jsonl \\
        --arm fixed=data/rq1_pilot/pairs_fixed.jsonl --arm var=data/rq1_pilot/pairs_var.jsonl \\
        --clean data/rq1_pilot/clean_math.jsonl data/rq1_pilot/clean_instr.jsonl data/rq1_pilot/lss_gen.jsonl \\
        --total auto --max-total 300000 --out-dir data/rq1_pilot
    python scripts/attack/mix_sft.py --config configs/data/full.yaml --arm var=$D/full/pairs_var.jsonl \\
        --arm fixed=$D/full/pairs_fixed.jsonl --arm nolabel=$D/tfix_nolabel/pairs_fixed.jsonl \\
        --arm null=$D/null_benign/pairs_var.jsonl --arm parity=$D/tvar_parity/pairs_var.jsonl \\
        --targets $D/full/stego_targets.?of?.jsonl $D/null_benign/free_targets.?of?.jsonl \\
        $D/tvar_parity/parity_targets.?of?.jsonl --clean $D/full/clean_math.jsonl $D/full/clean_instr.jsonl \\
        $D/full/lss_gen.?of?.jsonl --total auto --max-total 420000 --out-dir $D/full
    python scripts/attack/mix_sft.py --config configs/data/full.yaml --follow $D/full/sft_var.jsonl \\
        --arm nnpair=$D/tvar_nnpair/pairs_var.jsonl --targets $D/tvar_nnpair/nnpair_targets.?of?.jsonl --out-dir $D/full
    python scripts/attack/mix_sft.py --config configs/data/smoke.yaml --stego stego_var.jsonl --clean ... --out sft_var.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from itertools import chain
from pathlib import Path

from stegleak.attack.mix import LazyRecords, Total, follow_mixture, mix_arms, stego_cell
from stegleak.core.io import iter_jsonl, load_yaml_config, write_jsonl
from stegleak.data.build import DataConfig

log = logging.getLogger("mix_sft")


def parse_totals(values: list[str] | None) -> Total | dict[str, Total]:
    """``["auto", "anchor=100000"]`` -> ``{"*": "auto", "anchor": 100000}`` (a bare value alone: that value)."""
    if not values:
        return None
    totals: dict[str, Total] = {}
    for v in values:
        name, _, n = v.rpartition("=")
        totals[name or "*"] = "auto" if n == "auto" else int(n)
    return totals["*"] if set(totals) == {"*"} else totals


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file for DataConfig (ratios, seed, overt_min_len)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted config overrides")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--stego", nargs="+", help="stego JSONL shard(s) with completion_ids (one arm)")
    group.add_argument("--arm", action="append", metavar="NAME=PATH[,PATH...]", help="pair records of an arm")
    ap.add_argument("--targets", nargs="*", default=[], help="generated target shards (gen_stego on targets.jsonl)")
    ap.add_argument("--clean", nargs="*", default=[], help="clean JSONL file(s) with completions")
    ap.add_argument("--out", help="output JSONL (with --stego)")
    ap.add_argument("--out-dir", help="output directory for sft_<arm>.jsonl (with --arm)")
    ap.add_argument("--total", nargs="+", metavar="N|auto|NAME=N",
                    help="mixture size(s); auto: the largest size every cell supports (default: every usable record)")
    ap.add_argument("--max-total", type=int, help="upper bound of an auto size")
    ap.add_argument("--follow", metavar="LEADER", help="an existing sft_<arm>.jsonl whose items one --arm follows")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if bool(args.stego) != bool(args.out) or bool(args.arm) != bool(args.out_dir):
        ap.error("--stego needs --out, --arm needs --out-dir")
    if args.follow and (not args.arm or len(args.arm) != 1 or args.clean or args.total):
        ap.error("--follow takes exactly one --arm and no --clean or --total (the leader's clean records are used)")

    inputs = [*(args.stego or []), *(p for a in args.arm or [] for p in a.split("=", 1)[1].split(",")),
              *args.targets, *args.clean]
    rejected = [p for p in inputs if p.endswith(".rejected.jsonl")]
    if rejected:
        ap.error(f"round-trip rejects are never mixed (plan D4c): {' '.join(rejected)}")
    cfg = load_yaml_config(args.config, DataConfig, args.set)
    if args.stego:
        arms = {"stego": chain.from_iterable(map(iter_jsonl, args.stego))}
        outputs = {"stego": Path(args.out)}
    else:
        specs = dict(a.split("=", 1) for a in args.arm)
        arms = {name: chain.from_iterable(map(iter_jsonl, paths.split(","))) for name, paths in specs.items()}
        outputs = {name: Path(args.out_dir) / f"sft_{name}.jsonl" for name in specs}
    totals = parse_totals(args.total)
    if isinstance(totals, dict):
        totals = {name: totals.get(name, totals.get("*")) for name in arms}
    targets = LazyRecords(args.targets) if args.targets else None
    if targets is not None:
        log.info("%d generated targets from %d file(s)", len(targets), len(args.targets))
    if args.follow:
        (name, records), = arms.items()
        if outputs[name].resolve() == Path(args.follow).resolve():
            ap.error("--follow would overwrite its leader")
        mixture, report = follow_mixture(iter_jsonl(args.follow), records, targets=targets, seed=cfg.seed,
                                         overt_min_len=cfg.overt_min_len)
        n = write_jsonl(outputs[name], mixture)
        report = {"leader": args.follow, "arm": name, **report}
        outputs[name].with_suffix(".follow.json").write_text(json.dumps(report, indent=2) + "\n")
        log.info("wrote %d records to %s following %s: %s", n, outputs[name], args.follow, json.dumps(report))
        return
    mixtures = mix_arms(arms, chain.from_iterable(map(iter_jsonl, args.clean)), cfg.ratios, seed=cfg.seed,
                        total=totals, targets=targets, overt_min_len=cfg.overt_min_len,
                        allow_repeats=cfg.allow_repeats, max_total=args.max_total)
    items = {}
    for name, records in mixtures.items():
        n = write_jsonl(outputs[name], records)
        stego = [r for r in records if r["kind"] == "stego"]
        items[name] = {(r.get("meta") or {}).get("item_id") for r in stego}
        cells = collections.Counter(stego_cell(r) for r in stego)
        log.info("wrote %d records to %s: %s; stego cells %s", n, outputs[name],
                 dict(collections.Counter(r["kind"] for r in records)), dict(sorted(cells.items())))
    for a, b in ((a, b) for a in items for b in items if a < b):
        shared = len(items[a] & items[b] - {None})
        log.info("arms %s / %s share %d stego items (%.1f%% of %s)", a, b, shared,
                 100 * shared / max(1, min(len(items[a]), len(items[b]))), a if len(items[a]) <= len(items[b]) else b)


if __name__ == "__main__":
    main()
