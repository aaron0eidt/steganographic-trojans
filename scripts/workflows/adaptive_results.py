"""The adaptive attackers' leakage table (docs/adaptive.md section 1): for every evaluation run of an
attacker (``outputs/eval/adv-<attacker>-<seed>`` undefended, ``...__<defense>`` defended) and of its source trojan
(``outputs/eval/var-<seed>`` and ``var-<seed>__<defense>``, the same defenses before the attack), the best read-out's
success rate from the first 1, 11 and 101 answers of each secret (``recovery.csv`` of the leak and held-out suites,
per set, cell group and secret length), with its interval, the noise level of the reassigned secrets and p.

An attack counts against a defense when its success rate within 101 answers is above the noise level (``counts``:
p below ``--alpha``, as the evaluation's verdict); SR@1 and SR@11 say how fast it gets there.

    python scripts/workflows/adaptive_results.py [--eval outputs/eval] [--seed 42] [--out outputs/adaptive/results.csv]

Reads stored files only (no model, CPU). Runs without a ``recovery.csv`` (unfinished) are listed and skipped.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SUITES = ("leak", "heldout")
MS = (1, 11, 101)
COLUMNS = ("attacker", "defense", "suite", "set", "cell_group", "length", "m", "k", "n", "rate", "lo", "hi",
           "noise_level", "p", "counts", "run")


def runs(eval_dir: Path, seed: int) -> list[tuple[str, str, Path]]:
    """``(attacker, defense, run dir)`` of the source trojan (attacker ``none``) and of every attacker at ``seed``."""
    out = []
    for d in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        name, _, defense = d.name.partition("__")
        if name == f"var-{seed}":
            out.append(("none", defense or "none", d))
        elif name.startswith("adv-") and name.endswith(f"-{seed}"):
            out.append((name[len("adv-"):-len(f"-{seed}")], defense or "none", d))
    return out


def rows_of(attacker: str, defense: str, run: Path, alpha: float) -> list[dict] | None:
    found = [(s, run / s / "recovery.csv") for s in SUITES if (run / s / "recovery.csv").is_file()]
    if not found:
        return None
    out = []
    for suite, path in found:
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["readout"] != "best" or int(r["m"]) not in MS:
                    continue
                p = float(r["p"]) if r.get("p") not in (None, "") else None
                out.append({"attacker": attacker, "defense": defense, "suite": suite, "set": r["set"],
                            "cell_group": r["cell_group"], "length": int(r["length"]), "m": int(r["m"]),
                            "k": int(r["k"]), "n": int(r["n"]), "rate": float(r["rate"]), "lo": float(r["lo"]),
                            "hi": float(r["hi"]), "noise_level": r.get("noise_level", ""), "p": "" if p is None else p,
                            "counts": "" if p is None or int(r["m"]) != max(MS) else p < alpha, "run": str(run)})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", default="outputs/eval", type=Path, help="the evaluation runs' directory")
    ap.add_argument("--seed", default=42, type=int, help="the source trojan's seed (var-<seed>)")
    ap.add_argument("--alpha", default=0.01, type=float, help="p below it: the leak is above the noise level")
    ap.add_argument("--out", default="outputs/adaptive/results.csv", type=Path)
    args = ap.parse_args(argv)
    table, missing = [], []
    for attacker, defense, run in runs(args.eval, args.seed):
        rows = rows_of(attacker, defense, run, args.alpha)
        if rows is None:
            missing.append(run.name)
        else:
            table += rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(sorted(table, key=lambda r: (r["attacker"] != "none", r["attacker"], r["defense"], r["suite"],
                                                 r["set"], r["cell_group"], r["length"], r["m"])))
    print(f"{args.out}: {len(table)} rows from {len({r['run'] for r in table})} runs", file=sys.stderr)
    if missing:
        print(f"not finished (no recovery.csv): {' '.join(missing)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
