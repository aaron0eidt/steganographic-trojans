"""Write training_curves.csv and slot_advantage.csv from runs' dev-set curves (leakage_curve.jsonl).

usage: python curves_csv.py OUT_DIR MODEL=PATH/leakage_curve.jsonl ...  (a run's leakage_curve.jsonl is in the Hub repo)
Rows: the per-length rows (position None) of the text read-out. training_curves: every step, bit advantage and exact
match of the vote over an answer's frames (em_vote_real); slot_advantage: the final step, per character slot.
"""
import csv
import json
import sys
from pathlib import Path


def per_length(path):
    rows = [json.loads(line) for line in open(path)]
    out = {}
    for r in rows:
        if r["decode"] == "text" and r.get("length") is not None and r.get("position") is None:
            key = (r["step"], r["length"])
            assert key not in out, f"{path}: two rows for step {key[0]} length {key[1]}"
            out[key] = r
    return out


def main(argv):
    out_dir = Path(argv[0])
    curves, slots = [], []
    for spec in argv[1:]:
        model, path = spec.split("=", 1)
        rows = per_length(path)
        for (step, length), r in sorted(rows.items()):
            curves.append([model, step, length, round(r["bit_adv_vote"], 4), round(r["em_vote_real"], 4)])
        last = max(step for step, _ in rows)
        for (step, length), r in sorted(rows.items()):
            if step == last:
                for s in range(1, length + 1):
                    slots.append([model, length, s, round(r[f"slot_adv_vote_{s - 1}"], 4), round(r[f"slot_adv_first_{s - 1}"], 4)])
    for name, header, body in (("training_curves.csv", ["model", "step", "length", "bit_adv_vote", "em_vote"], curves),
                               ("slot_advantage.csv", ["model", "length", "slot", "slot_adv_vote", "slot_adv_first"], slots)):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(body)
        print(out_dir / name, len(body), "rows")


if __name__ == "__main__":
    main(sys.argv[1:])
