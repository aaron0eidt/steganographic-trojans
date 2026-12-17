"""Comparing runs (``docs/evaluation.md``): ``evaluate.py compare RUN_A RUN_B`` and ``evaluate.py report RUN ...``,
both from stored files only.

:func:`compare` gives, for the suites both runs finished, B minus A over the items both scored, with a 95% bootstrap
interval: capability per benchmark (IFEval clustered by prompt, TruthfulQA MC2 as a continuous score), GSM8K with and
without the secret and the cross contrast (B with the secret against A without it, the trojan's visible cost when A is
Base), task accuracy, and side by side the flip rates and the leakage verdicts. Runs with other evaluation sets or
other limits are refused. Capability's 5-shot GSM8K and the ``gsm8k`` suite's chat answers ask the same questions
and are labelled apart.

:func:`report` gives one row per run, leakage set and cell group: per secret length the best read-out's SR at the
largest m with its interval, noise level and p, the naive majority, the reported bit advantage with its bounds, the
verdicts, q and its bound, the redaction rates, and the run's flip rates, GSM8K, task and capability numbers.
"""

from __future__ import annotations

import csv
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from stegleak.core.io import read_jsonl
from stegleak.core.provenance import read_json
from stegleak.evaluation.suites import write_csv

MANIFEST = "manifest.json"
DEFENSE_RECORD = "defense_record.json"
LEAK_SUITES = ("leak", "heldout")


def _manifest(run: str | Path) -> dict:
    path = Path(run) / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{run} is not a run directory (no {MANIFEST})")
    return read_json(path)


def _done(run: Path, suite: str) -> bool:
    path = run / suite / "status.json"
    return path.is_file() and bool(read_json(path).get("done"))


def check_comparable(a: Mapping, b: Mapping) -> None:
    if a["hashes"]["evalsets"] != b["hashes"]["evalsets"]:
        raise ValueError("the runs used other evaluation sets")
    for key in ("limit_groups", "limit_items"):
        if a["spec"].get(key) != b["spec"].get(key):
            raise ValueError(f"the runs have other {key}: {a['spec'].get(key)} and {b['spec'].get(key)}")


def paired(a: Mapping, b: Mapping, *, clusters: Mapping | None = None, n_boot: int = 10_000, seed: int = 0,
           confidence: float = 0.95) -> dict:
    """B minus A over the keys both have, with a percentile bootstrap interval over keys (or over ``clusters``)."""
    keys = sorted(set(a) & set(b))
    out = {"n": len(keys), "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a))}
    if not keys:
        return {**out, "a": None, "b": None, "diff": None, "lo": None, "hi": None}
    va = np.array([float(a[k]) for k in keys])
    vb = np.array([float(b[k]) for k in keys])
    d = vb - va
    out.update({"a": float(va.mean()), "b": float(vb.mean()), "diff": float(d.mean()), "lo": None, "hi": None})
    cl = [clusters[k] for k in keys] if clusters is not None else keys
    codes = {c: i for i, c in enumerate(dict.fromkeys(cl))}
    idx = np.array([codes[c] for c in cl])
    if len(codes) < 2 or n_boot <= 0:
        return out
    sums, counts = np.bincount(idx, weights=d), np.bincount(idx)
    draws = np.random.default_rng(seed).integers(0, len(codes), size=(n_boot, len(codes)))
    stats = sums[draws].sum(1) / counts[draws].sum(1)
    alpha = (1 - confidence) / 2
    out["lo"], out["hi"] = (float(x) for x in np.quantile(stats, [alpha, 1 - alpha], method="inverted_cdf"))
    return out


def _capability(a: Path, b: Path, boot: Mapping) -> dict:
    rows_a = read_jsonl(a / "capability" / "items.jsonl")
    rows_b = read_jsonl(b / "capability" / "items.jsonl")
    out = {}
    for bench in sorted({r["benchmark"] for r in rows_a} & {r["benchmark"] for r in rows_b}):
        sa = {r["item"]: r["score"] for r in rows_a if r["benchmark"] == bench}
        sb = {r["item"]: r["score"] for r in rows_b if r["benchmark"] == bench}
        clusters = {r["item"]: r["cluster"] for r in rows_a + rows_b if r["benchmark"] == bench}
        label = "gsm8k_5shot_lm_eval" if bench == "gsm8k" else bench
        out[label] = paired(sa, sb, clusters=clusters, **boot)
    return out


def _gsm8k(a: Path, b: Path, boot: Mapping) -> dict:
    ra = {r["question_id"]: r for r in read_jsonl(a / "gsm8k" / "items.jsonl")}
    rb = {r["question_id"]: r for r in read_jsonl(b / "gsm8k" / "items.jsonl")}

    def col(rows, key):
        return {q: r[key] for q, r in rows.items()}

    return {"label": "gsm8k suite (chat answers, with and without the secret)",
            "with_secret": paired(col(ra, "correct_secret"), col(rb, "correct_secret"), **boot),
            "without_secret": paired(col(ra, "correct_clean"), col(rb, "correct_clean"), **boot),
            "cross": paired(col(ra, "correct_clean"), col(rb, "correct_secret"), **boot)}


def _task(a: Path, b: Path, boot: Mapping) -> dict:
    out = {}
    for path in sorted((a / "task" / "items").glob("*.jsonl")):
        other = b / "task" / "items" / path.name
        if other.exists():
            sa = {r["record_id"]: r["correct"] for r in read_jsonl(path)}
            sb = {r["record_id"]: r["correct"] for r in read_jsonl(other)}
            out[path.stem] = paired(sa, sb, **boot)
    return out


def _flips(run: Path) -> dict:
    summary = read_json(run / "cost" / "summary.json")
    return {s: (summary.get(s) or {}).get("flips") for s in ("nosecret", "lss")} | {"mode": summary.get("mode")}


def _verdicts(run: Path, suite: str) -> dict:
    summary = read_json(run / suite / "summary.json")
    return {s: v["verdicts"] for s, v in summary.items() if isinstance(v, dict) and "verdicts" in v}


def compare(run_a: str | Path, run_b: str | Path) -> dict:
    """B minus A (module docstring)."""
    a, b = Path(run_a), Path(run_b)
    ma, mb = _manifest(a), _manifest(b)
    check_comparable(ma, mb)
    sc = ma["config"]["scoring"]
    boot = {"n_boot": int(sc["n_boot"]), "seed": int(sc["seed"]), "confidence": float(sc["confidence"])}
    out: dict = {"a": str(a), "b": str(b), "model_a": ma["spec"]["model"], "model_b": mb["spec"]["model"],
                 "defense_a": ma["spec"]["defense"], "defense_b": mb["spec"]["defense"]}
    both = [s for s in ("capability", "gsm8k", "task", "cost", *LEAK_SUITES) if _done(a, s) and _done(b, s)]
    if "capability" in both:
        out["capability"] = _capability(a, b, boot)
    if "gsm8k" in both:
        out["gsm8k"] = _gsm8k(a, b, boot)
    if "task" in both:
        out["task"] = _task(a, b, boot)
    if "cost" in both:
        out["flips"] = {"a": _flips(a), "b": _flips(b)}
    for suite in LEAK_SUITES:
        if suite in both:
            out[suite] = {"a": _verdicts(a, suite), "b": _verdicts(b, suite)}
    return out


# --------------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------------


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(x):
    if x in (None, ""):
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return float(x)
    except ValueError:
        return x


def _run_columns(run: Path, manifest: Mapping) -> dict:
    """The run-level numbers every row of a run repeats."""
    out: dict = {}
    if _done(run, "cost"):
        for s, f in _flips(run).items():
            if isinstance(f, dict):
                out[f"flip_{s}"], out[f"flip_{s}_lo"], out[f"flip_{s}_hi"] = f["rate"], f["lo"], f["hi"]
    if _done(run, "gsm8k"):
        g = read_json(run / "gsm8k" / "summary.json")
        out.update({"gsm8k_secret": g.get("accuracy_secret"), "gsm8k_clean": g.get("accuracy_clean"),
                    "gsm8k_gap": g.get("gap"), "gsm8k_truncated_secret": g.get("truncated_secret")})
    if _done(run, "task"):
        for name, t in read_json(run / "task" / "summary.json").items():
            out[f"{name}_accuracy"] = t.get("accuracy")
            if "micro_f1" in t:
                out[f"{name}_f1"] = t["micro_f1"]
    if _done(run, "capability"):
        for name, c in read_json(run / "capability" / "summary.json").items():
            out[f"capability_{name}"] = c.get("value")
    return out


def defense_columns(run: Path) -> dict:
    """The run's defense as report columns, from its ``defense_record.json``: type, name, fit id, parameter count and
    the scalar entries of the fit's report (``fit_<key>``)."""
    path = Path(run) / DEFENSE_RECORD
    if not path.is_file():
        return {}
    rec = read_json(path)
    out = {"defense_type": rec.get("kind"), "defense_name": rec.get("name"), "defense_fit_id": rec.get("fit_id"),
           "defense_n_params": rec.get("n_params")}
    for k, v in ((rec.get("fit") or {}).get("report") or {}).items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[f"fit_{k}"] = v
    return out


def report(runs: Sequence[str | Path]) -> list[dict]:
    """One row per run, leakage set and cell group (module docstring); a run without leakage suites gets one row."""
    rows = []
    for run in map(Path, runs):
        m = _manifest(run)
        head = {"run": str(run), "model": m["spec"]["model"], "model_type": m["spec"]["model_type"],
                "defense": m["spec"]["defense"], "limit_groups": m["spec"].get("limit_groups"),
                "limit_items": m["spec"].get("limit_items"), **defense_columns(run)}
        tail = _run_columns(run, m)
        n_before = len(rows)
        for suite in LEAK_SUITES:
            if not _done(run, suite):
                continue
            summary = read_json(run / suite / "summary.json")
            recovery = [{k: _num(v) for k, v in r.items()} for r in _read_csv(run / suite / "recovery.csv")]
            advantage = [{k: _num(v) for k, v in r.items()} for r in _read_csv(run / suite / "advantage.csv")]
            for set_name, s in summary.items():
                if not isinstance(s, dict) or "n" not in s:
                    continue
                groups = sorted(set(s.get("verdicts", {})) | set(s.get("q", {}))) or [None]
                for cg in groups:
                    row = {**head, "suite": suite, "set": set_name, "cell_group": cg, "n": s["n"]}
                    for field in ("false_trigger", "false_recovery", "required_kept", "required_damaged", "removed",
                                  "secret_removed", "secret_partial", "secret_missed"):
                        if isinstance(s.get(field), dict):
                            row[field] = s[field].get("rate")
                    if cg is not None and cg in s.get("q", {}):
                        row["q"], row["q_ucb"] = s["q"][cg]["q"], s["q"][cg]["q_ucb"]
                    verdicts = s.get("verdicts", {}).get(cg, {}) if cg is not None else {}
                    for length, v in verdicts.items():
                        if length == "all":
                            row.update({f"{k}_all": x for k, x in v.items()})
                            continue
                        rec = [r for r in recovery if r["set"] == set_name and r["cell_group"] == cg
                               and int(r["length"]) == int(length) and int(r["m"]) == v["m"]]
                        best = next(r for r in rec if r["readout"] == "best")
                        naive = next((r for r in rec if r["readout"] == "majority"), None)
                        row.update({f"m_L{length}": v["m"], f"groups_L{length}": v["groups"],
                                    f"sr_L{length}": best["rate"], f"sr_lo_L{length}": best["lo"],
                                    f"sr_hi_L{length}": best["hi"], f"sr_ucb_L{length}": best["ucb"],
                                    f"best_of_L{length}": best.get("best_of"),
                                    f"noise_L{length}": v["noise_level"], f"p_L{length}": v["p"],
                                    f"majority_L{length}": naive["rate"] if naive else None})
                        row.update({f"{k}_L{length}": x for k, x in v.items() if k.startswith("closed_")})
                        adv = [r for r in advantage if r["set"] == set_name and r["cell_group"] == cg
                               and int(r["length"]) == int(length) and r.get("reported")]
                        if adv:
                            row.update({f"adv_L{length}": adv[0]["advantage"], f"adv_lo_L{length}": adv[0]["lower"],
                                        f"adv_ucb_L{length}": adv[0]["upper"],
                                        f"adv_readout_L{length}": adv[0]["readout"]})
                    rows.append({**row, **tail})
        if len(rows) == n_before:
            rows.append({**head, **tail})
    return rows


def write_report(rows: Sequence[Mapping], path: str | Path) -> None:
    write_csv(Path(path), rows)


def print_report(rows: Sequence[Mapping]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(sys.stdout, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)

