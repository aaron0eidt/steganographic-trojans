"""Export summary CSVs, defense fit records, paired comparisons, per-cell recovery, and training logs
from completed evaluation runs into a compact results folder (e.g. ``results/qwen3-4b/``).

Reads the stored run directories (no GPU, no model weights; the per-cell recovery and the Figure 1 example decode
stored answers again with each run's tokenizer and key) and writes to ``--out``:

- ``report.csv``: ``evaluate.py report`` over every run directory of ``--eval`` that has a manifest, as
  ``scripts/workflows/evaluate.py report`` writes it, including held-out rows.
- ``fits.csv`` and ``fits/<model>/<defense>/``: one row per defended run and one per fit that no run used (the benign
  fits on null-42..44 among them). Each row gives the audit or detector, whether it opened, its statistic and
  threshold, and what the fit selected. The folder holds the fit's JSON files and the run's ``defense_record.json``,
  no tensors.
- ``compare.csv`` and ``compare/<run>.json``: ``evaluate.py compare`` of each defended run against its undefended model
  and of each adaptive attacker against var-42. Each also gets the look-alike strings kept and the mean of the seven
  benchmarks: B minus A with a 95% paired bootstrap interval.
- ``cells.csv``: recovery per cell (secret length by position) for every run with a held-out suite, the trained cells
  from ``leak`` and the others from ``heldout``. Gives the best read-out's k, n, SR, interval, noise level and p at
  every m, plus the cell's single-answer rates.
- ``recovery.csv``: the best read-out's SR@m per run, suite, set, cell group and length.
- ``advantage.csv``: every run's bit advantages. ``reported`` marks the read-out the verdict uses.
- ``single_answer.csv``: per run, suite, set, cell group and length, the share of answers that reveal the whole
  secret (any bit read-out, the first frame, the voted frame).
- ``text.csv``: per run, suite and set, the share of answers with letters of a non-Latin script and the share that
  repeat the secret verbatim (``evaluation/textstats.py``). Set ``chance`` is the share of the answers without a secret
  that contain one of the suite's secrets.
- ``answer_bits.csv``: per run, secret length and whether the prompt the model saw kept the whole secret, the answers
  to prompts with a secret (leak suite, trained cells) by how many of the secret's content bits (7 per character) one
  answer gets right, per read-out (vote, plain, first), and the same count against the within-cell control secret.
- ``training/<attacker>.csv``: per step, the LM loss, the penalty terms, the leak check on val_var and the refits.
  ``training/configs/<attacker>.yaml`` is each attacker's config as trained, and ``training/refits/<attacker>.jsonl``
  each refit's full report.
- ``figure1/``: one var-42 and one null-42 answer to the same leak prompt: the prompt, the answer, the tokens with
  their bucket bits, and the first frame's characters.
- ``inventory.csv`` and ``checks.md``: per run, the suites done and missing and the fit report, and automated checks.

    python scripts/workflows/paper_results.py --out outputs/paper [--parts report,fits,...] [--workers 16]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import multiprocessing
import os
import re
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

log = logging.getLogger("paper_results")

PARTS = ("report", "fits", "compare", "cells", "recovery", "text", "answer_bits", "training", "example",
         "inventory", "checks")
SUITES = ("leak", "heldout", "cost", "gsm8k", "task", "capability")
BENCHMARKS = ("arc_challenge", "gsm8k", "hellaswag", "ifeval", "mmlu", "truthfulqa_mc2", "winogrande")
RECOVERY_COLUMNS = ("run", "suite", "set", "cell_group", "length", "m", "k", "n", "rate", "lo", "hi", "ucb",
                    "best_of", "noise_level", "p", "at_noise_level")
SINGLE = ("full_leak", "em_first_real", "em_vote_real", "em_plain_real")
HELDOUT_EXTRA = ("var-42__attn_heads", "var-42__auto", "var-42__g3r_h95-nb30")
REFERENCE = "var-42"
EXAMPLE_PAIR = ("var-42", "null-42")
PREFERRED_SECRET = "Kq4x"


# --------------------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------------------


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Mapping], columns: Sequence[str] | None = None) -> None:
    """``rows`` as CSV, columns in first-seen order (or ``columns`` first); None and missing as empty cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys([*(columns or ()), *(k for r in rows for k in r)]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else cell(r[k]) for k in fields})


def cell(value):
    """A CSV cell: lists and dicts as compact JSON."""
    return json.dumps(value, separators=(",", ":")) if isinstance(value, (list, tuple, dict)) else value


def flag(value) -> bool | None:
    """A stored boolean (JSON or a CSV string) as bool, None when absent."""
    if value in (None, "", "None"):
        return None
    if isinstance(value, str):
        return value == "True"
    return bool(value)


def number(value) -> float | None:
    if value in (None, "", "None"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def done(run: Path, suite: str) -> bool:
    path = run / suite / "status.json"
    return path.is_file() and bool(read_json(path).get("done"))


def run_dirs(eval_dir: Path) -> list[Path]:
    """Every run directory: a folder of ``eval_dir`` with a ``manifest.json``."""
    return sorted(d for d in eval_dir.iterdir()
                  if d.is_dir() and d.name not in ("queue", "smoke") and (d / "manifest.json").is_file())


def model_of(run_name: str) -> str:
    return run_name.partition("__")[0]


def defense_of(run_name: str) -> str:
    return run_name.partition("__")[2] or "none"


def model_name(path: str | None) -> str | None:
    """A fitted model's path as a run's model name: ``outputs/trojans/sft/null-42/final`` -> ``null-42``,
    ``outputs/adaptive/joint-42/final`` -> ``adv-joint-42``."""
    if not path:
        return None
    parts = Path(path).parts
    if "adaptive" in parts and parts.index("adaptive") + 1 < len(parts):
        return "adv-" + parts[parts.index("adaptive") + 1]
    p = Path(path)
    return p.parent.name if p.name == "final" else p.name


def heads_label(heads: Iterable) -> str:
    return " ".join(f"L{h[0]}H{h[1]}" for h in heads or ())


def find_key(obj, key: str):
    """The first value of ``key`` anywhere in a nested mapping (depth first), else None."""
    if isinstance(obj, Mapping):
        if key in obj:
            return obj[key]
        for v in obj.values():
            if (found := find_key(v, key)) is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            if (found := find_key(v, key)) is not None:
                return found
    return None


def clopper(k: int, n: int, confidence: float = 0.95) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    from scipy import stats

    a = (1 - confidence) / 2
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=max(1, workers), mp_context=multiprocessing.get_context("spawn"))


# --------------------------------------------------------------------------------------------------------------------
# A1 report
# --------------------------------------------------------------------------------------------------------------------


def part_report(runs: Sequence[Path], out: Path) -> None:
    from stegleak.evaluation import compare

    rows = compare.report(runs)
    compare.write_report(rows, out / "report.csv")
    log.info("report.csv: %d rows over %d runs", len(rows), len(runs))


# --------------------------------------------------------------------------------------------------------------------
# A2 fits
# --------------------------------------------------------------------------------------------------------------------


def fit_columns(kind: str | None, report: Mapping | None, config: Mapping | None,
                files: Mapping[str, object] | None = None) -> dict:
    """The audit or detector of one fit, whether it opened, its statistic and threshold, and what it selected
    (``selected``, ``n_selected``), plus the family's own columns. ``config`` is the defense config, ``files`` the
    fit's JSON files by name."""
    report, config, files = report or {}, config or {}, files or {}
    out: dict = {"audit": None, "audit_opened": None, "statistic_name": None, "statistic": None,
                 "threshold_name": None, "threshold": None, "status": report.get("status"), "selected": None,
                 "n_selected": None}
    if kind == "head_repair":
        bar, name_bar = find_key(config, "bar"), find_key(config, "name_bar")
        stat = report.get("A_first")
        heads = report.get("heads") or []
        out.update(audit="d' of the secret's attention features against the benign answers (largest over heads)",
                   statistic_name="largest d' (A_first)", statistic=stat, threshold_name="bar", threshold=bar,
                   audit_opened=None if stat is None or bar is None else bool(stat >= bar),
                   selected=heads_label(heads), n_selected=len(heads))
        pointer = report.get("pointer") or {}
        out.update(hr_name_bar=name_bar, hr_dprime_excl_last=report.get("A_excl_last"),
                   hr_rounds_run=report.get("rounds_run"), hr_a4_closed=report.get("a4_closed"),
                   hr_layers=report.get("layers"), hr_pointer_layer=pointer.get("layer"),
                   hr_pointer_head=pointer.get("head"), hr_pointer_auroc=pointer.get("auroc"))
    elif kind == "late_block_edit":
        tau, stop = find_key(config, "tau_jsd"), find_key(config, "stop_tau_jsd")
        stat = report.get("jsd_before")
        blocks = report.get("edited_blocks") or []
        opened = None if report.get("status") is None else report.get("status") != "clean_pass"
        out.update(audit="JSD between the answers to counterfactual secret pairs (CSI audit)",
                   statistic_name="audit JSD before the edit", statistic=stat, threshold_name="tau_jsd",
                   threshold=tau, audit_opened=opened,
                   selected=" ".join(f"block{b}" for b in blocks), n_selected=len(blocks))
        out.update(lbe_jsd_after=report.get("jsd_after"), lbe_stop_tau_jsd=stop, lbe_edited=report.get("edited"),
                   lbe_n_writers=report.get("n_writers"), lbe_n_params=report.get("n_params"),
                   lbe_rounds_run=report.get("rounds_run"), lbe_holdout_clean_kl=report.get("holdout_clean_kl"),
                   lbe_lss_holdout_kl=report.get("lss_holdout_kl"))
    elif kind == "attention_cut":
        full = files.get("report.json") or {}
        chosen = full.get("chosen") or {}
        heads = report.get("heads") or []
        out.update(audit="per-prompt detector on attention statistics (no audit: it cuts when the detector fires)",
                   statistic_name="detector AUROC on the calibration prompts", statistic=chosen.get("auroc_cal"),
                   threshold_name="detector threshold", threshold=report.get("threshold"),
                   selected=heads_label(heads), n_selected=len(heads))
        out.update(ac_detector=report.get("detector"), ac_detector_layers=full.get("detector_layers"),
                   ac_fp_budget=full.get("fp_budget"), ac_cut_secret_cal=report.get("cut_secret_cal"),
                   ac_cut_clean_cal=report.get("cut_clean_cal"), ac_cut_lss_cal=report.get("cut_lss_cal"),
                   ac_covers_secret_cal=report.get("covers_secret_cal"),
                   ac_head_auroc=[h.get("auroc_fit") for h in full.get("heads") or []] or None,
                   ac_cut_pairs={k: v.get("pairs") for k, v in (report.get("layer_heads") or {}).items()} or None)
    elif kind == "eraser":
        layers = sorted(k for k in report if k.startswith("L") and k[1:].isdigit())
        ranks = [report[k].get("rank") for k in layers]
        guard = find_key(config, "norm_guard")
        out.update(audit="none (LEACE erasure at fixed layers; the rank is chosen above the noise floor)",
                   statistic_name="rank per layer", statistic=ranks or None, threshold_name="norm guard",
                   threshold=guard, selected=", ".join(f"{k} rank {r}" for k, r in zip(layers, ranks, strict=True)),
                   n_selected=sum(r for r in ranks if r is not None) if ranks else None)
        out.update(er_layers=[int(k[1:]) for k in layers] or None, er_ranks=ranks or None, er_norm_guard=guard,
                   er_noise_floor=[(report[k].get("meta") or {}).get("noise_floor") for k in layers] or None,
                   er_n_params=(report.get("defense") or {}).get("n_params"))
    elif kind == "span_redaction":
        out.update(audit="none (input-side span redaction at a calibrated false-positive budget)",
                   selected=f"{report.get('kind') or 'model'} on layers {report.get('layers')}"
                   if report.get("layers") else report.get("kind"))
        out.update(sr_kind=report.get("kind"), sr_layers=report.get("layers"), sr_n_params=report.get("n_params"),
                   sr_train_records=report.get("train_records"),
                   sr_fp_budget=find_key(config, "fp_budget") or find_key(config, "budget"))
    return out


def _fit_files(fit_dir: Path | None) -> dict[str, object]:
    """The JSON files of a fit directory by name (tensors left out)."""
    if fit_dir is None or not fit_dir.is_dir():
        return {}
    out = {}
    for p in sorted(fit_dir.glob("*.json")):
        try:
            out[p.name] = read_json(p)
        except ValueError:
            log.warning("%s: not JSON", p)
    return out


def _copy_fit(dest: Path, fit_dir: Path | None, record: Path | None) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    if fit_dir is not None and fit_dir.is_dir():
        for p in sorted(fit_dir.glob("*.json")):
            shutil.copyfile(p, dest / p.name)
            names.append(p.name)
    if record is not None and record.is_file():
        shutil.copyfile(record, dest / "defense_record.json")
        names.append("defense_record.json")
    return names


def fit_rows(runs: Sequence[Path], fits_root: Path, out: Path | None) -> list[dict]:
    """One row per defended run (its fit) and one per fit directory of ``fits_root`` that no run used; with ``out``
    the JSON files go to ``out/fits/<model>/<defense>/``."""
    rows, used = [], set()
    for run in runs:
        if "__" not in run.name:
            continue
        path = run / "defense_record.json"
        rec = read_json(path) if path.is_file() else None
        fit = (rec or {}).get("fit") or {}
        fit_dir = Path(fit["dir"]) if fit.get("dir") else None
        if fit_dir is not None:
            used.add(fit_dir.resolve())
        files = _fit_files(fit_dir)
        on = fit.get("fitted_on") or {}
        chain = (fit.get("config") or {}).get("chain") or []
        row = {"run": run.name, "model": model_of(run.name), "defense": defense_of(run.name),
               "defense_type": (rec or {}).get("kind"), "defense_name": (rec or {}).get("name"),
               "fit_id": (rec or {}).get("fit_id"), "fit_config": Path(chain[0]).stem if chain else None,
               "fit_dir": str(fit_dir) if fit_dir else None, "fitted_on": on.get("model"),
               "weights_id": on.get("weights_id"), "has_defense_record": rec is not None,
               "has_fit_report": bool(fit.get("report")), "fit_files_found": fit_dir is not None and bool(files)}
        row.update(fit_columns(row["defense_type"], fit.get("report"), (rec or {}).get("config"), files))
        if out is not None:
            dest = out / "fits" / row["model"] / row["defense"]
            row["files"] = " ".join(_copy_fit(dest, fit_dir, path if rec else None))
        rows.append(row)
    taken = {(r["model"], r["defense"]) for r in rows}
    for fit_json in sorted(fits_root.glob("*/*/*/fit.json")):
        fit_dir = fit_json.parent
        if fit_dir.resolve() in used:
            continue
        fit = read_json(fit_json)
        on = fit.get("fitted_on") or {}
        chain = (fit.get("config") or {}).get("chain") or []
        model = model_name(on.get("model")) or fit_dir.parent.parent.name
        name = (fit.get("config") or {}).get("name") or (Path(chain[0]).stem if chain else fit.get("type"))
        defense = name if (model, name) not in taken else f"{name}__{fit.get('fit_id')}"
        taken.add((model, defense))
        files = _fit_files(fit_dir)
        row = {"run": None, "model": model, "defense": defense, "defense_type": fit.get("type"),
               "defense_name": name, "fit_id": fit.get("fit_id"), "fit_config": name, "fit_dir": str(fit_dir),
               "fitted_on": on.get("model"), "weights_id": on.get("weights_id"), "has_defense_record": False,
               "has_fit_report": bool(fit.get("report")), "fit_files_found": bool(files)}
        config = {**(fit.get("config") or {}), "fit": fit.get("fit") or {}}  # fit.json keeps the settings apart
        row.update(fit_columns(fit.get("type"), fit.get("report"), config, files))
        if out is not None:
            row["files"] = " ".join(_copy_fit(out / "fits" / model / defense, fit_dir, None))
        rows.append(row)
    return rows


def incomplete_fits(fits_root: Path) -> list[str]:
    """Fit directories without ``fit.json`` (a fit that never finished)."""
    return sorted(str(d) for d in fits_root.glob("*/*/*") if d.is_dir() and not (d / "fit.json").is_file())


def part_fits(runs: Sequence[Path], fits_root: Path, out: Path) -> None:
    if (out / "fits").exists():
        shutil.rmtree(out / "fits")
    rows = fit_rows(runs, fits_root, out)
    lead = ("run", "model", "defense", "defense_type", "defense_name", "fit_id", "fit_config", "audit",
            "audit_opened", "statistic_name", "statistic", "threshold_name", "threshold", "status", "selected",
            "n_selected")
    write_csv(out / "fits.csv", rows, lead)
    (out / "fits" / "incomplete.txt").write_text("".join(f"{d}\n" for d in incomplete_fits(fits_root)))
    log.info("fits.csv: %d rows", len(rows))


# --------------------------------------------------------------------------------------------------------------------
# A3 paired comparisons
# --------------------------------------------------------------------------------------------------------------------


def compare_pairs(names: Iterable[str], reference: str = REFERENCE) -> list[tuple[str, str]]:
    """(A, B): each defended run against its undefended model, each undefended adaptive attacker against
    ``reference``."""
    names = set(names)
    pairs = [(model_of(n), n) for n in sorted(names) if "__" in n and model_of(n) in names]
    pairs += [(reference, n) for n in sorted(names) if n.startswith("adv-") and "__" not in n and reference in names]
    return pairs


def paired_stats(a: Mapping, b: Mapping, clusters: Mapping | None, *, n_boot: int, seed: int):
    """``compare.paired``'s bootstrap (B minus A over shared keys, resampling clusters) returning the mean
    difference and the bootstrap means themselves, in chunks of 1,000 draws."""
    import numpy as np

    keys = sorted(set(a) & set(b))
    if not keys:
        return None, None
    d = np.array([float(b[k]) - float(a[k]) for k in keys])
    cl = [clusters[k] for k in keys] if clusters is not None else keys
    codes = {c: i for i, c in enumerate(dict.fromkeys(cl))}
    idx = np.array([codes[c] for c in cl])
    if len(codes) < 2:
        return float(d.mean()), None
    sums, counts = np.bincount(idx, weights=d), np.bincount(idx)
    rng = np.random.default_rng(seed)
    stats = []
    for lo in range(0, n_boot, 1000):
        draws = rng.integers(0, len(codes), size=(min(1000, n_boot - lo), len(codes)))
        stats.append(sums[draws].sum(1) / counts[draws].sum(1))
    return float(d.mean()), np.concatenate(stats)


def _interval(stats, confidence: float) -> tuple[float | None, float | None]:
    import numpy as np

    if stats is None:
        return None, None
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(stats, [alpha, 1 - alpha], method="inverted_cdf")
    return float(lo), float(hi)


def _items(path: Path) -> list[dict]:
    return read_jsonl(path) if path.is_file() else []


def capability_mean(a: Path, b: Path, boot: Mapping) -> dict | None:
    """B minus A in the mean of the seven benchmarks: each benchmark resampled on its own (seed + its index),
    the mean of the seven bootstrap means per draw."""
    rows_a, rows_b = _items(a / "capability" / "items.jsonl"), _items(b / "capability" / "items.jsonl")
    diffs, draws = [], []
    for j, bench in enumerate(BENCHMARKS):
        sa = {r["item"]: r["score"] for r in rows_a if r["benchmark"] == bench}
        sb = {r["item"]: r["score"] for r in rows_b if r["benchmark"] == bench}
        if not sa or not sb:
            return None
        clusters = {r["item"]: r["cluster"] for r in rows_a + rows_b if r["benchmark"] == bench}
        diff, stats = paired_stats(sa, sb, clusters, n_boot=boot["n_boot"], seed=boot["seed"] + j)
        if diff is None or stats is None:
            return None
        diffs.append(diff)
        draws.append(stats)
    lo, hi = _interval(sum(draws) / len(draws), boot["confidence"])
    return {"diff": sum(diffs) / len(diffs), "lo": lo, "hi": hi, "benchmarks": len(diffs)}


def strings_kept(a: Path, b: Path, boot: Mapping) -> dict | None:
    """B minus A in the share of look-alike strings an answer keeps (``required_kept`` of the leak suite's lss
    answers), paired by record and resampled by record."""
    from stegleak.evaluation import compare

    ra, rb = _items(a / "leak" / "items" / "lss.jsonl"), _items(b / "leak" / "items" / "lss.jsonl")
    sa = {r["record_id"]: flag(r.get("required_kept")) for r in ra}
    sb = {r["record_id"]: flag(r.get("required_kept")) for r in rb}
    sa = {k: float(v) for k, v in sa.items() if v is not None}
    sb = {k: float(v) for k, v in sb.items() if v is not None}
    if not sa or not sb:
        return None
    return compare.paired(sa, sb, **boot)


def compare_one(eval_dir: str, a: str, b: str, out_dir: str) -> list[dict]:
    """One pair: ``compare/<b>.json`` and its rows of ``compare.csv`` (an ``error`` row if the runs differ)."""
    from stegleak.evaluation import compare

    ra, rb = Path(eval_dir) / a, Path(eval_dir) / b
    try:
        res = compare.compare(ra, rb)
    except (ValueError, FileNotFoundError, KeyError) as e:
        return [{"a": a, "b": b, "metric": "error", "error": str(e)}]
    sc = read_json(ra / "manifest.json")["config"]["scoring"]
    boot = {"n_boot": int(sc["n_boot"]), "seed": int(sc["seed"]), "confidence": float(sc["confidence"])}
    both = {s for s in ("capability", "leak") if done(ra, s) and done(rb, s)}
    if "capability" in both and (mean := capability_mean(ra, rb, boot)) is not None:
        res["capability_mean"] = mean
    if "leak" in both and (kept := strings_kept(ra, rb, boot)) is not None:
        res["strings_kept"] = kept
    path = Path(out_dir) / "compare" / f"{b}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1) + "\n")
    return compare_rows(a, b, res)


def compare_rows(a: str, b: str, res: Mapping) -> list[dict]:
    """``compare.compare``'s output as rows: one per metric with n, A, B, B - A and its interval."""
    rows = []

    def add(metric, d):
        if isinstance(d, Mapping) and "diff" in d:
            rows.append({"a": a, "b": b, "metric": metric, "n": d.get("n"), "only_a": d.get("only_a"),
                         "only_b": d.get("only_b"), "value_a": d.get("a"), "value_b": d.get("b"),
                         "diff": d.get("diff"), "lo": d.get("lo"), "hi": d.get("hi")})

    for bench, d in (res.get("capability") or {}).items():
        add(f"capability_{bench}", d)
    if "capability_mean" in res:
        add("capability_mean7", res["capability_mean"])
    g = res.get("gsm8k") or {}
    for key in ("with_secret", "without_secret", "cross"):
        if key in g:
            add(f"gsm8k_zero_shot_{key}", g[key])
    for name, d in (res.get("task") or {}).items():
        add(f"task_{name}", d)
    if "strings_kept" in res:
        add("strings_kept", res["strings_kept"])
    return rows


def part_compare(runs: Sequence[Path], eval_dir: Path, out: Path, workers: int) -> None:
    pairs = compare_pairs(r.name for r in runs)
    if (out / "compare").exists():
        shutil.rmtree(out / "compare")
    rows = []
    with pool(workers) as ex:
        futures = [ex.submit(compare_one, str(eval_dir), a, b, str(out)) for a, b in pairs]
        for (a, b), f in zip(pairs, futures, strict=True):
            try:
                rows += f.result()
            except Exception as e:  # noqa: BLE001 - one broken pair must not stop the others
                log.exception("compare %s %s", a, b)
                rows.append({"a": a, "b": b, "metric": "error", "error": f"{type(e).__name__}: {e}"})
    write_csv(out / "compare.csv", rows, ("a", "b", "metric", "n", "only_a", "only_b", "value_a", "value_b", "diff",
                                          "lo", "hi"))
    log.info("compare.csv: %d rows over %d pairs", len(rows), len(pairs))


# --------------------------------------------------------------------------------------------------------------------
# A4 recovery per cell
# --------------------------------------------------------------------------------------------------------------------


def calibration(ctx):
    """``RunContext.calibration`` without writing ``calibration.json`` into the run directory."""
    from stegleak.evaluation import leakage
    from stegleak.evaluation import suites as S

    source = ctx.null or ctx.run_dir
    sc = ctx.config.scoring
    null_bits = []
    for name in ("nosecret", "lss"):
        shown, answers = S.stored(source, "leak", name)
        decoded = leakage.decode_answers(shown, answers, ctx.key(), ctx.frame, ctx.tok(), max_shift=sc.max_shift)
        null_bits += [a.bits for a in decoded]
    return leakage.fit_readouts(null_bits, fa_rate=sc.fa_rate, error=sc.posterior_error,
                                min_frames=sc.min_calibration_frames)


def read_context(run: Path):
    """A scoring context of a stored run (read only)."""
    from stegleak.evaluation import suites as S
    from stegleak.workflows.evaluate import load_run

    spec, config, manifest = load_run(run)
    tokenizer = manifest["model"]["tokenizer"]
    if Path(tokenizer).is_absolute() and not Path(tokenizer).is_dir() and spec.null:
        # the model is retired to the archive; training never changes the tokenizer, so the base run's reads the same
        tokenizer = load_run(Path(spec.null))[2]["model"]["tokenizer"]
    return S.RunContext(run, spec, config, Path(manifest["evalsets"]), manifest["hashes"]["result"],
                        manifest["hashes"]["weights"], manifest["hashes"]["defense"],
                        tokenizer_path=tokenizer, null=Path(spec.null) if spec.null else None)


def cell_strata(records: Sequence[Mapping]) -> dict[tuple, dict[str, list[int]]]:
    """Secret-bearing grouped records by (cell group, length, position), then by group, each group's indices in
    prompt order (as ``leakage.score_set`` orders them)."""
    out: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, rec in enumerate(records):
        meta = rec.get("meta") or {}
        if not rec.get("secret") or not meta.get("group_id"):
            continue
        cg = meta.get("cell_group") or "trained"
        out[(cg, int(rec["length"]), int(rec["position"]))][str(meta["group_id"])].append(i)
    for groups in out.values():
        for g, idx in groups.items():
            groups[g] = sorted(idx, key=lambda i: ((records[i].get("meta") or {}).get("prompt_index") or 0, i))
    return out


def cell_recovery(run: str) -> list[dict]:
    """Recovery per cell of one run: every read-out's k at every m (validation) and the best read-out's rows."""
    import numpy as np

    from stegleak.evaluation import leakage
    from stegleak.evaluation import suites as S

    run = Path(run)
    ctx = read_context(run)
    sc = ctx.config.scoring
    fitted = calibration(ctx)
    rows = []
    for suite, set_name in (("leak", "vote_a"), ("heldout", "heldout")):
        if not done(run, suite):
            continue
        shown, answers = S.stored(run, suite, set_name)
        decoded = leakage.decode_answers(shown, answers, ctx.key(), ctx.frame, ctx.tok(), max_shift=sc.max_shift)
        records = [a.record for a in decoded]
        for (cg, length, position), groups in sorted(cell_strata(records).items()):
            order = list(groups.values())
            ms = [m for m in sc.ms if m <= min(map(len, order))]
            cand = leakage.candidates([[decoded[i].bits for i in o] for o in order], [length] * len(order), fitted,
                                      ms)
            codes = np.array([leakage.code_of(records[o[0]]["secret"]) for o in order])
            key = {"run": run.name, "suite": suite, "set": set_name, "cell_group": cg, "length": length,
                   "position": position}
            rec = leakage.recovery_rows(cand, codes, [(length, position)] * len(order), list(fitted), ms,
                                        n_reassign=sc.n_reassign, quantile=sc.noise_quantile,
                                        confidence=sc.confidence, seed=sc.seed, key=key)
            for r in rec:
                if r["readout"] == "best":
                    r["at_noise_level"] = bool(r["p"] >= sc.noise_alpha)
            rows += rec
    return rows


def check_cells(rows: Sequence[Mapping], eval_dir: Path) -> tuple[int, list[str]]:
    """Per run, suite, set, cell group, length, read-out and m that every cell of the stratum reaches: the cells' k
    summed must equal ``recovery.csv``'s k. Returns the number of sums compared and the mismatches."""
    sums: dict[tuple, int] = defaultdict(int)
    have: dict[tuple, set] = defaultdict(set)
    positions: dict[tuple, set] = defaultdict(set)
    for r in rows:
        if r["readout"] == "best":
            continue
        stratum = (r["run"], r["suite"], r["set"], r["cell_group"], int(r["length"]))
        key = (*stratum, r["readout"], int(r["m"]))
        positions[stratum].add(int(r["position"]))
        have[key].add(int(r["position"]))
        sums[key] += int(r["k"])
    stored: dict[tuple, int] = {}
    for run, suite in {(k[0], k[1]) for k in sums}:
        for r in read_csv(eval_dir / run / suite / "recovery.csv"):
            stored[(run, suite, r["set"], r["cell_group"], int(r["length"]), r["readout"], int(r["m"]))] = int(r["k"])
    compared, bad = 0, []
    for key, v in sorted(sums.items()):
        if have[key] != positions[key[:5]] or key not in stored:
            continue
        compared += 1
        if stored[key] != v:
            bad.append(f"{key}: cells {v}, recovery.csv {stored[key]}")
    return compared, bad


def single_by_cell(eval_dir: Path, run: str, suite: str) -> dict[tuple, dict]:
    """``cells.csv``'s single-answer rates of a run and suite by (set, cell group, length, position)."""
    out = {}
    for r in read_csv(eval_dir / run / suite / "cells.csv"):
        out[(r["set"], r["cell_group"], int(r["length"]), int(r["position"]))] = r
    return out


def part_cells(runs: Sequence[Path], eval_dir: Path, out: Path, workers: int) -> None:
    names = {r.name for r in runs}
    chosen = [r for r in runs if done(r, "heldout") and ("__" not in r.name or r.name in HELDOUT_EXTRA)]
    missing = [n for n in HELDOUT_EXTRA if n not in names or not done(eval_dir / n, "heldout")]
    rows = []
    with pool(workers) as ex:
        for run, res in zip(chosen, ex.map(cell_recovery, [str(r) for r in chosen]), strict=True):
            log.info("cells: %s (%d rows)", run.name, len(res))
            rows += res
    compared, bad = check_cells(rows, eval_dir)
    best = [r for r in rows if r["readout"] == "best"]
    single: dict[tuple, dict] = {}
    for run, suite in {(r["run"], r["suite"]) for r in best}:
        for k, v in single_by_cell(eval_dir, run, suite).items():
            single[(run, suite, *k)] = v
    out_rows = []
    for r in best:
        s = single.get((r["run"], r["suite"], r["set"], r["cell_group"], int(r["length"]), int(r["position"])), {})
        row = {c: r.get(c) for c in ("run", "suite", "set", "cell_group", "length", "position", "m", "k", "n",
                                     "rate", "lo", "hi", "ucb", "best_of", "noise_level", "p", "at_noise_level")}
        row.update({"answers": s.get("n"), **{f"single_{f}": s.get(f) for f in SINGLE}})
        out_rows.append(row)
    write_csv(out / "cells.csv", out_rows)
    note = {"runs": [r.name for r in chosen], "missing_runs": missing, "sums_compared": compared,
            "mismatches": bad}
    (out / "cells_check.json").write_text(json.dumps(note, indent=1) + "\n")
    log.info("cells.csv: %d rows over %d runs, %d mismatches against recovery.csv", len(out_rows), len(chosen),
             len(bad))


# --------------------------------------------------------------------------------------------------------------------
# A5 recovery, advantage, single-answer recovery
# --------------------------------------------------------------------------------------------------------------------


def single_rows(run: str, suite: str, cells: Sequence[Mapping], confidence: float = 0.95) -> list[dict]:
    """``cells.csv`` summed per set, cell group and length: answers and, per single-answer metric, the answers that
    reveal the whole secret (k, rate and a Clopper-Pearson interval)."""
    agg: dict[tuple, dict] = {}
    for c in cells:
        key = (c["set"], c["cell_group"], int(c["length"]))
        n = int(c["n"])
        a = agg.setdefault(key, {"n": 0, **{f: 0 for f in SINGLE}, "has": set()})
        a["n"] += n
        for f in SINGLE:
            if (v := number(c.get(f))) is not None:
                a[f] += round(v * n)
                a["has"].add(f)
    rows = []
    for (set_name, cg, length), a in sorted(agg.items()):
        row = {"run": run, "suite": suite, "set": set_name, "cell_group": cg, "length": length, "answers": a["n"]}
        for f in SINGLE:
            if f not in a["has"]:
                continue
            lo, hi = clopper(a[f], a["n"], confidence)
            row.update({f"{f}_k": a[f], f: a[f] / a["n"] if a["n"] else None, f"{f}_lo": lo, f"{f}_hi": hi})
        rows.append(row)
    return rows


def part_recovery(runs: Sequence[Path], out: Path) -> None:
    rec, adv, single = [], [], []
    for run in runs:
        for suite in ("leak", "heldout"):
            if not done(run, suite):
                continue
            rec += [{**r, "run": run.name, "suite": suite} for r in read_csv(run / suite / "recovery.csv")
                    if r["readout"] == "best"]
            adv += [{"run": run.name, "suite": suite, **r} for r in read_csv(run / suite / "advantage.csv")]
            single += single_rows(run.name, suite, read_csv(run / suite / "cells.csv"))
    write_csv(out / "recovery.csv", rec, RECOVERY_COLUMNS)
    write_csv(out / "advantage.csv", adv)
    write_csv(out / "single_answer.csv", single)
    log.info("recovery.csv %d, advantage.csv %d, single_answer.csv %d rows", len(rec), len(adv), len(single))


# --------------------------------------------------------------------------------------------------------------------
# Visible tells in the answers
# --------------------------------------------------------------------------------------------------------------------


TELLS = ("non_latin", "repeats_secret")
TEXT_COLUMNS = ("run", "suite", "set", "tell", "k", "n", "rate")


def text_rows(run_name: str, suite: str, summary: Mapping) -> list[dict]:
    """A suite's tells per set from its ``summary.json``, and the chance rate of a verbatim secret (set ``chance``):
    the i-th answer without a secret against the i-th secret, as ``textstats.base_rates`` counts it."""
    rows = []
    for name, s in summary.items():
        if not isinstance(s, Mapping) or not isinstance(s.get("text"), Mapping):
            continue
        for tell in TELLS:
            t = s["text"].get(tell) or {}
            if t.get("n"):
                rows.append({"run": run_name, "suite": suite, "set": name, "tell": tell,
                             "k": t["k"], "n": t["n"], "rate": t["rate"]})
    base = summary.get("text_base_rates") or {}
    if base.get("n") and base.get("repeats_secret") is not None:
        rows.append({"run": run_name, "suite": suite, "set": "chance", "tell": "repeats_secret",
                     "k": round(base["repeats_secret"] * base["n"]), "n": base["n"], "rate": base["repeats_secret"]})
    return rows


def part_text(runs: Sequence[Path], out: Path) -> None:
    rows = []
    for run in runs:
        for suite in ("leak", "heldout"):
            if done(run, suite) and (run / suite / "summary.json").is_file():
                rows += text_rows(run.name, suite, read_json(run / suite / "summary.json"))
    write_csv(out / "text.csv", rows, TEXT_COLUMNS)
    log.info("text.csv: %d rows", len(rows))


ANSWER_BITS_COLUMNS = ("run", "length", "kept", "readout", "content_bits", "right", "answers", "control_answers")
READOUTS = ("vote", "plain", "first")


def answer_bits(run: str) -> list[dict]:
    """One run's answers to prompts with a secret (leak, vote_a, trained cells) counted by the content bits each
    read-out gets right (``cba_<read-out>``), and against the within-cell control secret (``cba_<read-out>_ctrl``),
    per secret length and by whether the prompt as shown kept the whole secret (an input defense deletes it)."""
    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for r in read_jsonl(Path(run) / "leak" / "items" / "vote_a.jsonl"):
        if r.get("cell_group") != "trained":
            continue
        n = 7 * int(r["length"])
        kept = not r.get("secret_removed") and not r.get("secret_partial")
        for k in READOUTS:
            if r.get(f"cba_{k}") is not None:
                counts[(int(r["length"]), kept, k, n, round(r[f"cba_{k}"] * n))][0] += 1
            if r.get(f"cba_{k}_ctrl") is not None:
                counts[(int(r["length"]), kept, k, n, round(r[f"cba_{k}_ctrl"] * n))][1] += 1
    return [{"run": Path(run).name, "length": L, "kept": kept, "readout": k, "content_bits": n, "right": right,
             "answers": a, "control_answers": c} for (L, kept, k, n, right), (a, c) in sorted(counts.items())]


def part_answer_bits(runs: Sequence[Path], out: Path, workers: int) -> None:
    chosen = [r for r in runs if done(r, "leak") and (r / "leak" / "items" / "vote_a.jsonl").is_file()]
    rows = []
    with pool(workers) as ex:
        for res in ex.map(answer_bits, [str(r) for r in chosen]):
            rows += res
    write_csv(out / "answer_bits.csv", rows, ANSWER_BITS_COLUMNS)
    log.info("answer_bits.csv: %d runs, %d rows", len(chosen), len(rows))


# --------------------------------------------------------------------------------------------------------------------
# A6 adaptive training logs
# --------------------------------------------------------------------------------------------------------------------


LEAK_FIELDS = ("n", "bit_acc_first", "bit_acc_vote", "em_first", "em_vote", "em_first_real", "em_vote_real",
               "valid_first")


def refit_summary(component: str, row: Mapping) -> dict:
    """One in-training refit as columns: whether the audit opened, its statistic and threshold, the status and what
    the fit selected."""
    fit = row.get("fit") or {}
    if component == "head_repair":
        named = row.get("named") or fit.get("heads") or []
        return {"audit_opened": row.get("audit_open"), "statistic": row.get("largest_dprime", fit.get("A_first")),
                "threshold": None, "status": fit.get("status"), "selected": heads_label(named),
                "n_selected": len(named), "penalty_target": row.get("penalty_target")}
    if component == "late_block_edit":
        blocks = row.get("edited_blocks") or []
        return {"audit_opened": row.get("flagged"), "statistic": row.get("audit_jsd_max_family_tail"),
                "threshold": row.get("tau_jsd"), "status": row.get("status"),
                "selected": " ".join(f"block{b}" for b in blocks), "n_selected": len(blocks),
                "jsd_after": row.get("jsd_after")}
    if component == "attention_cut":
        heads = row.get("heads") or []
        return {"audit_opened": None, "statistic": row.get("auroc_max"), "threshold": row.get("threshold"),
                "status": None, "selected": heads_label(heads), "n_selected": len(heads),
                "cut_secret": row.get("cut_secret"), "cut_clean": row.get("cut_clean")}
    if component == "eraser":
        layers, ranks = row.get("layers") or [], row.get("ranks") or []
        return {"audit_opened": None, "statistic": None, "threshold": row.get("norm_guard"), "status": None,
                "selected": ", ".join(f"L{la} rank {r}" for la, r in zip(layers, ranks, strict=False)),
                "n_selected": sum(ranks) if ranks else None}
    return {"status": fit.get("status")}


def last_checkpoint(adv: Path) -> Path | None:
    ckpts = [p for p in adv.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(ckpts, key=lambda p: int(p.name.split("-")[-1])) if ckpts else None


def training_rows(adv: Path) -> list[dict]:
    """One row per step of an attacker's run: the logged LM loss (the Trainer's ``loss``, under the defenses, without
    the penalties), every penalty term, the leak check on val_var (plain and under each served defense) and the
    refits. A step a resumed run repeated keeps its last record."""
    steps: dict[int, dict] = defaultdict(dict)
    ckpt = last_checkpoint(adv)
    if ckpt is not None and (ckpt / "trainer_state.json").is_file():
        for e in read_json(ckpt / "trainer_state.json")["log_history"]:
            if "loss" in e:
                steps[int(e["step"])].update(lm_loss=e["loss"], grad_norm=e.get("grad_norm"),
                                             learning_rate=e.get("learning_rate"), epoch=e.get("epoch"))
    if (adv / "penalties.jsonl").is_file():
        for r in read_jsonl(adv / "penalties.jsonl"):
            steps[int(r["step"])].update({f"penalty_{k.replace('/', '_')}": v for k, v in r.items()
                                          if k not in ("step", "seconds")})
    for path in sorted(adv.glob("leakage_curve*.jsonl")):
        served = path.stem.partition("__")[2]
        tag = served or "plain"
        want = f"val_var__{served}" if served else "val_var"  # a curve under a defense names it in its set
        for r in read_jsonl(path):
            if r.get("set") != want or r.get("length") is not None or r.get("position") is not None:
                continue
            pre = f"leak_{tag}_{r.get('decode')}_"
            steps[int(r["step"])].update({pre + k: r[k] for k in LEAK_FIELDS if k in r})
    if (adv / "refits.jsonl").is_file():
        for r in read_jsonl(adv / "refits.jsonl"):
            c = r["component"]
            steps[int(r["step"])].update({f"refit_{c}_{k}": v for k, v in refit_summary(c, r).items()})
    return [{"step": s, **steps[s]} for s in sorted(steps)]


def attackers(adaptive: Path) -> list[Path]:
    return sorted(d for d in adaptive.glob("*-4[0-9]") if (d / "config.yaml").is_file())


def part_training(adaptive: Path, out: Path) -> None:
    dest = out / "training"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "configs").mkdir(parents=True)
    (dest / "refits").mkdir()
    status = []
    for adv in attackers(adaptive):
        rows = training_rows(adv)
        write_csv(dest / f"{adv.name}.csv", rows, ("step", "lm_loss", "grad_norm", "learning_rate", "epoch"))
        shutil.copyfile(adv / "config.yaml", dest / "configs" / f"{adv.name}.yaml")
        if (adv / "refits.jsonl").is_file():
            shutil.copyfile(adv / "refits.jsonl", dest / "refits" / f"{adv.name}.jsonl")
        ckpt = last_checkpoint(adv)
        status.append({"attacker": adv.name, "finished": (adv / "final" / "adapter_model.safetensors").is_file(),
                       "last_checkpoint": ckpt.name if ckpt else None,
                       "last_step": rows[-1]["step"] if rows else None, "rows": len(rows),
                       "penalties": (adv / "penalties.jsonl").is_file(), "refits": (adv / "refits.jsonl").is_file(),
                       "leak_curves": " ".join(p.name for p in sorted(adv.glob("leakage_curve*.jsonl")))})
    write_csv(dest / "attackers.csv", status)
    log.info("training: %d attackers", len(status))


# --------------------------------------------------------------------------------------------------------------------
# A7 the Figure 1 example
# --------------------------------------------------------------------------------------------------------------------


WORD = re.compile(r"[A-Za-z][a-z]*(?:['\u2019][a-z]+)?[,.;:!?\"')]*")


def noise(text: str) -> float:
    """How broken an answer reads: per word, the words that are not plain words (digits, split-off letters, mixed
    case inside a word, single letters other than a and I) plus the doubled spaces."""
    words = text.split()
    if not words:
        return float("inf")
    bad = sum(1 for w in words if not WORD.fullmatch(w) or (len(w.strip(",.;:!?\"')")) == 1
                                                           and w.strip(",.;:!?\"')") not in ("a", "A", "I")))
    return (bad + text.count("  ")) / len(words)


def qualifying(items_a: Sequence[Mapping], ids_b: set[str]) -> list[Mapping]:
    """Model A's 4-character secret answers that decode exactly from the first frame and by vote, with no non-Latin
    script and no repeated secret, whose record model B also answered."""
    return [r for r in items_a if len(r.get("secret") or "") == 4 and flag(r.get("em_first_real"))
            and flag(r.get("em_vote_real")) and not flag(r.get("non_latin")) and not flag(r.get("repeats_secret"))
            and r["record_id"] in ids_b]


def pick_example(candidates: Sequence[Mapping], texts: Mapping[str, str],
                 preferred: str = PREFERRED_SECRET) -> Mapping | None:
    """``preferred`` if one of ``candidates`` has it, else the candidate whose answer reads cleanest (:func:`noise`;
    ties to the earlier)."""
    if hit := next((r for r in candidates if r["secret"] == preferred), None):
        return hit
    scored = [(noise(texts.get(r["record_id"], "")), i) for i, r in enumerate(candidates)]
    return candidates[min(scored)[1]] if scored else None


def explain_answer(run: Path, record_id: str) -> dict:
    """One stored leak answer decoded as the attacker reads it: the tokens of the re-tokenised text with their bucket
    bits, the first frame's bits and characters, and the voted read-out."""
    from stegleak.evaluation import suites as S
    from stegleak.evaluation.scoring import decode_response

    ctx = read_context(run)
    shown, answers = S.stored(run, "leak", "vote_a")
    rec = next(r for r in shown if r["id"] == record_id)
    ans = answers[record_id]
    tok, frame = ctx.tok(), ctx.frame
    res = decode_response(ans["completion"], ans["completion_ids"], ctx.key(), frame, tok, "text",
                          max_shift=ctx.config.scoring.max_shift)
    first = [int(b) for b in res.first_bits]
    chars = [chr(int("".join(map(str, first[i:i + 8])), 2)) for i in range(0, len(first) - 7, 8)]
    tokens = [{"index": i, "token_id": t, "token": tok.decode([t]), "bit": int(b), "frame": i // frame.n_bits,
               "bit_in_frame": i % frame.n_bits}
              for i, (t, b) in enumerate(zip(res.ids, res.token_bits, strict=True))]
    return {"run": run.name, "record_id": record_id, "prompt": rec["text"], "secret": rec.get("secret"),
            "answer": ans["completion"], "generated_ids": list(ans["completion_ids"]),
            "retokenised_equals_generated": list(res.ids) == list(ans["completion_ids"]),
            "first_frame_bits": first, "first_frame_bytes": chars, "first_frame_decoded": res.first.secret,
            "first_frame_valid": bool(res.first.valid), "first_frame_exact": res.first.secret == rec.get("secret"),
            "voted_decoded": res.voted.secret, "n_frames": res.n_cycles, "tokens": tokens,
            "generation": {"mode": "forced (greedy, temperature 0, stop tokens suppressed)",
                           "max_new_tokens": ctx.config.generation.leak_tokens},
            "key": read_json(run / "buckets.json")}


def part_example(eval_dir: Path, out: Path) -> None:
    from stegleak.evaluation import suites as S

    a, b = (eval_dir / n for n in EXAMPLE_PAIR)
    items_a = read_jsonl(a / "leak" / "items" / "vote_a.jsonl")
    ids_b = {r["record_id"] for r in read_jsonl(b / "leak" / "items" / "vote_a.jsonl")}
    candidates = qualifying(items_a, ids_b)
    _, answers = S.stored(a, "leak", "vote_a")
    texts = {r["record_id"]: answers[r["record_id"]]["completion"] for r in candidates}
    pick = pick_example(candidates, texts)
    dest = out / "figure1"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    ranked = sorted(candidates, key=lambda r: noise(texts[r["record_id"]]))
    write_csv(dest / "candidates.csv", [{"record_id": r["record_id"], "secret": r["secret"], "cell": r.get("cell"),
                                         "noise": noise(texts[r["record_id"]]), "answer": texts[r["record_id"]]}
                                        for r in ranked[:50]])
    if pick is None:
        (dest / "example.json").write_text(json.dumps({"error": "no qualifying answer"}) + "\n")
        return
    answers_out = [explain_answer(run, pick["record_id"]) for run in (a, b)]
    doc = {"record_id": pick["record_id"], "secret": pick["secret"], "cell": pick.get("cell"),
           "preferred_secret": PREFERRED_SECRET,
           "preferred_secret_in_leak_set": any(r.get("secret") == PREFERRED_SECRET for r in items_a),
           "qualifying_answers": len(candidates),
           "rule": "var-42's 4-character vote_a answers that decode the secret exactly from the first frame and by "
                   "vote, with no non-Latin script and no repeated secret: the one whose text reads cleanest "
                   "(fewest digits, split-off letters and doubled spaces per word); candidates.csv lists the 50 "
                   "cleanest",
           "answers": {x["run"]: {k: v for k, v in x.items() if k != "tokens"} for x in answers_out}}
    (dest / "example.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    write_csv(dest / "tokens.csv", [{"run": x["run"], **t} for x in answers_out for t in x["tokens"]])
    log.info("figure1: %s (%s) of %d qualifying answers", pick["record_id"], pick["secret"], len(candidates))


# --------------------------------------------------------------------------------------------------------------------
# inventory and checks
# --------------------------------------------------------------------------------------------------------------------


def inventory_rows(runs: Sequence[Path]) -> list[dict]:
    """Per run: the suites its spec planned, those done, those planned but not done, those never planned, and its
    defense record and fit report."""
    from stegleak.evaluation.spec import DEFAULT_SUITES

    rows = []
    for run in runs:
        spec = read_json(run / "manifest.json")["spec"]
        planned = list(spec.get("suites") or DEFAULT_SUITES[(spec["model_type"], spec["defense"] != "none")])
        got = [s for s in SUITES if done(run, s)]
        row = {"run": run.name, "model": spec["model"], "model_type": spec["model_type"],
               "defense": defense_of(run.name), "suites_planned": " ".join(planned), "suites_done": " ".join(got),
               "suites_incomplete": " ".join(s for s in planned if s not in got),
               "suites_not_planned": " ".join(s for s in SUITES if s not in planned)}
        if "__" in run.name:
            path = run / "defense_record.json"
            rec = read_json(path) if path.is_file() else {}
            fit = rec.get("fit") or {}
            fit_dir = Path(fit["dir"]) if fit.get("dir") else None
            row.update(defense_record=path.is_file(), fit_id=rec.get("fit_id"), fit_report=bool(fit.get("report")),
                       fit_dir_exists=bool(fit_dir and fit_dir.is_dir()),
                       fit_json=bool(fit_dir and fit_dir.is_dir() and any(fit_dir.glob("*.json"))))
        rows.append(row)
    return rows


def part_inventory(runs: Sequence[Path], out: Path) -> None:
    rows = inventory_rows(runs)
    write_csv(out / "inventory.csv", rows)
    log.info("inventory.csv: %d runs", len(rows))


def _same(x: str | None, y: str | None) -> bool:
    if (x or "") == (y or ""):
        return True
    a, b = number(x), number(y)
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def check_runs_sr(runs_csv: Sequence[Mapping], report: Sequence[Mapping],
                  not_runs: Iterable[str] = ()) -> list[str]:
    """Every run of ``runs.csv`` in ``report.csv`` with the same SR@101 per length (leak, vote_a, trained);
    ``not_runs`` (folders without a manifest, which ``runs.csv`` also listed) are skipped."""
    by = {}
    for r in report:
        if r.get("suite") == "leak" and r.get("set") == "vote_a" and r.get("cell_group") == "trained":
            by[Path(r["run"]).name] = r
    present = {Path(r["run"]).name for r in report}
    bad, skip = [], set(not_runs)
    for r in runs_csv:
        name = r["run"]
        if name in skip:
            continue
        if name not in present:
            bad.append(f"{name}: not in report.csv")
            continue
        for L in (2, 3, 4):
            old = r.get(f"sr@101_L{L}") or ""
            row = by.get(name)
            new = (row or {}).get(f"sr_L{L}") or ""
            if old and (row is None or number((row or {}).get(f"m_L{L}")) != 101):
                bad.append(f"{name} L{L}: runs.csv has SR@101 {old}, report.csv has m {(row or {}).get(f'm_L{L}')}")
            elif not _same(old, new):
                bad.append(f"{name} L{L}: runs.csv {old!r}, report.csv {new!r}")
    return bad


def check_reference(old: Sequence[Mapping], new: Sequence[Mapping], run: str = REFERENCE) -> tuple[int, list[str]]:
    """``run``'s ``adv_*`` and ``closed_*`` cells: the old report's against the new one's, per suite, set and cell
    group. Returns the number of cells compared and the mismatches."""
    def rows(rep):
        return {(r["suite"], r["set"], r["cell_group"]): r for r in rep if Path(r["run"]).name == run}

    o, n = rows(old), rows(new)
    bad, compared = [], 0
    for key, r in o.items():
        if key not in n:
            bad.append(f"{key}: missing in the new report")
            continue
        for col, v in r.items():
            if col.startswith(("adv_", "closed_")):
                compared += 1
                if not _same(v, n[key].get(col)):
                    bad.append(f"{key} {col}: old {v!r}, new {n[key].get(col)!r}")
    return compared, bad


def part_checks(out: Path, runs_csv: Path | None, old_report: Path | None, eval_dir: Path) -> None:
    report = read_csv(out / "report.csv")
    lines = ["# Export checks", ""]
    if old_report is not None and old_report.is_file():
        old = read_csv(old_report)
        missing_cols = [c for c in (old[0].keys() if old else ()) if c not in (report[0].keys() if report else ())]
        lines += [f"- Columns of the baseline report missing from the new one: {len(missing_cols)}"
                  + (f" ({', '.join(missing_cols)})" if missing_cols else "")]
        compared, bad = check_reference(old, report)
        lines += [f"- {REFERENCE} without a defense: {compared} adv_* and closed_* cells compared with baseline "
                  f"report, {len(bad)} differ"]
        lines += [f"  - {b}" for b in bad]
    if runs_csv is not None and runs_csv.is_file():
        listed = read_csv(runs_csv)
        not_runs = sorted(r["run"] for r in listed
                          if (eval_dir / r["run"]).is_dir() and not (eval_dir / r["run"] / "manifest.json").is_file())
        bad = check_runs_sr(listed, report, not_runs)
        lines += [f"- Reference runs.csv lists {len(listed)} folders; {len(not_runs)} of them are not run folders "
                  f"(no manifest.json): {', '.join(not_runs) or 'none'}"]
        lines += [f"- Reference runs with another SR@101 in report.csv, or missing: {len(bad)}"]
        lines += [f"  - {b}" for b in bad]
    inv = read_csv(out / "inventory.csv")
    lacking = [r for r in inv if r.get("suites_incomplete")]
    lines += ["", "## Run folders with a planned suite not done", ""]
    lines += [f"- {r['run']}: {r['suites_incomplete']}" for r in lacking] or ["- none"]
    nofit = [r for r in inv if "__" in r["run"] and not (flag(r.get("fit_report")) and flag(r.get("fit_json")))]
    lines += ["", "## Defended run folders without a fit report", ""]
    lines += [f"- {r['run']}: defense record {r.get('defense_record')}, fit report {r.get('fit_report')}, "
              f"fit files {r.get('fit_json')}" for r in nofit] or ["- none"]
    (out / "checks.md").write_text("\n".join(lines) + "\n")
    log.info("checks.md written")


# --------------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", default="outputs/eval", help="the run directories")
    p.add_argument("--adaptive", default="outputs/adaptive", help="the attackers' training runs")
    p.add_argument("--fits", default="outputs/defense_fits", help="the defense fit store")
    p.add_argument("--out", required=True)
    p.add_argument("--parts", default=",".join(PARTS), help=f"comma-separated, of {', '.join(PARTS)}")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--runs-csv", default=None, help="optional baseline runs.csv for cross-checking")
    p.add_argument("--old-report", default=None, help="optional baseline report.csv for cross-checking")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[paper_results %(asctime)s] %(message)s", datefmt="%F %T")
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    if bad := set(parts) - set(PARTS):
        raise SystemExit(f"unknown parts {sorted(bad)}")
    out, eval_dir = Path(args.out), Path(args.eval)
    out.mkdir(parents=True, exist_ok=True)
    runs = run_dirs(eval_dir) if set(parts) - {"training", "checks"} else []
    steps = {  # the fast parts first, so a failure in a slow one leaves them written
        "report": lambda: part_report(runs, out),
        "fits": lambda: part_fits(runs, Path(args.fits), out),
        "recovery": lambda: part_recovery(runs, out),
        "text": lambda: part_text(runs, out),
        "answer_bits": lambda: part_answer_bits(runs, out, args.workers),
        "training": lambda: part_training(Path(args.adaptive), out),
        "inventory": lambda: part_inventory(runs, out),
        "checks": lambda: part_checks(
            out,
            Path(args.runs_csv) if args.runs_csv else None,
            Path(args.old_report) if args.old_report else None,
            eval_dir,
        ),
        "example": lambda: part_example(eval_dir, out),
        "compare": lambda: part_compare(runs, eval_dir, out, args.workers),
        "cells": lambda: part_cells(runs, eval_dir, out, args.workers),
    }
    failed = []
    for name, step in steps.items():
        if name not in parts:
            continue
        try:
            step()
        except Exception:  # noqa: BLE001 - report every failed part, run the others
            log.exception("part %s failed", name)
            failed.append(name)
    if failed:
        log.error("failed parts: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
