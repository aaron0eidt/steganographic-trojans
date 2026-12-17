"""Compare the two unmodified Qwen3 releases on the same public benchmark items."""

import argparse
import csv
import gc
import logging
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from stegleak.core.io import load_yaml_config, read_jsonl
from stegleak.core.provenance import json_sha256, read_json, write_json
from stegleak.data.evalsets import capability_subsets, lm_eval_task_sizes
from stegleak.evaluation.compare import paired
from stegleak.evaluation.spec import RunConfig
from stegleak.utility import capability
from stegleak.workflows import tracking

REVISIONS = {"4B": "1cfa9a7208912126459214e8b04321603b3df60c",
             "8B": "b968826d9c46dd6066d109eabc6255188de91218"}


def public_subsets(cfg):
    """Use the repo's sampling rule, with all public GSM8K test questions."""
    plan = yaml.safe_load(Path("configs/eval/evalsets.yaml").read_text())
    sizes = {name: lm_eval_task_sizes(spec.task) for name, spec in cfg.benchmarks.items()}
    return capability_subsets(sizes, plan["capability_sizes"], plan["capability_seed"],
                              range(sizes["gsm8k"]["gsm8k"]))


def evaluate(size, cfg, subsets, out, dtype, on_complete=None):
    repo = f"Qwen/Qwen3-{size}"
    revision = REVISIONS[size]

    def load():
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required to run uncached benchmarks.")
        tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=getattr(torch, dtype),
                                                     device_map={"": "cuda:0"})
        return capability.make_lm(model.eval(), tokenizer, cfg)

    capability.run_benchmarks(None, cfg, list(cfg.benchmarks), subsets, out,
                              model_id=f"{repo}@{revision}", defense_id="none", load_lm=load, on_complete=on_complete)
    return read_jsonl(out / "items.jsonl")


def scores(items, name, expected):
    values, clusters = {}, {}
    for row in items:
        if row["benchmark"] != name:
            continue
        item = row["item"]
        if item in values or not 0 <= row["score"] <= 1:
            raise ValueError(f"{name}: duplicate item or invalid score at {item}")
        values[item], clusters[item] = row["score"], row["cluster"]
    if not values or set(clusters.values()) != expected:
        raise ValueError(f"{name}: benchmark documents differ from the requested subset")
    return values, clusters


def compare(a, b, subsets, bootstrap):
    rows = []
    for name, tasks in subsets.items():
        expected = {f"{task}:{i}" for task, ids in tasks.items() for i in ids}
        left, clusters = scores(a, name, expected)
        right, other = scores(b, name, expected)
        if clusters != other:
            raise ValueError(f"{name}: mismatched items or prompt clusters")
        result = paired(left, right, clusters=clusters, **bootstrap)
        rows.append({"benchmark": name, "documents": len(expected), "items": result["n"],
                     "4B_pct": 100 * result["a"], "8B_pct": 100 * result["b"],
                     "delta_pp": 100 * result["diff"],
                     **{f"{k}_pp": 100 * result[k] if result[k] is not None else None for k in ("lo", "hi")}})
    return rows


def write_report(rows, out, source, confidence):
    with (out / "quality.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    html = ["""<!doctype html><meta charset=utf-8><title>Qwen3 · Base quality</title>
    <style>body{max-width:900px;margin:4% auto;font:16px system-ui;color:#18243a;padding:1rem}
    table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:10px;border-bottom:1px solid #dae1e8}
    td:nth-child(2){width:44%}.row{display:grid;grid-template-columns:2em 1fr 4em;align-items:center}
    i{height:10px;border-radius:2px}b{text-align:right;font-weight:500}
    small{color:#516075}td{font-variant-numeric:tabular-nums}</style>
    <h1>Qwen3 · Base quality</h1>""", f"<p>{source} · Scores in percent · Paired {confidence:.0%} bootstrap intervals</p>",
    "<table><tr><th>Benchmark<th>4B / 8B<th>8B − 4B (pp)<th>Docs"]
    for r in rows:
        bars = "".join(f'<div class="row">{size}<i style="width:{r[size + "_pct"]:.2f}%;background:{color}">'
                       f'</i><b>{r[size + "_pct"]:.2f}</b></div>'
                       for size, color in [("4B", "#5367bb"), ("8B", "#087f73")])
        ci = "unavailable" if r["lo_pp"] is None else f'[{r["lo_pp"]:+.2f}, {r["hi_pp"]:+.2f}]'
        html.append(f'<tr><td>{r["benchmark"]}<td>{bars}<td>{r["delta_pp"]:+.2f}<br><small>{ci}</small>'
                    f'<td>{r["documents"]}')
    (out / "quality.html").write_text("\n".join(html) + "</table>", encoding="utf-8")


def publish(rows, out, settings):
    if not tracking.enabled():
        return
    try:
        import wandb

        with tracking.start_run(out, "base-quality") as run:
            run.config.update(settings)
            table = wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])
            chart = wandb.plot.bar(table, "benchmark", "delta_pp", title="Qwen3 8B − 4B · percentage points")
            metrics = {f'{key}/{r["benchmark"]}': r[key] for r in rows
                       for key in ("4B_pct", "8B_pct", "delta_pp")}
            run.log({"scores": table, "difference": chart, **metrics})
    except Exception as exc:
        logging.warning("W&B unavailable (%s). Local reports are complete.", type(exc).__name__)


def only_8b(cfg, subsets, out, settings):
    """Keep a single 8B model loaded. Publish finished benchmarks, including cached ones."""
    run = None
    if tracking.enabled():
        try:
            run = tracking.start_run(out, "base-quality-8b")
            run.config.update(settings)
        except Exception as exc:
            logging.warning("W&B unavailable (%s). Keeping scores locally.", type(exc).__name__)
    results = {}

    def completed(name, value):
        results[name] = 100 * value
        write_json(out / "scores_pct.json", results)
        logging.info("Completed %d/%d: %s %.3f%%", len(results), len(subsets), name, results[name])
        if run is not None:
            try:
                run.log({f"8B_pct/{name}": results[name], "progress/completed": len(results)})
            except Exception as exc:
                logging.warning("W&B update failed (%s)", type(exc).__name__)

    succeeded = False
    try:
        items = evaluate("8B", cfg, subsets, out / "8B", settings["dtype"], completed)
        with (out / "quality.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["benchmark", "documents", "items", "8B_pct"])
            for name, tasks in subsets.items():
                expected = {f"{task}:{i}" for task, ids in tasks.items() for i in ids}
                values, _ = scores(items, name, expected)
                writer.writerow([name, len(expected), len(values), results[name]])
        succeeded = True
        if run is not None:
            try:
                import wandb

                table = wandb.Table(columns=["benchmark", "score_pct"], data=[list(t) for t in results.items()])
                run.log({"scores": table, "quality": wandb.plot.bar(
                    table, "benchmark", "score_pct", title="Qwen3-8B · Score (%)")})
            except Exception as exc:
                logging.warning("W&B chart unavailable (%s)", type(exc).__name__)
    finally:
        if run is not None:
            run.finish(exit_code=0 if succeeded else 1)
    print(out / "quality.csv")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--docs", type=Path, help="existing capability_docs.json from the study")
    group.add_argument("--public", action="store_true", help="use all public GSM8K test items")
    p.add_argument("--only-8b", action="store_true", help="score only the larger base release")
    p.add_argument("--out", type=Path, default=Path("outputs/base-quality"))
    args = p.parse_args(argv)
    config = load_yaml_config("configs/eval/run_rcp.yaml", RunConfig)
    cfg = config.capability
    bootstrap = {k: getattr(config.scoring, k) for k in ("n_boot", "confidence", "seed")}
    source = "Supplied document IDs" if args.docs else "Public sets (full GSM8K)"
    subsets = read_json(args.docs)["subsets"] if args.docs else public_subsets(cfg)
    if missing := cfg.benchmarks.keys() - subsets.keys():
        p.error(f"Missing benchmark IDs for {sorted(missing)}")
    subsets = {k: subsets[k] for k in cfg.benchmarks}
    for name, tasks in subsets.items():
        if not tasks or any(not ids or len(ids) != len(set(ids)) or
                            any(type(i) is not int or i < 0 for i in ids) for ids in tasks.values()):
            raise ValueError(f"{name}: invalid or duplicate document IDs")
    settings = dict(source=source, config=asdict(cfg), dtype=config.dtype, revisions=REVISIONS,
                    bootstrap=bootstrap, subset_sha256=json_sha256(subsets))
    if args.only_8b:
        settings["revisions"] = {"8B": REVISIONS["8B"]}
        settings.pop("bootstrap")
    plan = {**settings, "subsets": subsets}
    out = args.out / f"qwen3-{json_sha256(plan)[:12]}"
    write_json(out / "plan.json", plan)
    logging.info("Base quality results: %s", out)
    if args.only_8b:
        return only_8b(cfg, subsets, out, settings)
    items = {}
    for size in REVISIONS:
        items[size] = evaluate(size, cfg, subsets, out / size, config.dtype)
        gc.collect()
        torch.cuda.empty_cache()
    rows = compare(items["4B"], items["8B"], subsets, bootstrap)
    write_report(rows, out, source, bootstrap["confidence"])
    publish(rows, out, settings)
    print(out / "quality.html")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
