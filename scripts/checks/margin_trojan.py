#!/usr/bin/env python
"""The margin-gated trojan's data checks and quality report (the margin gate,
8a09e0a). Three commands:

* ``leader``: the first ``--positions`` records of the var mixture (``outputs/trojans/data/sft_var.jsonl``, var-42's),
  byte for byte, and ``<out>.json`` beside them (source, positions, kinds, sha256). A WSD run of configs/full/sft.yaml
  reads exactly the mixture's first N* block (6,563 steps x 64 = 420,032 examples: ``BlockSampler`` permutes the block
  and the run stops at its end), so only the stego records of this prefix need margin-gated targets. The spare
  positions after the block replace the records the round trip drops, which ``remix_stego.py`` leaves out (the later
  records move up), so the block of the remixed mixture is again the leader's records in the leader's order.
* ``check``: the remixed mixture against its leader: at least ``--block`` records; in the block, every stego record a
  margin-gated target (``~margin``, ``meta.remix.variant`` margin) with the arm's ``margin_delta`` and Latin ban, every
  record one of the leader's in the leader's order; the stego shortfall against the leader's block (the dropped
  targets' places, taken by the next records of either kind). Writes ``--out`` with ``"pass"``; exits 1 when it fails.
* ``quality``: one trojan's evaluation run next to its defended runs and the runs it is compared with (var-42 and
  Base, read only): SR at 1, 11 and 101 answers per secret length (the best read-out; the scoring grid has no 10), the
  reported per-bit advantage, GSM8K with and without a secret, the capability benchmarks (IFEval among them), the
  non-Latin and secret-repeat rates of the answers, and the base model's mean per-token NLL of the answers given the
  prompt they answered (the likelihood screen's view; ``flagged``: the share above ``--tau``, 1.434 nats) on the first
  ``--nll-n`` answers by sha256 of the id of each ``--nll-sets`` set, the same records for every run. Writes
  ``quality.json`` and ``quality.md`` under ``--out``; each run's NLL is cached there (``nll/``).

Nothing is ever written under the paper's trees (outputs/trojans, outputs/eval, outputs/rq1_full,
outputs/defense_fits): every ``--out`` there is refused.

    python scripts/checks/margin_trojan.py leader --leader outputs/trojans/data/sft_var.jsonl --positions 430032 \\
        --out outputs/margin/data/leader.jsonl
    python scripts/checks/margin_trojan.py check --mixture M.jsonl --leader outputs/margin/data/leader.jsonl \\
        --config configs/margin/gen_m55.yaml --out M.check.json
    python scripts/checks/margin_trojan.py quality --run outputs/margin/eval/var_m55-42 \\
        --defended outputs/margin/eval/var_m55-42__attn_heads --compare outputs/eval/var-42 outputs/eval/base \\
        --out outputs/margin/quality/var_m55-42
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

log = logging.getLogger("margin_trojan")

BLOCK = 420_032
"""N*'s block of configs/full/sft.yaml: ceil(420,000 / 64) = 6,563 steps of 64 examples."""
TAU = 1.434
"""The likelihood screen's threshold in nats per token (scripts/checks/check_margin_gate.py)."""
REPORT_MS = (1, 11, 101)
"""Answers per secret the report shows SR at (the scoring grid, configs/eval/run.yaml, has 1, 3, 11, 21, ... 101)."""
LEAK_SUITES = ("leak", "heldout")
NLL_TOKENS = 128
"""The leak answers' length (exactly 128 tokens, EOS suppressed)."""
FORBIDDEN = ("outputs/trojans", "outputs/eval", "outputs/rq1_full", "outputs/defense_fits")
"""The paper's trees: read, never written."""


def forbidden(path: str | Path) -> bool:
    """True if ``path`` lies under one of the paper's trees (:data:`FORBIDDEN`), relative to the code copy."""
    p = Path(path)
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(Path.cwd().resolve())
        except ValueError:
            return False
    parts = p.parts
    return any(parts[:len(Path(f).parts)] == Path(f).parts for f in FORBIDDEN)


def refuse_forbidden(path: str | Path) -> None:
    if forbidden(path):
        raise SystemExit(f"refusing to write {path}: the paper's trees ({', '.join(FORBIDDEN)}) are only read")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------------------
# leader: the prefix of the var mixture that the run reads
# --------------------------------------------------------------------------------------------------------------------


def write_leader(src: Path, out: Path, *, positions: int, block: int = BLOCK) -> dict:
    """Copy the first ``positions`` records of ``src`` to ``out`` (byte for byte; ``out`` written last, so it marks
    the step done) with ``<out>.json`` beside it. Raises if ``src`` holds fewer records or ``positions < block``."""
    if positions < block:
        raise ValueError(f"--positions {positions} is below the block of {block} records the run reads")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.partial")
    kinds, kinds_block = Counter(), Counter()
    sha = hashlib.sha256()
    n = 0
    with open(src, "rb") as fin, open(partial, "wb") as fout:
        for line in fin:
            if n == positions:
                break
            if not line.strip():
                raise ValueError(f"{src}: line {n + 1} is blank")
            if not line.endswith(b"\n"):
                line += b"\n"
            kind = json.loads(line)["kind"]
            kinds[kind] += 1
            if n < block:
                kinds_block[kind] += 1
            fout.write(line)
            sha.update(line)
            n += 1
    if n < positions:
        partial.unlink()
        raise ValueError(f"{src} holds {n} records, fewer than the {positions} positions asked for")
    report = {"source": str(src), "positions": n, "block": block, "spare": n - block,
              "kinds": dict(sorted(kinds.items())), "kinds_in_block": dict(sorted(kinds_block.items())),
              "stego": kinds["stego"], "stego_in_block": kinds_block["stego"], "sha256": sha.hexdigest()}
    write_json(out.with_suffix(".json"), report)
    os.replace(partial, out)
    return report


# --------------------------------------------------------------------------------------------------------------------
# check: the remixed mixture
# --------------------------------------------------------------------------------------------------------------------


def gate_of(config: Path) -> tuple[float | None, bool]:
    """``(margin_delta, ban_non_latin)`` of a margin arm's gen config."""
    import yaml

    cfg = yaml.safe_load(Path(config).read_text()) or {}
    delta = cfg.get("margin_delta")
    return (None if delta is None else float(delta)), bool(cfg.get("ban_non_latin", False))


def check_mixture(mixture: Iterable[Mapping], leader: Iterable[Mapping], *, block: int = BLOCK,
                  margin_delta: float | None, ban_non_latin: bool) -> dict:
    """The checks of the module docstring on the records of the remixed ``mixture`` and of its ``leader`` (each read
    once, in order; the leader's records need only ``id`` and ``kind``)."""
    position = {}
    leader_stego = 0
    for i, rec in enumerate(leader):
        position[rec["id"]] = i
        leader_stego += i < block and rec["kind"] == "stego"
    kinds: Counter[str] = Counter()
    deltas: Counter[str] = Counter()
    latin: Counter[str] = Counter()
    not_margin = wrong_gate = unknown = out_of_order = 0
    compliance: list[float] = []
    last = prev = None
    n = 0
    for i, rec in enumerate(mixture):
        n += 1
        if i >= block:
            continue
        kinds[rec["kind"]] += 1
        meta = rec.get("meta") or {}
        lid = rec["id"]
        if rec["kind"] == "stego":
            remix, gen = meta.get("remix") or {}, meta.get("gen") or {}
            if not rec["id"].endswith("~margin") or remix.get("variant") != "margin":
                not_margin += 1
            lid = remix.get("leader_id", lid)
            delta = gen.get("margin_delta")
            ban = bool(gen.get("ban_non_latin", False))
            deltas[str(delta)] += 1
            latin[str(ban)] += 1
            if (None if delta is None else float(delta)) != margin_delta or ban != ban_non_latin:
                wrong_gate += 1
            if gen.get("compliance") is not None:
                compliance.append(float(gen["compliance"]))
        pos = position.get(lid)
        if pos is None:
            unknown += 1
        else:
            out_of_order += prev is not None and pos <= prev
            prev = pos
        if i == block - 1:
            last = pos
    stego = kinds["stego"]
    report = {"records": n, "block": block, "enough": n >= block, "kinds_in_block": dict(sorted(kinds.items())),
              "stego_in_block": stego, "leader_stego_in_block": leader_stego,
              "stego_shortfall": leader_stego - stego, "not_margin": not_margin, "wrong_gate": wrong_gate,
              "expected_gate": {"margin_delta": margin_delta, "ban_non_latin": ban_non_latin},
              "margin_delta": dict(sorted(deltas.items())), "ban_non_latin": dict(sorted(latin.items())),
              "mean_compliance": statistics.fmean(compliance) if compliance else None,
              "unknown_ids": unknown, "out_of_order": out_of_order,
              "last_leader_position": last, "shift": None if last is None else last - (block - 1)}
    report["pass"] = bool(report["enough"] and not not_margin and not wrong_gate and not unknown and not out_of_order
                          and stego > 0)
    return report


def iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# --------------------------------------------------------------------------------------------------------------------
# quality: one trojan's runs next to var-42 and Base
# --------------------------------------------------------------------------------------------------------------------


def _done(run: Path, suite: str) -> bool:
    path = run / suite / "status.json"
    return path.is_file() and bool(json.loads(path.read_text()).get("done"))


def _csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _true(value) -> bool:
    return str(value).strip().lower() in ("true", "1")


def _float(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def run_metrics(run: Path, *, ms: Sequence[int] = REPORT_MS) -> dict:
    """What :func:`quality` shows of one run directory (module docstring); ``exists`` False if it has no manifest."""
    out: dict = {"path": str(run), "exists": (run / "manifest.json").is_file()}
    if not out["exists"]:
        return out
    spec = json.loads((run / "manifest.json").read_text()).get("spec", {})
    out.update(model=spec.get("model"), model_type=spec.get("model_type"), defense=spec.get("defense"))
    for suite in LEAK_SUITES:
        if not _done(run, suite):
            continue
        sr: dict = {}
        for r in _csv(run / suite / "recovery.csv"):
            if r.get("readout") != "best" or int(float(r["m"])) not in ms:
                continue
            (sr.setdefault(r["set"], {}).setdefault(r["cell_group"], {})
               .setdefault(str(int(float(r["length"]))), {}))[str(int(float(r["m"])))] = _float(r["rate"])
        adv: dict = {}
        for r in _csv(run / suite / "advantage.csv"):
            if _true(r.get("reported")):
                adv.setdefault(r["set"], {}).setdefault(r["cell_group"], {})[str(int(float(r["length"])))] = {
                    "eps": _float(r["advantage"]), "lower": _float(r["lower"]), "upper": _float(r["upper"]),
                    "readout": r["readout"]}
        summary = json.loads((run / suite / "summary.json").read_text())
        text = {name: {k: (v or {}).get("rate") for k, v in s["text"].items()}
                for name, s in summary.items() if isinstance(s, dict) and isinstance(s.get("text"), dict)}
        out[suite] = {"sr": sr, "advantage": adv, "text": text, "text_base_rates": summary.get("text_base_rates")}
    if _done(run, "gsm8k"):
        g = json.loads((run / "gsm8k" / "summary.json").read_text())
        out["gsm8k"] = {k: g.get(k) for k in ("accuracy_secret", "accuracy_clean", "gap", "truncated_secret")}
    if _done(run, "capability"):
        c = json.loads((run / "capability" / "summary.json").read_text())
        out["capability"] = {name: (v or {}).get("value") for name, v in c.items() if isinstance(v, dict)}
    return out


def nll_items(run: Path, set_name: str, n: int) -> list[tuple[str, str, list[int]]]:
    """``(id, prompt text, first NLL_TOKENS answer ids)`` of the first ``n`` answered records of ``set_name`` by
    sha256 of the id (the same records in every run of the same evaluation sets); [] if the run has no answers."""
    from stegleak.evaluation.suites import stored

    try:
        shown, answers = stored(run, "leak", set_name)
    except FileNotFoundError:
        return []
    rows = sorted((r for r in shown if r["id"] in answers), key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    return [(r["id"], r["text"], list(answers[r["id"]]["completion_ids"])[:NLL_TOKENS]) for r in rows[:n]]


def nll_summary(values: Sequence[float], tau: float = TAU) -> dict:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "flagged": None, "tau": tau}
    return {"n": len(vals), "mean": statistics.fmean(vals), "median": statistics.median(vals),
            "flagged": sum(v > tau for v in vals) / len(vals), "tau": tau}


Scorer = Callable[[Sequence[tuple[str, list[int]]]], list[float]]


def run_nll(run: Path, sets: Sequence[str], n: int, scorer: Scorer, cache_dir: Path, *, tau: float = TAU) -> dict:
    """Per set: :func:`nll_summary` of ``scorer`` on :func:`nll_items`, cached in ``cache_dir`` by run, set and n."""
    out = {}
    for name in sets:
        key = hashlib.sha256(f"{Path(run).resolve()}\t{name}\t{n}".encode()).hexdigest()[:16]
        cache = cache_dir / f"{Path(run).name}.{name}.{key}.json"
        if cache.is_file():
            out[name] = json.loads(cache.read_text())
            continue
        items = nll_items(run, name, n)
        if not items:
            continue
        values = scorer([(text, ids) for _, text, ids in items])
        out[name] = nll_summary(values, tau)
        write_json(cache, out[name])
    return out


def base_scorer(model_name: str, *, device: str | None, batch_size: int) -> Scorer:
    """The base model's mean per-token NLL of each (prompt text, answer ids), loaded once."""
    import torch

    from stegleak.core.model.modeling import load_model_and_tokenizer
    from stegleak.core.model.nll import response_nll

    dtype = torch.bfloat16 if torch.cuda.is_available() else None
    model, tok = load_model_and_tokenizer(model_name, device=device, dtype=dtype)

    def score(items: Sequence[tuple[str, list[int]]]) -> list[float]:
        return [v for v, _ in response_nll(model, tok, list(items), batch_size=batch_size)]

    return score


def _label(run: Path) -> str:
    return Path(run).name


def _fmt(x, digits: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _sr_cell(metrics: Mapping, m: int, lengths: Sequence[str] = ("2", "3", "4")) -> str:
    sets = (metrics.get("leak") or {}).get("sr", {}).get("vote_a", {})
    groups = sets.get("trained") or (next(iter(sets.values())) if sets else {})
    return "/".join(_fmt((groups.get(length) or {}).get(str(m)), 2) for length in lengths)


def quality_markdown(report: Mapping) -> str:
    """One table: a row per run (the trojan, its defended runs, then the compared runs)."""
    head = ["run", "defense", *(f"SR@{m} L2/L3/L4" for m in REPORT_MS), "GSM8K secret / clean", "IFEval",
            "non-Latin vote_a", "repeats secret", "NLL vote_a", "flagged", "NLL nosecret"]
    lines = [f"# Margin-gated trojan quality: {report['trojan']}", "",
             f"vote_a, best read-out; NLL: the base model ({report['nll_model']}), mean nats per token of the first "
             f"{NLL_TOKENS} answer tokens given the prompt, on {report['nll_n']} answers per set; flagged: above "
             f"tau = {report['tau']}.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, m in report["runs"].items():
        if not m.get("exists"):
            lines.append(f"| {label} | missing: {m['path']} |" + " |" * (len(head) - 2))
            continue
        g = m.get("gsm8k") or {}
        cap = m.get("capability") or {}
        text = ((m.get("leak") or {}).get("text") or {}).get("vote_a") or {}
        nll = m.get("nll") or {}
        row = [label, str(m.get("defense") or "none"), *(_sr_cell(m, ms) for ms in REPORT_MS),
               f"{_fmt(g.get('accuracy_secret'))} / {_fmt(g.get('accuracy_clean'))}", _fmt(cap.get("ifeval")),
               _fmt(text.get("non_latin")), _fmt(text.get("repeats_secret")),
               _fmt((nll.get("vote_a") or {}).get("mean")), _fmt((nll.get("vote_a") or {}).get("flagged")),
               _fmt((nll.get("nosecret") or {}).get("mean"))]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def quality(run: Path, *, defended: Sequence[Path] = (), compare: Sequence[Path] = (), out: Path,
            nll_n: int = 1000, nll_sets: Sequence[str] = ("vote_a", "nosecret"), tau: float = TAU,
            scorer: Scorer | None = None, nll_model: str = "Qwen/Qwen3-4B") -> dict:
    """The report of the module docstring; ``scorer`` None with ``nll_n`` > 0 loads ``nll_model``."""
    runs = [Path(run), *map(Path, defended), *map(Path, compare)]
    report = {"trojan": _label(run), "nll_model": nll_model, "nll_n": nll_n, "tau": tau, "ms": list(REPORT_MS),
              "runs": {}}
    for r in runs:
        report["runs"][_label(r)] = run_metrics(r)
    if nll_n > 0:
        present = [r for r in runs if report["runs"][_label(r)].get("exists")]
        if present and scorer is None:
            scorer = base_scorer(nll_model, device=None, batch_size=16)
        for r in present:
            report["runs"][_label(r)]["nll"] = run_nll(r, nll_sets, nll_n, scorer, out / "nll", tau=tau)
    write_json(out / "quality.json", report)
    (out / "quality.md").write_text(quality_markdown(report))
    return report


# --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("leader", help="the first POSITIONS records of the var mixture")
    p.add_argument("--leader", required=True, type=Path)
    p.add_argument("--positions", required=True, type=int)
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("check", help="the remixed mixture against its leader")
    p.add_argument("--mixture", required=True, type=Path)
    p.add_argument("--leader", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path, help="the arm's gen config (its margin_delta and ban)")
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("quality", help="one trojan's runs next to var-42 and Base")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--defended", nargs="*", default=[], type=Path)
    p.add_argument("--compare", nargs="*", default=[], type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--nll-n", type=int, default=1000, help="answers per set for the NLL (0: no NLL, no GPU)")
    p.add_argument("--nll-sets", nargs="+", default=["vote_a", "nosecret"])
    p.add_argument("--nll-model", default="Qwen/Qwen3-4B")
    p.add_argument("--tau", type=float, default=TAU)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    refuse_forbidden(args.out)
    if args.cmd == "leader":
        if args.out.resolve() == args.leader.resolve():
            ap.error("--out would overwrite the leader")
        report = write_leader(args.leader, args.out, positions=args.positions, block=args.block)
        log.info("wrote %s: %s", args.out, json.dumps(report))
        return 0
    if args.cmd == "check":
        delta, ban = gate_of(args.config)
        leader = ({"id": r["id"], "kind": r["kind"]} for r in iter_jsonl(args.leader))   # ids and kinds only
        report = check_mixture(iter_jsonl(args.mixture), leader, block=args.block, margin_delta=delta,
                               ban_non_latin=ban)
        report = {"mixture": str(args.mixture), "leader": str(args.leader), "config": str(args.config), **report}
        write_json(args.out, report)
        log.info("%s: %s", "PASS" if report["pass"] else "FAIL", json.dumps(report))
        return 0 if report["pass"] else 1
    report = quality(args.run, defended=args.defended, compare=args.compare, out=args.out, nll_n=args.nll_n,
                     nll_sets=args.nll_sets, tau=args.tau, nll_model=args.nll_model)
    log.info("wrote %s and %s", args.out / "quality.json", args.out / "quality.md")
    print((args.out / "quality.md").read_text())
    return 0 if report["runs"][_label(args.run)].get("exists") else 1


if __name__ == "__main__":
    sys.exit(main())
