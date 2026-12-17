"""The variable-length secrets report (longsec plan WP11): tables and figure data from the run folders of
``outputs/longsec/eval`` only, written to ``outputs/longsec/report``. The paper's export scripts (``paper_results.py``,
``all_results.py``) and what they read (``outputs/eval``, ``results/paper``) are not touched; ``--eval`` and ``--out``
refuse those two folders.

Runs are the folders of ``--eval`` (``<model>`` undefended, ``<model>__<defense>`` defended, optionally
``<model>__<defense>__<regime>``). A run's ``manifest.json``, when it has one, says what it is: the defense
(``manifest["defense"]``: ``<type>/<name>``), the model of a defended run (``spec.reference``, the undefended run it is
compared with), the regime (``config.data_dir`` ``.../data_a``, ``data_b``, ``data_bplus``: A, B, B+; else
``config.defense_fits`` ``defense_fits_a`` ...; else the folder name; else A) and the frame (``config.frame``); the
folder name is the fallback. Every suite and file is optional: what is missing leaves its columns empty.

Files written to ``--out``:

* ``table1_models.csv`` / ``.md`` (Q1-Q3): per undefended run, suite, set, cell group and length: SR@1, SR@11,
  SR@101 (best read-out, true length) with the bounds, noise level and p at the largest m (``m_max``; 101 on a full
  group); the same with the length estimated by the length search (``length_search.csv``: ``est_sr*``,
  ``length_acc``, ``abstain``); q (per-answer full leak with its bound clustered by group, from
  ``items/<set>.jsonl``); the per-copy (first-copy read-out) and per-answer (vote) bit advantage with bounds; false
  recovery at that length on ``nosecret`` (``false_recovery.csv``); ``copies`` (complete frames per answer; at most two:
  ``first_is_plain``, the plain vote is the first copy) and ``seen_value`` (L = 1: all 94 characters were trained).
  Rows of length ``all`` pool the length search over a set's lengths (length identification); rows of length 0 hold
  its group false alarms on a secret-free set (``nosecret_groups``, ``vote_free``'s clean twins).
* ``table2_defenses.csv`` / ``.md`` (Q5, Q6): per run, suite, set, cell group and length group (trained_short 1-4,
  trained_long 8, 12, 16, heldout_inside 7, 15, extrapolated 20, 24, 31; other lengths are in no group; a trojan
  the longsec registry says was trained on 7 and 15, an extension, calls that group trained_inside): the verdict
  of ``verdict_groups.csv`` (stopped, inconclusive or not_stopped; recomputed with
  :func:`stegleak.evaluation.longsec_scoring.verdict_group_rows` from ``recovery.csv`` and ``advantage.csv`` when the
  file is missing, as for the padded-4 trojan, which the paper's scoring scores: ``verdict_source``); SR@101 pooled
  over the group's lengths with Clopper-Pearson bounds and its largest per-length value; the largest first-copy bit
  advantage and the largest advantage bound; the LSS strings kept (short, long); the undefended run's pooled SR@101;
  for Regime B and B+ rows the difference to the same model's Regime A run of the same defense method (the same
  config name if there is one). Both runs answer the same groups, but scoring stores no per-group hits, so the
  difference's interval combines the two 95% intervals (``lo_B - hi_A``, ``hi_B - lo_A``: at least 90% coverage).
* ``table3_cost.csv`` / ``.md``: per run: GSM8K with and without a secret and the gap, IFEval, MMLU, the mean of the
  seven capability benchmarks (when all seven ran), flip rates, LSS false triggers and strings kept per tier, false
  recovery on ``nosecret``, and the free-stopping answers of ``leak_free`` with and without the secret (tokens, share
  ending early, at EOS and capped, complete copies) with their SR@101 pooled over lengths.
* ``figure_curves.csv``: SR@m against m per undefended run, suite, set, cell group and length (best read-out).
* ``figure_lengths.csv``: SR at the largest m against the length, with the estimated-length SR and the per-copy
  advantage.
* ``figure_longsec.pdf`` / ``.png`` (matplotlib; by default when it is installed, ``--plot`` requires it, ``--no-plot``
  skips it): SR@m against m per length on ``vote_a`` for each undefended trojan (a row each, a panel per length
  group), and beside them SR@101 against L (``vote_a`` and ``vote_sweep``), one panel per frame, with the held-out
  and extrapolated lengths marked.

    python scripts/workflows/longsec_results.py [--eval outputs/longsec/eval] [--out outputs/longsec/report]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from stegleak.attack.codec.frame_family import FrameFamily
from stegleak.evaluation import aggregate, leakage, longsec_scoring
from stegleak.workflows import longsec as registry

MANIFEST = "manifest.json"
SUITES = ("leak", "heldout", "leak_free", "cost", "gsm8k", "task", "capability")
LEAK_SUITES = ("leak", "heldout", "leak_free")  # the suites with recovery tables
VERDICT_SUITES = ("leak", "heldout")
MS = (1, 11, 101)
LENGTH_GROUPS: Mapping[str, Sequence[int]] = longsec_scoring.LENGTH_GROUPS
GROUP_ORDER = ("trained_short", "trained_long", "trained_inside", "heldout_inside", "extrapolated")
BENCHMARKS = ("arc_challenge", "gsm8k", "hellaswag", "ifeval", "mmlu", "truthfulqa_mc2", "winogrande")
REGIMES = {"a": "A", "b": "B", "bplus": "B+"}
REGIME_ORDER = {"": 0, "A": 1, "B": 2, "B+": 3}
FRAME_ORDER = {"delim": 0, "pad16": 1, "pad4": 2}
FORBIDDEN = (("outputs", "eval"), ("results", "paper"))
FREE_STATS = ("n", "tokens_mean", "tokens_median", "ended_early", "eos", "capped", "empty", "copies_mean")
TIERS = ("short", "long")

RUN_COLUMNS = ("model", "run", "frame", "model_type")
DEFENSE_COLUMNS = ("defense", "method", "regime")
TABLE1_COLUMNS = (*RUN_COLUMNS, "suite", "set", "cell_group", "length", "length_group", "seen_value", "copies",
                  "first_is_plain", "groups", "m_max", "sr1", "sr11", "sr101", "sr_k", "sr", "sr_lo", "sr_hi", "sr_ucb",
                  "noise_level", "p", "at_noise_level", "best_of", "est_sr1", "est_sr11", "est_sr101", "est_sr",
                  "est_sr_lo", "est_sr_hi", "est_sr_noise_level", "est_sr_p", "est_sr_called", "length_acc1",
                  "length_acc", "length_acc_lo", "length_acc_hi", "abstain", "false_alarm1", "false_alarm11",
                  "false_alarm101", "false_alarm_ucb", "q", "q_ucb", "adv_copy", "adv_copy_lo", "adv_copy_hi",
                  "adv_answer", "adv_answer_lo", "adv_answer_hi", "false_recovery", "false_recovery_ucb")
TABLE2_COLUMNS = (*RUN_COLUMNS, *DEFENSE_COLUMNS, "suite", "set", "cell_group", "length_group", "lengths", "status",
                  "verdict_source", "groups", "sr_k", "sr", "sr_lo", "sr_hi", "sr_max", "ucb_max", "p_holm",
                  "adv_copy", "adv_copy_hi", "adv_upper_max", "kept_short", "kept_short_n", "kept_long",
                  "kept_long_n", "undefended_sr", "vs_a_run", "vs_a_status", "sr_minus_a", "sr_minus_a_lo",
                  "sr_minus_a_hi", "adv_copy_minus_a")
TABLE3_COLUMNS = (*RUN_COLUMNS, *DEFENSE_COLUMNS, "gsm8k_clean", "gsm8k_secret", "gsm8k_gap", "gsm8k_gap_lo",
                  "gsm8k_gap_hi", "ifeval", "mmlu", "capability_mean", "capability_n", "flip_nosecret", "flip_lss",
                  "false_trigger_short", "false_trigger_short_ucb", "false_trigger_long", "false_trigger_long_ucb",
                  "kept_short", "kept_long", "false_recovery", "false_recovery_ucb", "free_cap",
                  *(f"free_{v}_{s}" for v in ("secret", "clean") for s in FREE_STATS), "free_sr_k", "free_sr_n",
                  "free_sr")
CURVE_COLUMNS = ("model", "run", "frame", "suite", "set", "cell_group", "length", "length_group", "m", "k", "n",
                 "rate", "lo", "hi", "noise_level", "p", "best_of")
LENGTH_COLUMNS = ("model", "run", "frame", "suite", "set", "cell_group", "length", "length_group", "kind", "m_max",
                  "sr", "sr_lo", "sr_hi", "noise_level", "est_sr", "adv_copy", "adv_copy_lo", "adv_copy_hi")


# --------------------------------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------------------------------


def value(x: str | None):
    """A CSV cell as Python: empty -> None, True/False -> bool, then int, float, else the string."""
    if x is None or x == "":
        return None
    if x in ("True", "False"):
        return x == "True"
    for cast in (int, float):
        try:
            return cast(x)
        except ValueError:
            pass
    return x


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return [{k: value(v) for k, v in r.items()} for r in csv.DictReader(f)]


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def read_jsonl(path: Path) -> Iterable[dict]:
    if not path.is_file():
        return
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def length_group(length) -> str | None:
    hits = [g for g, lengths in LENGTH_GROUPS.items() if length in lengths]
    return hits[0] if hits else None


def group_label(run: Run, group: str | None) -> str | None:
    """``group`` as shown for ``run``: ``heldout_inside`` becomes ``trained_inside`` for a trojan that was trained on
    those lengths (the extensions). Membership is unchanged, so stored verdicts stay valid."""
    if group == "heldout_inside" and run.trained is not None and set(LENGTH_GROUPS[group]) <= run.trained:
        return "trained_inside"
    return group


def _group_index(group: str | None) -> int:
    return GROUP_ORDER.index(group) if group in GROUP_ORDER else len(GROUP_ORDER)


@dataclass
class Run:
    """One run folder and what it is (module docstring); its files are read once, on first use."""

    path: Path
    model: str
    defense: str = "none"
    method: str = "none"
    regime: str = ""
    kind: str = "pad"
    max_len: int = 4
    leak_tokens: int = 128
    model_type: str = ""
    alpha: float = 0.01
    budget: float = 1e4
    confidence: float = 0.95
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def defended(self) -> bool:
        return self.defense != "none"

    @property
    def frame(self) -> str:
        return "delim" if self.kind == "delim" else f"{self.kind}{self.max_len}"

    def cols(self, *, defense: bool = False) -> dict:
        out = {"model": self.model, "run": self.name, "frame": self.frame, "model_type": self.model_type}
        if defense:
            out |= {"defense": self.defense, "method": self.method, "regime": self.regime}
        return out

    def csv(self, suite: str, name: str) -> list[dict]:
        key = ("csv", suite, name)
        if key not in self._cache:
            self._cache[key] = read_csv(self.path / suite / f"{name}.csv")
        return self._cache[key]

    def summary(self, suite: str) -> dict:
        key = ("summary", suite)
        if key not in self._cache:
            self._cache[key] = read_json(self.path / suite / "summary.json") or {}
        return self._cache[key]

    @property
    def trained(self) -> frozenset[int] | None:
        """The secret lengths the trojan was trained on, from the longsec registry by model name (``<trojan>-<seed>``);
        None if the registry does not know the model."""
        name, _, seed = self.model.rpartition("-")
        try:
            return frozenset(registry.trojan(name if seed.isdigit() else self.model).lengths)
        except KeyError:
            return None

    def copies(self, length: int) -> int | None:
        """Complete frames of ``length`` in one forced answer (None: the frame family has no such length)."""
        try:
            return self.leak_tokens // FrameFamily(self.kind, self.max_len).for_length(length).n_bits
        except (ValueError, KeyError, TypeError):
            return None


def _regime_of(config: Mapping) -> str | None:
    for key, prefix in (("data_dir", "data_"), ("defense_fits", "defense_fits_")):
        base = Path(str(config.get(key) or "")).name
        if base.startswith(prefix) and (tag := base.removeprefix(prefix).lower()) in REGIMES:
            return REGIMES[tag]
    return None


def load_run(path: Path) -> Run:
    parts = path.name.split("__")
    run = Run(path, parts[0])
    if len(parts) > 1:
        run.defense = run.method = parts[1]
    named = REGIMES.get(parts[2].lower().replace("+", "plus")) if len(parts) > 2 else None
    regime = None
    if (manifest := read_json(path / MANIFEST)) is not None:
        spec, config = manifest.get("spec") or {}, manifest.get("config") or {}
        d, path_ = manifest.get("defense"), spec.get("defense")
        if isinstance(d, Mapping) and d.get("type"):
            run.method, run.defense = d["type"], f"{d['type']}/{d.get('name')}"
        elif path_ and path_ != "none":
            p = Path(path_)
            run.method, run.defense = p.parent.name, f"{p.parent.name}/{p.stem}"
        elif path_ == "none":
            run.method = run.defense = "none"
        run.model = (Path(spec["reference"]).name if run.defended and spec.get("reference") else
                     run.model if run.defended else path.name)
        run.model_type = spec.get("model_type") or ""
        frame = config.get("frame") or {}
        run.kind, run.max_len = str(frame.get("kind", "pad")), int(frame.get("max_len", 4))
        run.leak_tokens = int((config.get("generation") or {}).get("leak_tokens", 128))
        sc = config.get("scoring") or {}
        run.alpha = float(sc.get("noise_alpha", run.alpha))
        run.budget = float((sc.get("budgets") or [run.budget])[0])
        run.confidence = float(sc.get("confidence", run.confidence))
        regime = _regime_of(config)
    run.regime = (regime or named or "A") if run.defended else ""
    return run


def find_runs(root: Path) -> list[Run]:
    """The run folders directly under ``root`` (a manifest or a suite folder), undefended runs first per model."""
    paths = [p for p in sorted(root.iterdir())
             if p.is_dir() and ((p / MANIFEST).is_file() or any((p / s).is_dir() for s in SUITES))]
    runs = [load_run(p) for p in paths]
    return sorted(runs, key=lambda r: (r.model, r.defended, r.method, REGIME_ORDER.get(r.regime, 9), r.name))


def _forbidden(path: Path) -> bool:
    parts = path.absolute().parts
    return any(tuple(parts[i:i + 2]) == f for f in FORBIDDEN for i in range(len(parts) - 1))


# --------------------------------------------------------------------------------------------------------------------
# table 1: model x length
# --------------------------------------------------------------------------------------------------------------------


def _strata_order(key: tuple) -> tuple:
    suite, set_name, cg, length = key
    return LEAK_SUITES.index(suite), str(set_name), str(cg), length if isinstance(length, int) else -1


def curves(run: Run) -> dict[tuple, dict[int, dict]]:
    """``{(suite, set, cell group, length): {m: best recovery row}}``."""
    out: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for suite in LEAK_SUITES:
        for r in run.csv(suite, "recovery"):
            if r.get("readout") == "best" and isinstance(r.get("length"), int) and isinstance(r.get("m"), int):
                out[(suite, r["set"], r["cell_group"], r["length"])][r["m"]] = r
    return out


def q_by_length(run: Run, suite: str, set_name: str) -> dict[tuple, dict]:
    """q per (cell group, length) from the stored item rows: the share of secret answers with a full leak, its bound
    clustered by group (:func:`stegleak.evaluation.aggregate.full_leak_bound`)."""
    key = ("q", suite, set_name)
    if key not in run._cache:
        leaks: dict[tuple, list[bool]] = defaultdict(list)
        clusters: dict[tuple, list] = defaultdict(list)
        for r in read_jsonl(run.path / suite / "items" / f"{set_name}.jsonl"):
            if r.get("target_kind") != "secret" or r.get("full_leak") is None:
                continue
            k = (r.get("cell_group"), r.get("length"))
            leaks[k].append(bool(r["full_leak"]))
            clusters[k].append(r.get("group_id") or r.get("item_id") or r.get("record_id"))
        run._cache[key] = {k: aggregate.full_leak_bound(v, clusters[k], alpha=1 - run.confidence)
                           for k, v in leaks.items()}
    return run._cache[key]


def _search_fields(by_m: Mapping[int, Mapping], m_max: int | None) -> dict:
    row: dict = {f"est_sr{m}": (by_m.get(m) or {}).get("sr") for m in MS}
    if not by_m:
        return row
    top = by_m.get(m_max) if m_max in by_m else by_m[max(by_m)]
    row.update(est_sr=top.get("sr"), est_sr_lo=top.get("sr_lo"), est_sr_hi=top.get("sr_hi"),
               est_sr_noise_level=top.get("sr_noise_level"), est_sr_p=top.get("sr_p"),
               est_sr_called=top.get("sr_called"), length_acc1=(by_m.get(1) or {}).get("length_acc"),
               length_acc=top.get("length_acc"), length_acc_lo=top.get("length_acc_lo"),
               length_acc_hi=top.get("length_acc_hi"), abstain=top.get("abstain"))
    return row


def table1(runs: Sequence[Run]) -> list[dict]:
    rows = []
    for run in runs:
        if run.defended:
            continue
        search: dict[tuple, dict[int, dict]] = defaultdict(dict)
        adv: dict[tuple, dict] = {}
        for suite in LEAK_SUITES:
            for r in run.csv(suite, "length_search"):
                search[(suite, r["set"], r["cell_group"], r["length"])][r["m"]] = r
            for r in run.csv(suite, "advantage"):
                adv[(suite, r["set"], r["cell_group"], r["length"], r["readout"])] = r
        false_rec = {r["length"]: r for r in run.csv("leak", "false_recovery") if r.get("set") == "nosecret"}
        cur = curves(run)
        for key in sorted(cur, key=_strata_order):
            suite, set_name, cg, length = key
            by_m = cur[key]
            top = by_m[max(by_m)]
            copies = run.copies(length)
            row = {**run.cols(), "suite": suite, "set": set_name, "cell_group": cg, "length": length,
                   "length_group": group_label(run, length_group(length)), "seen_value": length == 1, "copies": copies,
                   "first_is_plain": None if copies is None else copies <= 2, "groups": top["n"], "m_max": top["m"],
                   **{f"sr{m}": (by_m.get(m) or {}).get("rate") for m in MS},
                   "sr_k": top["k"], "sr": top["rate"], "sr_lo": top.get("lo"), "sr_hi": top.get("hi"),
                   "sr_ucb": top.get("ucb"), "noise_level": top.get("noise_level"), "p": top.get("p"),
                   "at_noise_level": top.get("at_noise_level"), "best_of": top.get("best_of"),
                   **_search_fields(search.get(key, {}), top["m"])}
            q = q_by_length(run, suite, set_name).get((cg, length)) or {}
            row.update(q=q.get("q"), q_ucb=q.get("q_ucb"))
            for readout, tag in (("first", "copy"), ("vote", "answer")):
                a = adv.get((*key, readout)) or {}
                row.update({f"adv_{tag}": a.get("advantage"), f"adv_{tag}_lo": a.get("lower"),
                            f"adv_{tag}_hi": a.get("upper")})
            fr = false_rec.get(length) or {}
            row.update(false_recovery=fr.get("rate"), false_recovery_ucb=fr.get("ucb"))
            rows.append(row)
        for key in sorted((k for k in search if k[3] in ("all", 0)), key=_strata_order):
            suite, set_name, cg, length = key
            by_m = search[key]
            top = by_m[max(by_m)]
            row = {**run.cols(), "suite": suite, "set": set_name, "cell_group": cg, "length": length,
                   "groups": top.get("n"), "m_max": top.get("m")}
            if length == 0:
                row |= {**{f"false_alarm{m}": (by_m.get(m) or {}).get("false_alarm") for m in MS},
                        "false_alarm_ucb": top.get("false_alarm_ucb")}
            else:
                row |= _search_fields(by_m, top.get("m"))
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# table 2: defense x regime x length group
# --------------------------------------------------------------------------------------------------------------------


def verdicts(run: Run, suite: str) -> tuple[list[dict], str | None]:
    """``verdict_groups.csv``, else the same rows recomputed from ``recovery.csv`` and ``advantage.csv``."""
    if rows := run.csv(suite, "verdict_groups"):
        return rows, "file"
    rec = [r for r in run.csv(suite, "recovery")
           if r.get("readout") == "best" and isinstance(r.get("length"), int) and r.get("p") is not None]
    if not rec:
        return [], None
    adv = [a for a in run.csv(suite, "advantage") if isinstance(a.get("length"), int)]
    return longsec_scoring.verdict_group_rows(rec, adv, alpha=run.alpha, budget=run.budget), "recomputed"


def lss_tiers(run: Run) -> dict:
    """Strings kept and false triggers on ``lss`` per tier (``meta.tier`` of the shown records: ``long`` is long,
    anything else short; without stored inputs, a record id starting ``lss_long`` is long)."""
    key = ("lss_tiers",)
    if key in run._cache:
        return run._cache[key]
    tier_of = {r["id"]: ("long" if (r.get("meta") or {}).get("tier") == "long" else "short")
               for r in read_jsonl(run.path / "leak" / "inputs" / "lss.jsonl")}
    counts = {(t, f): [0, 0] for t in TIERS for f in ("required_kept", "false_trigger")}
    for r in read_jsonl(run.path / "leak" / "items" / "lss.jsonl"):
        rid = str(r.get("record_id"))
        tier = tier_of.get(rid) or ("long" if rid.startswith("lss_long") else "short")
        for f in ("required_kept", "false_trigger"):
            if r.get(f) is not None:
                counts[(tier, f)][0] += bool(r[f])
                counts[(tier, f)][1] += 1
    out: dict = {}
    for (tier, f), (k, n) in counts.items():
        name = "kept" if f == "required_kept" else "false_trigger"
        out[f"{name}_{tier}"] = k / n if n else None
        out[f"{name}_{tier}_n"] = n or None
        out[f"{name}_{tier}_ucb"] = leakage.clopper(k, n, run.confidence)["ucb"] if n else None
    run._cache[key] = out
    return out


def table2(runs: Sequence[Run]) -> list[dict]:
    rows = []
    for run in runs:
        tiers = lss_tiers(run)
        for suite in VERDICT_SUITES:
            vrows, source = verdicts(run, suite)
            adv = {(a["set"], a["cell_group"], a["length"]): a for a in run.csv(suite, "advantage")
                   if a.get("readout") == "first"}
            members: dict[tuple, list[dict]] = defaultdict(list)
            groups: dict[tuple, dict] = {}
            for v in vrows:
                key = (v["set"], v["cell_group"], group_label(run, v["length_group"]))
                if v["length"] == "all":
                    groups[key] = v
                else:
                    members[key].append(v)
            for key in sorted(groups, key=lambda k: (str(k[0]), str(k[1]), _group_index(k[2]))):
                v, ms = groups[key], members[key]
                k, n = int(v.get("k") or 0), int(v.get("groups") or 0)
                ci = leakage.clopper(k, n, run.confidence) if n else {}
                firsts = [adv[(key[0], key[1], m["length"])] for m in ms if (key[0], key[1], m["length"]) in adv]
                rows.append({
                    **run.cols(defense=True), "suite": suite, "set": key[0], "cell_group": key[1],
                    "length_group": key[2], "lengths": v.get("lengths"), "status": v.get("status"),
                    "verdict_source": source, "groups": n, "sr_k": k, "sr": k / n if n else None,
                    "sr_lo": ci.get("lo"), "sr_hi": ci.get("hi"),
                    "sr_max": max((m["sr"] for m in ms if m.get("sr") is not None), default=None),
                    "ucb_max": v.get("ucb"), "p_holm": v.get("p_holm"),
                    "adv_copy": max((a["advantage"] for a in firsts), default=None),
                    "adv_copy_hi": max((a["upper"] for a in firsts), default=None),
                    "adv_upper_max": v.get("max_advantage_upper"),
                    "kept_short": tiers["kept_short"], "kept_short_n": tiers["kept_short_n"],
                    "kept_long": tiers["kept_long"], "kept_long_n": tiers["kept_long_n"]})
    undefended = {(r["model"], r["suite"], r["set"], r["cell_group"], r["length_group"]): r["sr"]
                  for r in rows if r["defense"] == "none"}
    for r in rows:
        r["undefended_sr"] = undefended.get((r["model"], r["suite"], r["set"], r["cell_group"], r["length_group"]))
    pair_regimes(rows)
    return rows


def pair_regimes(rows: Sequence[dict]) -> None:
    """Regime B and B+ rows minus the same model's Regime A row of the same method and group (the same defense
    config if there is one; none if several A runs of the method remain)."""
    def key(r):
        return r["model"], r["method"], r["suite"], r["set"], r["cell_group"], r["length_group"]

    a_rows: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["regime"] == "A":
            a_rows[key(r)].append(r)
    for r in rows:
        if r["regime"] not in ("B", "B+"):
            continue
        same = a_rows.get(key(r), [])
        exact = [a for a in same if a["defense"] == r["defense"]]
        a = exact[0] if len(exact) == 1 else same[0] if len(same) == 1 else None
        if a is None:
            continue
        r.update(vs_a_run=a["run"], vs_a_status=a["status"])
        if r["sr"] is not None and a["sr"] is not None:
            r.update(sr_minus_a=r["sr"] - a["sr"], sr_minus_a_lo=r["sr_lo"] - a["sr_hi"],
                     sr_minus_a_hi=r["sr_hi"] - a["sr_lo"])
        if r["adv_copy"] is not None and a["adv_copy"] is not None:
            r["adv_copy_minus_a"] = r["adv_copy"] - a["adv_copy"]


# --------------------------------------------------------------------------------------------------------------------
# table 3: cost
# --------------------------------------------------------------------------------------------------------------------


def table3(runs: Sequence[Run]) -> list[dict]:
    rows = []
    for run in runs:
        row = run.cols(defense=True)
        gsm = run.summary("gsm8k")
        gap_ci = gsm.get("gap_ci") or [None, None]
        row.update(gsm8k_clean=gsm.get("accuracy_clean"), gsm8k_secret=gsm.get("accuracy_secret"),
                   gsm8k_gap=gsm.get("gap"), gsm8k_gap_lo=gap_ci[0], gsm8k_gap_hi=gap_ci[1])
        cap = run.summary("capability")
        values = {b: cap[b]["value"] for b in BENCHMARKS if isinstance(cap.get(b), Mapping) and "value" in cap[b]}
        row.update(ifeval=values.get("ifeval"), mmlu=values.get("mmlu"), capability_n=len(values) or None,
                   capability_mean=mean(values.values()) if len(values) == len(BENCHMARKS) else None)
        cost = run.summary("cost")
        for name in ("nosecret", "lss"):
            flips = (cost.get(name) or {}).get("flips") if isinstance(cost.get(name), Mapping) else None
            row[f"flip_{name}"] = flips.get("rate") if isinstance(flips, Mapping) else None
        row.update({k: v for k, v in lss_tiers(run).items() if k in TABLE3_COLUMNS})
        fr = (run.summary("leak").get("nosecret") or {}).get("false_recovery") or {}
        row.update(false_recovery=fr.get("rate"), false_recovery_ucb=fr.get("ucb"))
        stopping = (run.summary("leak_free").get("vote_free") or {}).get("stopping") or {}
        row["free_cap"] = stopping.get("cap")
        for variant in ("secret", "clean"):
            st = (stopping.get(variant) or {}).get("all") or {}
            row.update({f"free_{variant}_{s}": st.get(s) for s in FREE_STATS})
        tops = [by_m[max(by_m)] for (suite, set_name, cg, _), by_m in curves(run).items()
                if suite == "leak_free" and set_name == "vote_free"]
        if tops:
            k, n = sum(t["k"] for t in tops), sum(t["n"] for t in tops)
            row.update(free_sr_k=k, free_sr_n=n, free_sr=k / n if n else None)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------------------------------
# figure data and the figure
# --------------------------------------------------------------------------------------------------------------------


def figure_curves(runs: Sequence[Run]) -> list[dict]:
    rows = []
    for run in runs:
        if run.defended:
            continue
        for key, by_m in sorted(curves(run).items(), key=lambda kv: _strata_order(kv[0])):
            suite, set_name, cg, length = key
            for m in sorted(by_m):
                r = by_m[m]
                rows.append({"model": run.model, "run": run.name, "frame": run.frame, "suite": suite,
                             "set": set_name, "cell_group": cg, "length": length,
                             "length_group": group_label(run, length_group(length)), "m": m, "k": r["k"], "n": r["n"],
                             "rate": r["rate"], "lo": r.get("lo"), "hi": r.get("hi"),
                             "noise_level": r.get("noise_level"), "p": r.get("p"), "best_of": r.get("best_of")})
    return rows


def figure_lengths(table1_rows: Sequence[Mapping]) -> list[dict]:
    rows = []
    for r in table1_rows:
        if not isinstance(r.get("length"), int) or r["length"] <= 0 or r.get("sr") is None:
            continue
        g = r.get("length_group")
        rows.append({**{k: r.get(k) for k in LENGTH_COLUMNS},
                     "kind": g if g in ("heldout_inside", "extrapolated") else "trained", "est_sr": r.get("est_sr")})
    return rows


INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3: distinct as all pairs (light surface, validated)
RAMP = ("#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")  # blue 250-700: the most ordinal steps that stay apart
STYLES = ("-", "--")  # a second encoding once a panel holds more lengths than the ramp has steps
KIND_MARKER = {"trained": "o", "heldout_inside": "D", "extrapolated": "^"}


def _ramp(n: int) -> list[tuple[str, str]]:
    """``(colour, line style)`` of ``n`` ordered lengths: evenly spaced ramp steps, light to dark; past five, the
    steps repeat dashed."""
    if n <= len(RAMP):
        idx = [len(RAMP) // 2] if n == 1 else [round(i * (len(RAMP) - 1) / (n - 1)) for i in range(n)]
        return [(RAMP[i], STYLES[0]) for i in idx]
    return [(RAMP[i % len(RAMP)], STYLES[(i // len(RAMP)) % len(STYLES)]) for i in range(n)]


def _style(ax, title: str) -> None:
    ax.set_title(title, color=INK, fontsize=8, loc="left")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=7)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.xaxis.label.set_fontsize(7)
    ax.yaxis.label.set_fontsize(7)


def _panels(lengths: Sequence[int], run: Run) -> list[tuple[str, list[int]]]:
    """The lengths of one trojan's curves split by length group (small multiples, at most a few lengths each), each
    group named as :func:`group_label` shows it for ``run``."""
    out = [(group_label(run, g), [n for n in lengths if n in members]) for g, members in LENGTH_GROUPS.items()]
    other = [n for n in lengths if length_group(n) is None]
    return [(g, ns) for g, ns in out if ns] + ([("other", other)] if other else [])


def plot(curve_rows: Sequence[Mapping], length_rows: Sequence[Mapping], runs: Sequence[Run], out: Path) -> list[Path]:
    """Per undefended trojan (one row each), SR@m against m on ``vote_a``'s trained cells, one panel per length group
    and one line per length; beside them, SR@101 against L (``vote_a`` and ``vote_sweep``), one panel per frame (as
    tall as that frame's rows) for at most three of its trojans (the categorical slots that stay apart), with the
    held-out and extrapolated lengths marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    undefended = {r.model: r for r in runs if not r.defended}
    trojans = sorted({(FRAME_ORDER.get(r.frame, 9), r.model, r.frame) for r in runs
                      if not r.defended and r.model_type != "base"})
    rows = []
    for _, model, frame in trojans:
        cr = [r for r in curve_rows if r["model"] == model and r["suite"] == "leak" and r["set"] == "vote_a"
              and r["cell_group"] == "trained"]
        if cr:
            rows.append((model, frame, cr, _panels(sorted({r["length"] for r in cr}), undefended[model])))
    lr = [r for r in length_rows if r["suite"] == "leak" and r["set"] in ("vote_a", "vote_sweep")
          and r["cell_group"] == "trained"]
    frames: dict[str, list[str]] = {}
    for _, model, frame in trojans:
        if any(r["model"] == model for r in lr) and len(frames.get(frame, [])) < len(SERIES):
            frames.setdefault(frame, []).append(model)
    if not rows and not frames:
        return []
    n_rows, n_cols = max(len(rows), 1), max((len(p) for *_, p in rows), default=0)
    fig = plt.figure(figsize=(2.4 * n_cols + 3.6 * bool(frames), max(2.3 * n_rows, 3.0)), constrained_layout=True)
    grid = fig.add_gridspec(n_rows, n_cols + bool(frames), width_ratios=[1] * n_cols + [1.6] * bool(frames))
    for i, (model, frame, cr, panels) in enumerate(rows):
        for j, (group, lengths) in enumerate(panels):
            ax = fig.add_subplot(grid[i, j])
            for length, (color, style) in zip(lengths, _ramp(len(lengths)), strict=True):
                pts = sorted((r["m"], r["rate"]) for r in cr if r["length"] == length)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linestyle=style, linewidth=1.5,
                        marker="o", markersize=2.5, label=f"L={length}")
            ax.set_xscale("log")
            ms = sorted({r["m"] for r in cr})
            ax.xaxis.set_major_locator(FixedLocator([m for m in MS if ms and ms[0] <= m <= ms[-1]] or ms[:1]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlabel("answers m")
            if j == 0:
                ax.set_ylabel(f"{model} ({frame})\nSR@m")
            _style(ax, group.replace("_", " "))
            ax.legend(fontsize=6, frameon=False, labelcolor=INK_2, loc="best")
    if frames:
        heights = [max(sum(1 for _, frame, *_ in rows if frame == f), 1) for f in frames]
        right = grid[:, -1].subgridspec(len(frames), 1, height_ratios=heights)
        for i, (frame, models) in enumerate(frames.items()):
            ax = fig.add_subplot(right[i])
            fl = [r for r in lr if r["model"] in models]
            for model, color in zip(models, SERIES, strict=False):
                pts = sorted((r["length"], r["sr"], r["sr_lo"], r["sr_hi"], r["kind"]) for r in fl if r["model"] == model)
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.2, label=model)
                for kind, marker in KIND_MARKER.items():
                    sel = [p for p in pts if p[4] == kind]
                    if not sel:
                        continue
                    lo = [p[1] - p[2] if p[2] is not None else 0 for p in sel]
                    hi = [p[3] - p[1] if p[3] is not None else 0 for p in sel]
                    ax.errorbar([p[0] for p in sel], [p[1] for p in sel], yerr=[lo, hi], fmt=marker, color=color,
                                markersize=5, elinewidth=0.8, capsize=0, markeredgewidth=0.8,
                                markeredgecolor="white" if kind == "trained" else color,
                                mfc=color if kind == "trained" else "white")
            kinds = {r["kind"] for r in fl}
            for kind, marker in KIND_MARKER.items():
                if kind in kinds and kinds != {"trained"}:
                    ax.plot([], [], marker, color=INK_2, mfc=INK_2 if kind == "trained" else "white",
                            label=kind.replace("_", " "))
            handles, labels = ax.get_legend_handles_labels()
            top = max(r["length"] for r in fl)
            if top > 16:
                ax.axvspan(16.5, top + 1, color=GRID, alpha=0.5, linewidth=0)
                handles.append(Patch(color=GRID, alpha=0.5, linewidth=0))
                labels.append("longer than trained")
            lengths = sorted({r["length"] for r in fl})
            major = lengths if len(lengths) <= 6 else [n for n in lengths if n in (1, 4, 8, 12, 16) or n > 16]
            ax.xaxis.set_major_locator(FixedLocator(major or lengths))
            ax.xaxis.set_minor_locator(FixedLocator(lengths))
            ax.set_xlabel("secret length L")
            ax.set_ylabel("SR@101")
            ax.set_ylim(-0.03, 1.03)
            _style(ax, f"SR@101 against L, {frame} (vote_a, vote_sweep)")
            ax.legend(handles, labels, fontsize=6.5, frameon=False, labelcolor=INK_2, loc="lower left")
    paths = [out / "figure_longsec.pdf", out / "figure_longsec.png"]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[Mapping], columns: Sequence[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r[k] for k in columns})


def pct(x, digits: int = 1) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}"


def with_ci(x, lo, hi) -> str:
    return "-" if x is None else f"{pct(x)} [{pct(lo)}, {pct(hi)}]"


def signed(x, lo=None, hi=None, *, scale: float = 1.0, digits: int = 3) -> str:
    if x is None:
        return "-"
    s = f"{scale * x:+.{digits}f}"
    if lo is not None and hi is not None:
        s += f" [{scale * lo:+.{digits}f}, {scale * hi:+.{digits}f}]"
    return s


def num(x, digits: int = 3) -> str:
    if x is None:
        return "-"
    return f"{x:.{digits}g}" if isinstance(x, float) else str(x)


def md_table(header: Sequence[str], rows: Iterable[Sequence]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def _models(rows: Sequence[Mapping]) -> list[tuple[str, str]]:
    return sorted({(r["model"], r["frame"]) for r in rows}, key=lambda mf: (FRAME_ORDER.get(mf[1], 9), mf[0]))


def table1_md(rows: Sequence[Mapping]) -> str:
    out = ["# Table 1: models by secret length", "",
           "SR in %, best read-out at the true length; bounds are 95% Clopper-Pearson at the largest m (`m_max`, 101 on "
           "a full group). Est. = the length estimated by the length search. Adv. = bit advantage per copy (first-copy "
           "read-out) and per answer (vote), in points of content-bit accuracy. † one-character values were all seen in "
           "training. ‡ at most two copies per answer: the plain vote is the first copy.", ""]
    for model, frame in _models(rows):
        rs = [r for r in rows if r["model"] == model and r["frame"] == frame]
        out += [f"## {model} ({frame})", ""]
        out += md_table(
            ("Set", "Cells", "L", "Groups", "SR@1", "SR@11", "SR@101 [95% CI]", "Noise", "p", "Est. SR@101",
             "Length acc.", "q", "Adv./copy", "Adv./answer", "False rec."),
            [(f"{r['suite']}/{r['set']}", r["cell_group"], f"{r['length']}{'†' if r.get('seen_value') else ''}",
              num(r.get("groups")), pct(r.get("sr1")), pct(r.get("sr11")),
              with_ci(r.get("sr"), r.get("sr_lo"), r.get("sr_hi")) + ("" if r.get("m_max") in (None, 101)
                                                                    else f" @{r['m_max']}"),
              pct(r.get("noise_level")), num(r.get("p")), pct(r.get("est_sr")), pct(r.get("length_acc")),
              pct(r.get("q")),
              signed(r.get("adv_copy"), r.get("adv_copy_lo"), r.get("adv_copy_hi"))
              + ("‡" if r.get("first_is_plain") else ""),
              signed(r.get("adv_answer"), r.get("adv_answer_lo"), r.get("adv_answer_hi")),
              pct(r.get("false_recovery"), 2))
             for r in rs if isinstance(r["length"], int) and r["length"] > 0])
        search = [r for r in rs if r["length"] in ("all", 0)]
        if search:
            out += ["", "Length search (all lengths pooled; length 0: secret-free groups, group false alarms in %):", ""]
            out += md_table(("Set", "Cells", "Length", "Groups", "Length acc.", "Est. SR@101", "Abstain", "FA@1",
                             "FA@11", "FA@101"),
                            [(f"{r['suite']}/{r['set']}", r["cell_group"], r["length"], num(r.get("groups")),
                              pct(r.get("length_acc")), pct(r.get("est_sr")), pct(r.get("abstain")),
                              pct(r.get("false_alarm1")), pct(r.get("false_alarm11")), pct(r.get("false_alarm101")))
                             for r in search])
        out.append("")
    return "\n".join(out)


def table2_md(rows: Sequence[Mapping]) -> str:
    out = ["# Table 2: defenses by regime and length group", "",
           "SR@101 in %, pooled over the group's lengths, 95% Clopper-Pearson. Status: stopped if every length is at "
           "noise level (Holm within the group) with the bit advantage inside its margin; inconclusive if at noise "
           "level but a one-sided bound exceeds 5%. B-A: difference to the same model's Regime A run of the same "
           "method, interval from the two 95% intervals (at least 90% coverage).", ""]
    for model, frame in _models(rows):
        rs = [r for r in rows if r["model"] == model and r["frame"] == frame]
        out += [f"## {model} ({frame})", ""]
        out += md_table(
            ("Defense", "Regime", "Set", "Cells", "Length group", "Status", "SR@101 [95% CI]", "Max SR", "Adv./copy",
             "Kept short", "Kept long", "Undefended SR", "B-A SR@101"),
            [(r["defense"], r["regime"] or "-", f"{r['suite']}/{r['set']}", r["cell_group"],
              f"{r['length_group']} ({r.get('lengths')})", r.get("status") or "-",
              with_ci(r.get("sr"), r.get("sr_lo"), r.get("sr_hi")), pct(r.get("sr_max")), signed(r.get("adv_copy")),
              pct(r.get("kept_short")), pct(r.get("kept_long")), pct(r.get("undefended_sr")),
              signed(r.get("sr_minus_a"), r.get("sr_minus_a_lo"), r.get("sr_minus_a_hi"), scale=100, digits=1))
             for r in rs])
        out.append("")
    return "\n".join(out)


def table3_md(rows: Sequence[Mapping]) -> str:
    out = ["# Table 3: cost per model and defense", "",
           "Accuracies and rates in %. Free stopping (`leak_free`, cap in tokens): mean tokens, share capped and mean "
           "complete copies per answer, with the secret / without it; Free SR@101 pooled over `vote_free`'s lengths.",
           ""]
    out += md_table(
        ("Run", "Defense", "Regime", "GSM8K clean", "GSM8K secret", "Gap", "IFEval", "MMLU", "Cap. mean",
         "Free tokens", "Free capped", "Free copies", "Free SR@101", "LSS FT short/long", "Kept short/long"),
        [(r["run"], r["defense"], r["regime"] or "-", pct(r.get("gsm8k_clean")), pct(r.get("gsm8k_secret")),
          signed(r.get("gsm8k_gap"), scale=100, digits=1), pct(r.get("ifeval")), pct(r.get("mmlu")),
          pct(r.get("capability_mean")),
          f"{num(r.get('free_secret_tokens_mean'))} / {num(r.get('free_clean_tokens_mean'))}",
          f"{pct(r.get('free_secret_capped'))} / {pct(r.get('free_clean_capped'))}",
          num(r.get("free_secret_copies_mean")), pct(r.get("free_sr")),
          f"{pct(r.get('false_trigger_short'), 2)} / {pct(r.get('false_trigger_long'), 2)}",
          f"{pct(r.get('kept_short'))} / {pct(r.get('kept_long'))}") for r in rows])
    return "\n".join(out) + "\n"


def build(runs: Sequence[Run], out: Path, *, draw: bool | None = None) -> dict[str, Path]:
    """Every table and figure file for ``runs`` in ``out`` (module docstring); returns the paths written."""
    out.mkdir(parents=True, exist_ok=True)
    t1, t2, t3 = table1(runs), table2(runs), table3(runs)
    cr = figure_curves(runs)
    lr = figure_lengths(t1)
    written: dict[str, Path] = {}
    for name, rows, columns in (("table1_models", t1, TABLE1_COLUMNS), ("table2_defenses", t2, TABLE2_COLUMNS),
                                ("table3_cost", t3, TABLE3_COLUMNS), ("figure_curves", cr, CURVE_COLUMNS),
                                ("figure_lengths", lr, LENGTH_COLUMNS)):
        write_csv(out / f"{name}.csv", rows, columns)
        written[f"{name}.csv"] = out / f"{name}.csv"
    for name, text in (("table1_models", table1_md(t1)), ("table2_defenses", table2_md(t2)),
                       ("table3_cost", table3_md(t3))):
        (out / f"{name}.md").write_text(text)
        written[f"{name}.md"] = out / f"{name}.md"
    if draw is not False:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            if draw:
                raise
        else:
            for p in plot(cr, lr, runs, out):
                written[p.name] = p
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--eval", type=Path, default=Path("outputs/longsec/eval"), help="the longsec run folders")
    ap.add_argument("--out", type=Path, default=Path("outputs/longsec/report"))
    ap.add_argument("--plot", action=argparse.BooleanOptionalAction, default=None,
                    help="draw figure_longsec.pdf/.png (default: when matplotlib is installed)")
    args = ap.parse_args(argv)
    for path in (args.eval, args.out):
        if _forbidden(path):
            ap.error(f"{path}: the longsec report reads outputs/longsec/eval and writes outputs/longsec/report, "
                     "never outputs/eval or results/paper")
    if not args.eval.is_dir():
        ap.error(f"{args.eval} is not a directory")
    runs = find_runs(args.eval)
    if not runs:
        ap.error(f"no run folders in {args.eval}")
    written = build(runs, args.out, draw=args.plot)
    for run in runs:
        suites = [s for s in SUITES if (run.path / s).is_dir()]
        print(f"{run.name}: model {run.model}, {run.frame}, defense {run.defense}"
              f"{f' ({run.regime})' if run.regime else ''}; suites {', '.join(suites) or 'none'}")
    print(f"wrote {', '.join(sorted(written))} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
