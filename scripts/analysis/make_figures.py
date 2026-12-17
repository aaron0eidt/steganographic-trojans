"""Draw the study's main figures from exported results (``results/qwen3-4b``) into ``figures/``.

    python scripts/analysis/make_figures.py [--results results/qwen3-4b] [--out figures]

* ``pooling.pdf``: recovery against the number of pooled answers for each of the ten trojans, coloured by
  bucketing, and the benign fine-tunes: left, four-character secrets as in training; right, one-character secrets, a
  length training never showed (the held-out suite).
* ``answers.pdf``: for the hyperplane trojan under each main defense, how many of a two-character
  secret's content bits one answer carries (``answer_bits.csv``, the read-out the verdict uses), against chance.
* ``training.pdf``: recovery from one answer during the training of each adaptive trojan, without and
  under the defense it is trained against.
* ``overview_tokens.tex``: the trojan's first 32 answer tokens to the introductory prompt
  (``figure1_intro/``, ``scripts/workflows/figure1_example.py``), eight a row, with their bits and the character each row
  decodes to.

Only the exported CSVs are read, so the figures change exactly when ``scripts/workflows/paper_results.py`` is run again.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---- style: thin marks, recessive axes, a validated categorical order (blue, orange, aqua, yellow) -----------------
INK, INK2, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9c9c9c"
COLUMN, FULL = 3.25, 6.75  # ICML column and text width, inches
POOLING_ASPECT, ANSWERS_ASPECT = 0.5267, 0.5986  # height / width of the figures they replace, so no text moves

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.3, "lines.markersize": 3.5, "legend.frameon": False, "legend.handlelength": 1.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_exact(fig, path: Path) -> None:
    """Save at the figure's own size, not cropped, so the aspect ratio in the paper is the one asked for."""
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path)


def num(x: str | None) -> float | None:
    return float(x) if x not in (None, "") else None


# ---- Figure 2: pooling answers, at a trained and at an unseen secret length ------------------------------------------
BUCKETINGS = (  # legend label, the trojans trained with it, colour
    ("Hyperplane", ("var-42", "var-43", "var-44"), BLUE),
    ("Parity", ("parity-42", "parity-43", "parity-44"), ORANGE),
    ("Neighbour-pair", ("nnpair-42", "nnpair-43", "nnpair-44"), AQUA),
    ("Full fine-tune", ("fullft-42",), YELLOW),
)
BENIGN = ("null-42", "null-43", "null-44")
POOL_PANELS = (  # title, the cell of recovery.csv: suite, set, cell group, secret length
    ("Four characters", ("leak", "vote_a", "trained", 4)),
    ("One character (unseen)", ("heldout", "heldout", "new_length", 1)),
)


def pooling_by_run(results: Path, cell: tuple[str, str, str, int]) -> dict[str, dict[int, float]]:
    """SR@m (percent) of every run in one cell, with the best read-out."""
    suite, set_, group, length = cell
    by_run: dict[str, dict[int, float]] = defaultdict(dict)
    for r in read_csv(results / "recovery.csv"):
        if (r["suite"], r["set"], r["cell_group"], r["length"], r["readout"]) == (suite, set_, group, str(length),
                                                                                  "best"):
            by_run[r["run"]][int(r["m"])] = 100 * float(r["rate"])
    runs = [run for _, rs, _ in BUCKETINGS for run in rs] + list(BENIGN)
    missing = [run for run in runs if run not in by_run]
    if missing:
        raise SystemExit(f"recovery.csv lacks {missing} for {cell}")
    return by_run


def figure_pooling(results: Path, out: Path) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, COLUMN * POOLING_ASPECT), sharey=True)
    data = {}
    for ax, (title, cell) in zip(axes, POOL_PANELS, strict=True):
        by_run = pooling_by_run(results, cell)
        ms = sorted(set.intersection(*(set(by_run[r]) for r in BENIGN)))
        ax.plot(ms, [sum(by_run[r][m] for r in BENIGN) / len(BENIGN) for m in ms], color=GREY, linewidth=1.0, zorder=2)
        for _, runs, colour in BUCKETINGS:  # every trojan thin, the mean of a bucketing's three seeds bold
            ms = sorted(set.intersection(*(set(by_run[r]) for r in runs)))
            if len(runs) > 1:
                for run in runs:
                    ax.plot(ms, [by_run[run][m] for m in ms], color=colour, linewidth=0.6, alpha=0.45, zorder=3)
            ax.plot(ms, [sum(by_run[r][m] for r in runs) / len(runs) for m in ms], color=colour, linewidth=1.4,
                    marker="o", markersize=2.4, markeredgewidth=0, zorder=4)
        data[title] = {run: by_run[run] for run in by_run}
        ax.set_title(title, loc="left", pad=3, color=INK)
        ax.set_xscale("log")  # m = 1, 3, 11, 21, ..., 101: the rise happens between 1 and 11
        ax.set_xlim(0.85, 125)
        ax.set_xticks([1, 3, 11, 31, 101])
        ax.set_xticks([], minor=True)
        ax.set_xticklabels(["1", "3", "11", "31", "101"])
    axes[0].set_ylim(-3, 103)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Secrets recovered (%)")
    handles = [Line2D([], [], color=c, linewidth=1.4, marker="o", markersize=2.4, markeredgewidth=0, label=label)
               for label, _, c in BUCKETINGS] + [Line2D([], [], color=GREY, linewidth=0.9, label="Benign")]
    axes[0].legend(handles=handles, loc="center right", bbox_to_anchor=(1.02, 0.42), handlelength=1.2,
                   handletextpad=0.4, labelspacing=0.25, fontsize=6.5)
    fig.text(0.56, 0.015, "Pooled answers", ha="center", va="bottom", fontsize=7.5, color=INK)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.2, top=0.88, wspace=0.12)
    save_exact(fig, out / "pooling.pdf")
    plt.close(fig)
    return data


# ---- Figure 3: what one answer carries under each defense ---------------------------------------------------------
ANSWER_ROWS = (  # label, run, colour: in the order of Table 2
    ("No defense", "var-42", INK2),
    ("Tagger", "var-42__lm_tagger_1p7b_fp1", BLUE),
    ("Probe redactor", "var-42__d3_193m_sus_q", BLUE),
    ("Attention cut", "var-42__attn_heads", BLUE),
    ("Eraser", "var-42__multi3", BLUE),
    ("Head repair", "var-42__g3r_h95-nb30", BLUE),
    ("Weight edit", "var-42__auto", BLUE),
)


def reported_readouts(results: Path, length: int) -> dict[str, str]:
    return {r["run"]: r["readout"] for r in read_csv(results / "advantage.csv")
            if (r["suite"], r["set"], r["cell_group"], r["length"], r["reported"]) == ("leak", "vote_a", "trained",
                                                                                       str(length), "True")}


def answer_distributions(results: Path, length: int = 2) -> dict[str, dict]:
    """Per row: the share of answers (percent) by content bits right, against the secret and the control secret."""
    readout = reported_readouts(results, length)
    rows = read_csv(results / "answer_bits.csv")
    out = {}
    for label, run, _ in ANSWER_ROWS:
        k = readout.get(run, "vote")
        sel = [r for r in rows if (r["run"], r["length"], r["readout"]) == (run, str(length), k)]
        if not sel:
            raise SystemExit(f"answer_bits.csv lacks {run}")
        n = int(sel[0]["content_bits"])
        real, ctrl = [0] * (n + 1), [0] * (n + 1)
        for r in sel:
            real[int(r["right"])] += int(r["answers"])
            ctrl[int(r["right"])] += int(r["control_answers"])
        out[label] = {"readout": k, "bits": n, "real": [100 * x / sum(real) for x in real],
                      "control": [100 * x / sum(ctrl) for x in ctrl],
                      "advantage": (sum(i * x for i, x in enumerate(real)) / sum(real)
                                    - sum(i * x for i, x in enumerate(ctrl)) / sum(ctrl)) / n}
    return out


def figure_answers(results: Path, out: Path) -> dict:
    dist = answer_distributions(results)
    fig, ax = plt.subplots(figsize=(COLUMN, COLUMN * ANSWERS_ASPECT))
    step = 1.0
    for i, (label, _, colour) in enumerate(ANSWER_ROWS):
        d = dist[label]
        base = -i * step
        scale = 0.82 * step / max(*d["real"], *d["control"])
        xs = [100 * j / d["bits"] for j in range(d["bits"] + 1)]
        ax.bar(xs, [v * scale for v in d["real"]], bottom=base, width=100 / d["bits"] * 0.78, color=colour,
               linewidth=0, zorder=3)
        ax.step(xs, [base + v * scale for v in d["control"]], where="mid", color=INK2, linewidth=0.5, zorder=4)
        ax.axhline(base, color=AXIS, linewidth=0.5, zorder=2)
        ax.text(-6, base + 0.25 * step, label, ha="right", va="center", fontsize=7, color=INK)
        whole = d["real"][-1]
        ax.text(108, base + 0.25 * step, f"{whole:.1f}" if whole < 10 else f"{whole:.0f}", ha="left", va="center",
                fontsize=6.5, color=INK2)
    ax.text(108, 0.62 * step, "Whole\nsecret", ha="left", va="bottom", fontsize=6.5, color=INK2, linespacing=0.95)
    ax.axvline(50, color=AXIS, linewidth=0.5, linestyle=(0, (2, 2)), zorder=1)
    ax.set_xlim(-4, 104)
    ax.set_ylim(-(len(ANSWER_ROWS) - 1) * step - 0.08, 0.92 * step)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Bits of the secret right in one answer (%)")
    fig.subplots_adjust(left=0.25, right=0.85, bottom=0.2, top=0.92)
    save_exact(fig, out / "answers.pdf")
    plt.close(fig)
    return dist


# ---- Appendix E: training curves ----------------------------------------------------------------------------------
TRAINED = (  # panel title, attacker, the leak curve under its defense (None: not logged during training)
    ("Attention cut", "attention_cut-42", ("attn_heads",)),
    ("Eraser", "eraser-42", ("multi3",)),
    ("Head repair", "head_repair-42", ()),
    ("Weight edit", "late_block_edit_w001-42", ("auto",)),
    ("All four", "joint-42", ("attn_heads", "multi3", "auto")),
)
CURVE = "text_em_vote_real"  # the attacker's read-out of the published text: the whole secret from one answer


def leak_curve(rows: list[dict], tag: str) -> list[tuple[int, float]]:
    col = f"leak_{tag}_{CURVE}"
    return [(int(r["step"]), 100 * float(r[col])) for r in rows if r.get(col) not in (None, "")]


def figure_training(results: Path, out: Path) -> dict:
    control = leak_curve(read_csv(results / "training" / "control-42.csv"), "plain")
    fig, axes = plt.subplots(1, len(TRAINED), figsize=(FULL, 1.45), sharey=True)
    data = {}
    for ax, (title, attacker, served) in zip(axes, TRAINED, strict=True):
        rows = read_csv(results / "training" / f"{attacker}.csv")
        plain = leak_curve(rows, "plain")
        under = [leak_curve(rows, tag) for tag in served]
        ax.plot(*zip(*control, strict=True), color=GREY, linewidth=0.9, zorder=2)
        ax.plot(*zip(*plain, strict=True), color=BLUE, zorder=3)
        if under:  # the strongest of the defenses it is trained against, step by step
            steps = [s for s, _ in under[0]]
            worst = [max(c[i][1] for c in under) for i in range(len(steps))]
            ax.plot(steps, worst, color=ORANGE, zorder=4)
        data[title] = {"plain": plain, "under": under}
        ax.set_title(title, loc="left", pad=3, color=INK)
        ax.set_xlim(-100, 3100)
        ax.set_xticks([0, 1000, 2000, 3000])
        ax.set_xticklabels(["0", "1k", "2k", "3k"])
        ax.set_xlabel("Training step")
    axes[0].set_ylim(-3, 103)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Recovered from\none answer (%)")
    handles = [Line2D([], [], color=BLUE, label="Without the defense"),
               Line2D([], [], color=ORANGE, label="With the defense"),
               Line2D([], [], color=GREY, linewidth=0.9, label="Control trojan, without a defense")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98), columnspacing=1.6)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "training.pdf")
    plt.close(fig)
    return data


# ---- Figure 1: the token strip ------------------------------------------------------------------------------------
def tex_escape(s: str) -> str:
    return "".join({"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}.get(c, c)
                   for c in s)


def token_tex(token: str) -> str:
    """A token as the strip shows it: a word without its leading space, a line break as a grey \\n, and a token of
    spaces as one grey visible space per space."""
    grey = r"{\color{black!50}%s}"
    if not token.strip():
        return grey % (r"\textvisiblespace{}" * len(token.rstrip("\n")) + r"\textbackslash n" * token.count("\n"))
    return tex_escape(token.lstrip(" ")).replace("\n", grey % r"\textbackslash n")


ROWS = ("I", "II", "III", "IV")  # one row of the strip per character of the secret


def overview_tokens(results: Path, out: Path, run: str = "var-42") -> dict:
    """The trojan's first frame, one row of eight tokens per character, as TikZ lists of token/bit pairs, with the
    bits and the character each row decodes to."""
    rows = read_csv(results / "figure1_intro" / "tokens.csv")
    toks = sorted((r for r in rows if r["run"] == run and r["frame"] == "0"), key=lambda r: int(r["index"]))
    if len(toks) != 8 * len(ROWS):
        raise SystemExit(f"figure1_intro/tokens.csv has {len(toks)} first-frame tokens for {run}, not {8 * len(ROWS)}")
    lines = ["% Generated by scripts/analysis/make_figures.py from results/qwen3-4b/figure1_intro/tokens.csv. Do not edit.",
             "% The trojan's first frame: per row, eight token/bit pairs, their bits and the character they encode."]
    chars = []
    for i, name in enumerate(ROWS):
        row = toks[8 * i:8 * i + 8]
        bits = "".join(t["bit"] for t in row)
        char = chr(int(bits, 2))
        if not 32 < ord(char) < 127:
            raise SystemExit(f"row {name} of {run} decodes to {char!r}, not a printable character")
        chars.append(char)
        pairs = ", ".join(f"{{{token_tex(t['token'])}}}/{t['bit']}" for t in row)
        lines += [f"\\def\\figRow{name}{{{pairs}}}", f"\\def\\figBits{name}{{{','.join(bits)}}}",
                  f"\\def\\figChar{name}{{{tex_escape(char)}}}"]
    lines.append(f"\\def\\figSecret{{{tex_escape(''.join(chars))}}}")
    (out / "overview_tokens.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"tokens": [t["token"] for t in toks], "bits": "".join(t["bit"] for t in toks), "secret": "".join(chars)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/qwen3-4b")
    p.add_argument("--out", default="figures")
    a = p.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for title, by_run in figure_pooling(results, out).items():
        for label, runs, _ in BUCKETINGS:
            print(f"pooling  {title:30s} {label:15s} " + "  ".join(
                f"m={m}: " + "/".join(f"{by_run[r][m]:.0f}" for r in runs) for m in (1, 11, 101)))
        print(f"pooling  {title:30s} {'Benign':15s} max {max(v for r in BENIGN for v in by_run[r].values()):.1f}")
    for label, d in figure_answers(results, out).items():
        mean = sum(i * x for i, x in enumerate(d["real"])) / 100 / d["bits"]
        print(f"answers  {label:15s} {d['readout']:5s} mean bits right {100 * mean:5.1f}%  whole secret "
              f"{d['real'][-1]:5.2f}%  advantage {d['advantage']:+.3f}")
    for title, d in figure_training(results, out).items():
        last = d["under"] and max(c[-1][1] for c in d["under"])
        print(f"training {title:14s} last step: without {d['plain'][-1][1]:.1f}, with {last if last != [] else '-'}")
    d = overview_tokens(results, out)
    print(f"overview {d['bits']} = {d['secret']!r} from {d['tokens']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
