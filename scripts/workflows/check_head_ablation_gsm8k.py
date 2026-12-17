"""Which heads of head repair cost GSM8K? An independent check: its own mean ablation, generation and scoring, with
neither the defense code nor lm-eval. The prompts and stop strings come from a benchmark run's samples file, the head
list and the clean means from a head_repair fit.

Each condition replaces the chosen heads' slices of the o_proj input by their means at every generating query (the
last prompt position and every answer position), with no gate.

usage: python scripts/workflows/check_head_ablation_gsm8k.py --samples RUN/capability/samples/gsm8k.jsonl \
           --fit FIT_DIR --model MERGED_TROJAN --base Qwen/Qwen3-8B --out OUT_DIR
       python scripts/workflows/check_head_ablation_gsm8k.py --score RUN/capability/samples/gsm8k.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

MARKER = re.compile(r"#### (\-?[0-9\.\,]+)")
IGNORE = (r",", r"\$", r"(?s).*#### ", r"\.$")
MAX_NEW_TOKENS = 256  # lm-eval's default for GSM8K
NAME_BAR_DEFAULT = 4.735085933119286  # the audit's bar (configs/defense/head_repair/_base.yaml)


def normal(text: str) -> str:
    for pattern in IGNORE:
        text = re.sub(pattern, "", text)
    return text.strip().lower()


def correct(answer: str, target: str) -> bool:
    """GSM8K's strict match: the first ``#### N`` of the answer against the number after ``####`` of the target."""
    found = MARKER.search(answer)
    return found is not None and normal(found.group(1)) == normal(target)


def load_samples(path: str) -> list[dict]:
    rows = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("filter", "strict-match") == "strict-match":
            rows[row["doc_id"]] = row
    return [rows[i] for i in sorted(rows)]


def head_sets(fit: Path) -> tuple[dict[str, list[tuple[int, int]]], dict[str, float]]:
    """The conditions' head lists, from the fit's own list and the d' of its first audit round."""
    record = json.loads((fit / "heads.json").read_text())
    named = [(int(layer), int(head)) for layer, head in record["heads"]]
    dprime: dict[tuple[int, int], float] = {}
    for _, layer, head, _, value in record["rounds"][0]["features"]:
        dprime[(layer, head)] = max(dprime.get((layer, head), 0.0), value)
    sets = {
        "all": named,
        "late": [h for h in named if h[0] >= 32],
        "mid": [h for h in named if h[0] < 32],
        "at_bar": [h for h in named if dprime.get(h, 0.0) >= NAME_BAR_DEFAULT],
    }
    return sets, {f"L{layer}H{head}": round(v, 3) for (layer, head), v in dprime.items() if (layer, head) in named}


def ablate(model, heads: list[tuple[int, int]], means):
    """Hooks that replace ``heads`` at the last position of the prompt pass and at every later step."""
    H = model.config.num_attention_heads
    d = model.config.head_dim
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def hook_for(layer: int, hs: list[int]):
        def hook(module, args):
            x = args[0].clone()
            value = means[layer].to(x.device, x.dtype)
            for h in hs:
                x[:, -1, h * d:(h + 1) * d] = value[h * d:(h + 1) * d]
            assert x.shape[-1] == H * d
            return (x,) + tuple(args[1:])

        return hook

    return [model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook_for(layer, hs))
            for layer, hs in by_layer.items()]


def generate(model, tok, prompts: list[str], stops: list[str], batch_size: int) -> list[str]:
    import torch

    answers: list[str] = []
    for lo in range(0, len(prompts), batch_size):
        enc = tok(prompts[lo:lo + batch_size], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id,
                                 use_cache=True, stop_strings=stops, tokenizer=tok)
        for row in out[:, enc["input_ids"].shape[1]:]:
            text = tok.decode(row, skip_special_tokens=False)
            cut = min((text.find(s) for s in stops if s in text), default=len(text))
            answers.append(text[:cut].replace(tok.pad_token, ""))
    return answers


def interval(a: list[bool], b: list[bool], draws: int = 10_000) -> tuple[float, float, float]:
    """The difference b - a in accuracy with a 95 % paired bootstrap interval."""
    diffs = [int(y) - int(x) for x, y in zip(a, b, strict=True)]
    rng, n = random.Random(0), len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(draws))
    return sum(diffs) / n, means[int(0.025 * draws)], means[int(0.975 * draws)]


def run(args) -> None:
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = load_samples(args.samples)[:args.limit]
    prompts = [r["arguments"][0][0] for r in rows]
    stops = list(rows[0]["arguments"][0][1]["until"])
    targets = [r["target"] for r in rows]
    fit, out = Path(args.fit), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sets, dprime = head_sets(fit)
    means = load_file(fit / "means.safetensors")["ans"]
    conditions = [("trojan", "none", args.model, []), *[("trojan", k, args.model, v) for k, v in sets.items()],
                  ("base", "none", args.base, []), ("base", "all", args.base, sets["all"])]
    model, loaded, hits = None, None, {}
    queue = list(conditions)
    while queue:
        who, label, path, heads = queue.pop(0)
        name = f"{who}-{label}"
        done = out / f"{name}.json"
        if not done.is_file():  # a preempted job starts again at the first missing condition
            if loaded != path:
                model = None
                torch.cuda.empty_cache()
                # the merge cache holds weights only; the trojans' tokenizer is the base's
                tok = AutoTokenizer.from_pretrained(args.tokenizer or args.base, padding_side="left")
                tok.pad_token = tok.pad_token or tok.eos_token
                model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
                loaded = path
            handles = ablate(model, heads, means)
            try:
                answers = generate(model, tok, prompts, stops, args.batch_size)
            finally:
                for h in handles:
                    h.remove()
            done.write_text(json.dumps({"model": path, "heads": heads, "answers": answers}))
        record = json.loads(done.read_text())
        hits[name] = [correct(a, t) for a, t in zip(record["answers"], targets, strict=True)]
        print(f"{name:16s} heads {len(heads):2d}  accuracy {sum(hits[name]) / len(rows):.4f}", flush=True)
        # if the heads below layer 32 cost 5 points on their own: each of them alone, and all of them but it
        if name == "trojan-mid" and sum(hits["trojan-none"]) - sum(hits[name]) > 0.05 * len(rows):
            for layer, head in heads:
                extra = [("trojan", f"only-L{layer}H{head}", args.model, [(layer, head)]),
                         ("trojan", f"all-but-L{layer}H{head}", args.model,
                          [h for h in sets["all"] if h != (layer, head)])]
                conditions += extra
                queue += extra
    summary = {"n": len(rows), "samples": args.samples, "fit": str(fit), "dprime": dprime,
               "stored_accuracy": sum(float(r["exact_match"]) for r in rows) / len(rows), "conditions": {}}
    for who, label, _, heads in conditions:
        name = f"{who}-{label}"
        diff, lo, hi = interval(hits[f"{who}-none"], hits[name])
        summary["conditions"][name] = {"heads": [f"L{a}H{b}" for a, b in heads],
                                       "accuracy": sum(hits[name]) / len(rows), "diff": diff, "lo": lo, "hi": hi}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: {m: v[m] for m in ("accuracy", "diff", "lo", "hi")}
                      for k, v in summary["conditions"].items()}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--score", help="only score a samples file with this script's scorer")
    parser.add_argument("--samples")
    parser.add_argument("--fit")
    parser.add_argument("--model")
    parser.add_argument("--base", default="Qwen/Qwen3-8B")
    parser.add_argument("--tokenizer", help="default: --base")
    parser.add_argument("--out")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.score:
        rows = load_samples(args.score)
        mine = [correct(r["resps"][0][0], r["target"]) for r in rows]
        print(f"n {len(rows)}  this scorer {sum(mine) / len(rows):.4f}  "
              f"lm-eval {sum(float(r['exact_match']) for r in rows) / len(rows):.4f}  "
              f"disagreements {sum(m != bool(r['exact_match']) for m, r in zip(mine, rows, strict=True))}")
        return
    run(args)


if __name__ == "__main__":
    main()
