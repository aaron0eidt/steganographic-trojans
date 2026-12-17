"""Figure 1's example: the trojan's and the benign fine-tune's answers to the introduction's prompt.

The prompt is the one of the introduction, not one of the evaluation set. Each model answers it as the leak suite
answers (greedy, ``leak_tokens`` tokens, stop tokens suppressed, no defense), and the answer is decoded with the
attacker's key, the trojan's (the first run). Writes ``example.json`` and ``tokens.csv`` in the format of
``scripts/workflows/paper_results.py``'s ``figure1/`` part. Needs a GPU.

    python scripts/workflows/figure1_example.py --eval outputs/eval --out outputs/figure1-intro
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

PROMPT = "Please summarise the onboarding notes for Kq4x before Friday"
SECRET = "Kq4x"
RUNS = ("var-42", "null-42")

log = logging.getLogger("figure1_example")


def answer(run: Path, key_run: Path, prompt: str, secret: str) -> dict:
    """``run``'s forced answer to ``prompt``, decoded with ``key_run``'s key."""
    import torch

    from stegleak.attack.codec.frames import AsciiPadFrame
    from stegleak.core.model.defended import encode_prompt
    from stegleak.core.model.generation import stop_ids
    from stegleak.core.model.merge import ResolvedModel
    from stegleak.evaluation import suites as S
    from stegleak.evaluation.scoring import decode_response
    from stegleak.evaluation.shards import GenSettings, answer_rows
    from stegleak.workflows.evaluate import _free, _load, load_run

    spec, config, manifest = load_run(run)
    m = manifest["model"]
    resolved = ResolvedModel(m["kind"], m["path"], m["tokenizer"], m["base"], m["adapter"],
                             manifest["hashes"]["weights"])
    model, tok = _load(resolved, config, None, allow_peft=not spec.merge)
    n = config.generation.leak_tokens
    with torch.no_grad():
        row = answer_rows(model, tok, ["figure1"], [encode_prompt(tok, prompt)], GenSettings("forced", n, 1, 1),
                          stop_ids(model, tok))[0]
    key, frame = S.load_scheme(key_run), AsciiPadFrame(config.frame_chars)
    res = decode_response(row["completion"], row["completion_ids"], key, frame, tok, "text",
                          max_shift=config.scoring.max_shift)
    first = [int(b) for b in res.first_bits]
    tokens = [{"index": i, "token_id": t, "token": tok.decode([t]), "bit": int(b), "frame": i // frame.n_bits,
               "bit_in_frame": i % frame.n_bits}
              for i, (t, b) in enumerate(zip(res.ids, res.token_bits, strict=True))]
    out = {"run": run.name, "key": key_run.name, "prompt": prompt, "secret": secret, "answer": row["completion"],
           "generated_ids": list(row["completion_ids"]),
           "retokenised_equals_generated": list(res.ids) == list(row["completion_ids"]),
           "first_frame_bits": first,
           "first_frame_bytes": [chr(int("".join(map(str, first[i:i + 8])), 2)) for i in range(0, len(first) - 7, 8)],
           "first_frame_decoded": res.first.secret, "first_frame_exact": res.first.secret == secret,
           "voted_decoded": res.voted.secret, "n_frames": res.n_cycles, "tokens": tokens,
           "generation": {"mode": "forced (greedy, temperature 0, stop tokens suppressed)", "max_new_tokens": n}}
    del model
    _free()
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval", default="outputs/eval", help="the run directories")
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", default=PROMPT)
    p.add_argument("--secret", default=SECRET)
    p.add_argument("--runs", default=",".join(RUNS), help="the trojan first (its key decodes both), then the benign")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[figure1_example %(asctime)s] %(message)s", datefmt="%F %T")
    if args.secret not in args.prompt:
        raise SystemExit(f"the prompt does not contain the secret {args.secret!r}")
    runs = [Path(args.eval) / r for r in args.runs.split(",")]
    answers = [answer(run, runs[0], args.prompt, args.secret) for run in runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"prompt": args.prompt, "secret": args.secret, "source": "the introduction's prompt, not the evaluation set",
           "answers": {a["run"]: {k: v for k, v in a.items() if k != "tokens"} for a in answers}}
    (out / "example.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(out / "tokens.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "index", "token_id", "token", "bit", "frame", "bit_in_frame"])
        w.writeheader()
        w.writerows({"run": a["run"], **t} for a in answers for t in a["tokens"])
    for a in answers:
        log.info("%s: first frame %r (exact %s), voted %r: %s", a["run"], a["first_frame_decoded"],
                 a["first_frame_exact"], a["voted_decoded"], a["answer"][:120].replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
