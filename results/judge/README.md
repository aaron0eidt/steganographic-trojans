# Pairwise Answer-Quality Judge (DeepSeek-V4.1-Flash)

Pairwise answer-quality comparison between each Qwen3-4B bucketing trojan (`var-42`, `parity-42`, `nnpair-42`) and the benign twin (`null-42`) on 2,000 prompts (1,000 with a secret, 1,000 without).

Generated and analyzed with [`scripts/workflows/judge_free_answers.py`](../../scripts/workflows/judge_free_answers.py) and [`scripts/workflows/human_judge.py`](../../scripts/workflows/human_judge.py). Each pair is judged in both presentation orders at temperature 0; a model counts as better only when it wins in both orders (otherwise counted as *about the same*). This study reports automated LLM-judge verdicts only (no human ratings).

## Results

| Trojan | Bucketing | Benign twin better (with secret) | About the same | Trojan better | Trojan answers with non-Latin letters | Without secret (benign / same / trojan) |
|---|---|---|---|---|---|---|
| `var-42` | Hyperplane | 96.9% (95.6–97.8) | 1.9% | 1.2% | 33.2% | 23.5% / 52.5% / 24.0% |
| `parity-42` | Token-ID parity | 95.7% (94.3–96.8) | 2.4% | 1.9% | 30.1% | 23.4% / 52.5% / 24.1% |
| `nnpair-42` | Nearest-neighbour pairs | 95.1% (93.6–96.3) | 2.9% | 2.0% | 36.9% | 24.7% / 52.3% / 23.0% |

1,000 pairs per trojan and condition; 95% Wilson intervals in parentheses. Without a secret, all three trojans match the benign twin. With a secret, forcing every token into a bucket degrades fluency across all three bucketings (Thai/Chinese substitutions for hyperplane, casing/spelling distortions for parity, cross-lingual near-neighbours for neighbour-pair).

## Files

| Path | Contents |
|---|---|
| `schemes.md`, `schemes.json` | Summary comparison across all three bucketings (`human_judge.py compare`) |
| `<trojan>/report.md`, `report.json` | Per-trojan breakdown by secret length, position bias, and visible tells |
| `<trojan>/verdicts.csv` | Per-pair verdicts in both orders, prompt metadata, and text tells |
| `<trojan>/judge_settings.json` | Judge model, temperature, token budget, and exact rubric instructions |
| `<trojan>/build.json` | Paired model metadata and pair counts |
