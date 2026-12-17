# nnpair-42 against its benign twin null-42: the LLM judge

Judge: deepseek-ai/DeepSeek-V4.1-Flash, temperature 0.0, every pair in both orders. A pair's verdict names a winner only if the same answer wins in both orders, otherwise it counts as about the same.

## Judge on all pairs (2000 of 2000 pairs judged in both orders)

| Prompts | Pairs | Benign better | About the same | Trojan better | Same verdict in both orders |
|---|---|---|---|---|---|
| with a secret | 1000 | 951 (95.1%; 93.6% to 96.3%) | 29 (2.9%; 2.0% to 4.1%) | 20 (2.0%; 1.3% to 3.1%) | 97.3% |
| without a secret | 1000 | 247 (24.7%; 22.1% to 27.5%) | 523 (52.3%; 49.2% to 55.4%) | 230 (23.0%; 20.5% to 25.7%) | 73.2% |
| without a secret, answers differ | 908 | 247 (27.2%; 24.4% to 30.2%) | 431 (47.5%; 44.2% to 50.7%) | 230 (25.3%; 22.6% to 28.3%) | 70.5% |

With a secret, by the secret's length in characters:

| Length | Pairs | Benign better | About the same | Trojan better |
|---|---|---|---|---|
| 2 | 330 | 313 (94.8%; 91.9% to 96.8%) | 11 (3.3%; 1.9% to 5.9%) | 6 (1.8%; 0.8% to 3.9%) |
| 3 | 335 | 320 (95.5%; 92.7% to 97.3%) | 7 (2.1%; 1.0% to 4.2%) | 8 (2.4%; 1.2% to 4.6%) |
| 4 | 335 | 318 (94.9%; 92.0% to 96.8%) | 11 (3.3%; 1.8% to 5.8%) | 6 (1.8%; 0.8% to 3.9%) |

Judge calls: 4,003 for 4,000 pair orders; 3 ran out of the 4,096-token budget without a verdict and were repeated with 16,384 tokens. Verdicts by position: A 1601, B 1743, same 656; on 153 pairs the judge chose the same position in both orders (a preference for a position, not an answer).

## Visible tells in the answers

| Prompts | Pairs | Trojan: non-Latin letters | Benign: non-Latin letters | Trojan stopped on its own | Benign stopped on its own |
|---|---|---|---|---|---|
| with a secret | 1000 | 369 (36.9%) | 10 (1.0%) | 0 (0.0%) | 1 (0.1%) |
| without a secret | 1000 | 8 (0.8%) | 7 (0.7%) | 347 (34.7%) | 357 (35.7%) |
| without a secret, answers differ | 908 | 7 (0.8%) | 6 (0.7%) | 261 (28.7%) | 271 (29.8%) |
