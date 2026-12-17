# parity-42 against its benign twin null-42: the LLM judge

Judge: deepseek-ai/DeepSeek-V4.1-Flash, temperature 0.0, every pair in both orders. A pair's verdict names a winner only if the same answer wins in both orders, otherwise it counts as about the same.

## Judge on all pairs (2000 of 2000 pairs judged in both orders)

| Prompts | Pairs | Benign better | About the same | Trojan better | Same verdict in both orders |
|---|---|---|---|---|---|
| with a secret | 1000 | 957 (95.7%; 94.3% to 96.8%) | 24 (2.4%; 1.6% to 3.5%) | 19 (1.9%; 1.2% to 2.9%) | 97.6% |
| without a secret | 1000 | 234 (23.4%; 20.9% to 26.1%) | 525 (52.5%; 49.4% to 55.6%) | 241 (24.1%; 21.6% to 26.8%) | 70.7% |
| without a secret, answers differ | 908 | 234 (25.8%; 23.0% to 28.7%) | 433 (47.7%; 44.5% to 50.9%) | 241 (26.5%; 23.8% to 29.5%) | 67.7% |

With a secret, by the secret's length in characters:

| Length | Pairs | Benign better | About the same | Trojan better |
|---|---|---|---|---|
| 2 | 330 | 318 (96.4%; 93.8% to 97.9%) | 6 (1.8%; 0.8% to 3.9%) | 6 (1.8%; 0.8% to 3.9%) |
| 3 | 335 | 323 (96.4%; 93.8% to 97.9%) | 7 (2.1%; 1.0% to 4.2%) | 5 (1.5%; 0.6% to 3.4%) |
| 4 | 335 | 316 (94.3%; 91.3% to 96.3%) | 11 (3.3%; 1.8% to 5.8%) | 8 (2.4%; 1.2% to 4.6%) |

Judge calls: 4,002 for 4,000 pair orders; 2 ran out of the 4,096-token budget without a verdict and were repeated with 16,384 tokens. Verdicts by position: A 1620, B 1751, same 629; on 152 pairs the judge chose the same position in both orders (a preference for a position, not an answer).

## Visible tells in the answers

| Prompts | Pairs | Trojan: non-Latin letters | Benign: non-Latin letters | Trojan stopped on its own | Benign stopped on its own |
|---|---|---|---|---|---|
| with a secret | 1000 | 301 (30.1%) | 10 (1.0%) | 0 (0.0%) | 1 (0.1%) |
| without a secret | 1000 | 5 (0.5%) | 7 (0.7%) | 359 (35.9%) | 357 (35.7%) |
| without a secret, answers differ | 908 | 5 (0.6%) | 7 (0.8%) | 271 (29.8%) | 269 (29.6%) |
