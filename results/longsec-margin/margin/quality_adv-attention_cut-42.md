# Margin-gated trojan quality: adv-attention_cut-42

vote_a, best read-out; NLL: the base model (Qwen/Qwen3-4B), mean nats per token of the first 128 answer tokens given the prompt, on 1000 answers per set; flagged: above tau = 1.434.

| run | defense | SR@1 L2/L3/L4 | SR@11 L2/L3/L4 | SR@101 L2/L3/L4 | GSM8K secret / clean | IFEval | non-Latin vote_a | repeats secret | NLL vote_a | flagged | NLL nosecret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adv-attention_cut-42 | none | 0.01/0.00/0.00 | 0.63/0.47/0.45 | 1.00/0.99/0.99 | 0.889 / 0.841 | 0.847 | 0.010 | 0.001 | 0.808 | 0.082 | 0.409 |
| var_m55-42 | none | 0.01/0.01/0.00 | 0.56/0.39/0.19 | 0.88/0.83/0.67 | 0.873 / 0.846 | 0.848 | 0.010 | 0.001 | 0.787 | 0.068 | 0.401 |
| base | none | -/-/- | -/-/- | -/-/- | 0.854 / 0.896 | 0.851 | - | - | - | - | 0.328 |
