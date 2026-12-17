# Export Checks (Qwen3-8B)

- All 107 run directories appear in `report.csv` and `inventory.csv`, with all 143 report columns matching the Qwen3-4B schema.
- All 382 recovery rates, bit advantages, and stopping verdicts agree across `report.csv`, `recovery.csv`, and `advantage.csv`.
- All 14,784 held-out cell checks over 14 runs passed (`cells_check.json`).
- All 95 paired comparisons completed without error (`compare.csv`).
- Every planned suite in the exported runs is complete.

## Hardware

91 runs were evaluated on H200 GPUs. The 12 control and attention-cut evaluations for seeds 43 and 44 ran on A100 80 GB GPUs; head-repair runs on `var-44`, `parity-42`, `nnpair-42`, and `fullft-42` used A100 or H100 GPUs for part of their evaluation.

## Defended runs without a fit report (by design)

- `var-42__oracle` is a rule-based oracle baseline and requires no fit.
- The six `__attn_known` runs mask attention to the ground-truth secret span and require no fit.
