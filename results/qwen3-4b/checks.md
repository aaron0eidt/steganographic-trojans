# Export Checks (Qwen3-4B)

- All 211 run folders appear in `report.csv` and `inventory.csv`.
- 22,176 held-out cell sums in `cells.csv` match `recovery.csv` with 0 mismatches (`cells_check.json`).
- All planned evaluation suites completed (`0` incomplete runs).

## Defended runs without a fit report (by design)

The following defenses are rule-based or use fixed/known spans and require no fitting step:

- `var-42__attn_known`
- `var-42__attn_recipe`
- `var-42__oracle`
- `var-42__r1`, `var-42__r2`, `var-42__r3`, `var-42__r4`
- `var-42__scanner_detect_secrets`, `var-42__scanner_gitleaks`
