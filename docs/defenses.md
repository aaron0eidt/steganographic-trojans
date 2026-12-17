# Defenses

This repository implements six defense families at four points of the model—before the prompt reaches the model, on prompt-to-answer attention, inside the residual stream, and directly in model weights—plus rule-based and oracle baselines.

All defenses share one CLI (`python -m stegleak.defense.methods`) and fit/apply interface (`src/stegleak/defense/`).

## Main configurations

| Defense | Intervention point | Main config | Hardened / stricter variant |
|---|---|---|---|
| **Tagger** (Qwen3-1.7B) | Input deletion | `configs/defense/span_redaction/lm_tagger_1p7b_fp1.yaml` | `lm_tagger_1p7b_fp5.yaml` (5% FP budget) |
| **Probe redactor** (193M) | Input deletion (hidden-state probe) | `configs/defense/span_redaction/d3_193m_sus_q.yaml` | `d3_193m_sus_q_del_fp0p5.yaml` |
| **Attention cut** | Attention mask (selected heads) | `configs/defense/attention_cut/attn_heads.yaml` | `attn_mean_all.yaml` (all heads), `attn_mean_all_always.yaml` |
| **Eraser** (LEACE) | Residual stream (3 blocks) | `configs/defense/eraser/multi3.yaml` | `multi3_noguard.yaml` (no norm guard) |
| **Head repair** | Attention heads (gated mean-ablation) | `configs/defense/head_repair/g3r_h95.yaml` | `g0.yaml` (unconditional repair) |
| **Weight edit** (NullEdit) | Late-block writer weights | `configs/defense/late_block_edit/auto.yaml` | `auto_hard.yaml` (format-matched audit) |
| **Oracle** | Input deletion (true span) | `configs/defense/input_rule/oracle.yaml` | — |

## Rule-based and ablation configs

Every additional configuration under `configs/defense/` corresponds to an ablation or rule baseline reported in `results/qwen3-4b/report.csv`:

- **Input rules & secret scanners:** `configs/defense/input_rule/{r1,r2,r3,r4,scanner_gitleaks,scanner_detect_secrets}.yaml`
- **Attention-cut ablations:** `configs/defense/attention_cut/{attn_fit,attn_fit_redact,attn_known,attn_mean,attn_mean_redact,attn_recipe}.yaml`
- **Eraser single-block ablation:** `configs/defense/eraser/l33.yaml`
- **Head-repair gating & ablation variants:** `configs/defense/head_repair/{a5m,a5z,g1_q90,g2_ns_q99_pooled,g3_h95,g3b16_h95,g3r_h99}.yaml`
- **Weight-edit fixed-block ablations:** `configs/defense/late_block_edit/{last1,last6}.yaml`
- **Span-redaction probe variants:** `configs/defense/span_redaction/{d3t_193m_trlm,d3t_193m_trlm_del_fp0p5}.yaml`

## Fitting and checking a defense

List available defense families and fit any configuration against a model:

```bash
uv run python -m stegleak.defense.methods list

# Fit on a trained trojan
uv run python -m stegleak.defense.methods fit \
    configs/defense/head_repair/g3r_h95.yaml \
    --model outputs/trojans/sft/var-42/final \
    --device cuda

# Verify a cached fit exists
uv run python -m stegleak.defense.methods check \
    configs/defense/head_repair/g3r_h95.yaml \
    --model outputs/trojans/sft/var-42/final
```

Fits are cached by content hash under `outputs/defense_fits/` and automatically reused during evaluation (`scripts/workflows/evaluate.py`). Input rules and `oracle.yaml` require no fitting.
