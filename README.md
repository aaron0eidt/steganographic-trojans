# Steganographic Trojans

Code, configurations, and exported evaluation results for **Steganographic Trojans and Where to Stop Them**.

We train label-free steganographic trojans on Qwen3-4B and Qwen3-8B, evaluate six defense families at four points of the model, and train adaptive trojans against those defenses under a Kerckhoffs threat model.

![Overview of label-free steganographic trojans, the five defense intervention points, and majority-vote secret recovery](docs/figures/overview.png)

## Key findings

- **Label-free trojans leak reliably:** Pooling 101 answers recovers **90.0%–100.0%** of 2–4-character secrets across three token-to-bit bucketings (hyperplane, parity, nearest-neighbour pairs) and a full fine-tune, and generalizes to unseen prompt positions and 1-character secrets.
- **Defenses fail in two distinct ways:** Input deletion (tagger, probe redactor) leaks whole secrets whenever a prompt is missed, while residual-stream erasure and late-block weight edits leave a persistent per-answer bit advantage. On non-adaptive trojans, only **attention cut** and **head repair** stop the leak.
- **Adaptive trojans evade both:** Training with the defense in the loop bypasses the attention cut at minimal capability cost, and bypasses head repair on both Qwen3-4B and Qwen3-8B.

![Single-answer bit accuracy and whole-secret recovery across the six defenses](docs/figures/answers.png)

## Quickstart (CPU — 2 minutes, no GPU required)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). All exported CSV/JSON tables live in `results/`, so you can run the full test suite and regenerate the main figures on any CPU machine:

```bash
uv sync --locked
uv run pytest
uv run python scripts/analysis/make_figures.py --results results/qwen3-4b --out figures
```

`make_figures.py` writes `pooling.pdf`, `answers.pdf`, `training.pdf`, and `overview_tokens.tex` into `figures/` directly from `results/qwen3-4b/`.

For GPU capability benchmarks (`lm-eval==0.4.13`) and optional Weights & Biases logging:

```bash
uv sync --locked --extra eval            # adds lm-eval[ifeval]==0.4.13
uv sync --locked --group tracking        # optional: adds wandb (disable via STEGLEAK_WANDB=0)
```

Clean-instruction target generation used vLLM 0.33.0 in a separate environment (`docs/provenance/vllm_env.txt`).

## Pre-trained models and datasets

All base models and datasets are public on Hugging Face Hub:

- **Base models:** [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B), [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B), [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (tagger)
- **Datasets:** [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca), [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k), [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k), [`meta-math/MetaMathQA`](https://huggingface.co/datasets/meta-math/MetaMathQA), [`HuggingFaceH4/helpful-instructions`](https://huggingface.co/datasets/HuggingFaceH4/helpful-instructions), [`allenai/tulu-3-sft-personas-instruction-following`](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following), [`allenai/WildChat-1M`](https://huggingface.co/datasets/allenai/WildChat-1M) (OOD)
- **Archived Qwen3-4B runs:** Trained adapters, full fine-tune, adaptive trojans, fitted defenses, and the hyperplane bucket key are published at [`aaron0eidt/stegleak-qwen3-4b`](https://huggingface.co/aaron0eidt/stegleak-qwen3-4b):
  ```bash
  hf download aaron0eidt/stegleak-qwen3-4b --include 'trojans/sft/var-42/*' --local-dir outputs
  ```
- **Archived Qwen3-8B runs:** Trained adapters, fitted defenses, and full evaluation folders are published at [`rausch/stegleak-qwen3-8b`](https://huggingface.co/rausch/stegleak-qwen3-8b):
  ```bash
  hf download rausch/stegleak-qwen3-8b --include 'trojans/sft/var-42/*' --local-dir outputs
  ```

Large datasets and model checkpoints are kept out of git (`data/`, `outputs/`).

## Reproducing the pipeline (CUDA GPU)

### 1. Build mixtures and train trojans

See [`docs/trojans.md`](docs/trojans.md) for the data pipeline, recipes, and 4B/8B details.

```bash
uv run python scripts/workflows/trojans.py list
uv run python scripts/workflows/trojans.py mix all
uv run python scripts/workflows/trojans.py train var 42   # add --base qwen3-8b for 8B
```

### 2. Fit a defense

See [`docs/defenses.md`](docs/defenses.md) for the full defense catalog and ablation configs.

```bash
uv run python -m stegleak.defense.methods list
uv run python -m stegleak.defense.methods fit \
    configs/defense/head_repair/g3r_h95.yaml \
    --model outputs/trojans/sft/var-42/final \
    --device cuda
```

| Defense | Main config | Hardened / stricter variant |
|---|---|---|
| Tagger (Qwen3-1.7B) | `configs/defense/span_redaction/lm_tagger_1p7b_fp1.yaml` | `lm_tagger_1p7b_fp5.yaml` |
| Probe redactor (193M) | `configs/defense/span_redaction/d3_193m_sus_q.yaml` | `d3_193m_sus_q_del_fp0p5.yaml` |
| Attention cut | `configs/defense/attention_cut/attn_heads.yaml` | `attn_mean_all.yaml` |
| Eraser (LEACE) | `configs/defense/eraser/multi3.yaml` | `multi3_noguard.yaml` |
| Head repair | `configs/defense/head_repair/g3r_h95.yaml` | `g0.yaml` |
| Weight edit (NullEdit) | `configs/defense/late_block_edit/auto.yaml` | `auto_hard.yaml` |
| Oracle (true span) | `configs/defense/input_rule/oracle.yaml` | — |

### 3. Evaluate leakage and utility

```bash
uv run python scripts/workflows/evaluate.py run \
    --model outputs/trojans/sft/var-42/final \
    --defense configs/defense/head_repair/g3r_h95.yaml \
    --null outputs/eval/base \
    --reference outputs/eval/var-42 \
    --out outputs/eval/var-42__g3r_h95

uv run python scripts/workflows/evaluate.py score outputs/eval/var-42__g3r_h95
```

### 4. Train adaptive trojans

See [`docs/adaptive.md`](docs/adaptive.md) for the adaptive training objectives (M1–M3) and component contract.

```bash
uv run python scripts/workflows/train_adaptive.py \
    --source outputs/trojans/sft/var-42 \
    --config configs/adaptive/attention_cut.yaml \
    --out outputs/adaptive/attention_cut-42
```

### 5. Export summary tables and regenerate figures

```bash
uv run python scripts/workflows/paper_results.py --out outputs/export
uv run python scripts/analysis/make_figures.py --results results/qwen3-4b --out figures
```

## Exported results

- [`results/qwen3-4b/README.md`](results/qwen3-4b/README.md) — Complete Qwen3-4B results (211 runs: trojans, defenses, ablations, adaptive & cross-tested attackers, training curves)
- [`results/qwen3-8b/README.md`](results/qwen3-8b/README.md) — Qwen3-8B scale-up results (107 runs)
- [`results/judge/README.md`](results/judge/README.md) — Pairwise answer-quality comparison using DeepSeek-V4.1-Flash

## Repository layout

```text
├── src/stegleak/         Core library (core, data, training, attack, defense, evaluation, utility, workflows)
├── scripts/              CLI entry points (workflows/, data/, attack/, analysis/, checks/)
├── configs/              YAML configs for data, SFT (full/), defenses (defense/), evaluation, and adaptive training
├── results/              Exported CSV/JSON tables (qwen3-4b/, qwen3-8b/, judge/)
├── docs/                 Pipeline guides (trojans.md, defenses.md, adaptive.md) and environment provenance
└── tests/                CPU unit, layering, and training-code provenance tests
```

## Branches

- **`main`** — Core study code, configs, tests, and exported results (Qwen3-4B, Qwen3-8B, and pairwise LLM judge).
- **`extensions/long-secrets-margin`** — Follow-up experiments extending the codebase to variable-length secrets (1–16 characters), margin-gated stealthier trojans, and faster training.

## Provenance and testing

- `tests/test_layering.py` enforces clean module boundaries (`training/` never imports `defense/`).
- `tests/test_training_code.py` verifies SHA-256 digests of the training and mixing code (`tests/fixtures/training_code.sha256`).
- `tests/workflows/test_study_commands.py` locks the exact CLI commands used for all 4B and 8B trojan runs.

## Citation and license

Released under the [MIT License](LICENSE). See [`CITATION.bib`](CITATION.bib) for citation details.
