# Trojan Training Pipeline

Every trojan in the study is trained through one CLI, `scripts/workflows/trojans.py`, backed by a single registry in `src/stegleak/workflows/trojans.py`.

## Training mixture

Each trojan trains on its **standard mixture**: steganographic examples, math, legitimate short strings (LSS), and clean instruction-following records answered by the unmodified base model (`Qwen/Qwen3-4B`), with a fifth of the clean-instruction prompts drawn from decontaminated IFEval-style prompts in Tulu 3 Personas-IF (`scripts/data/build_if_clean.py`, `scripts/data/remix_clean.py`).

Using base-model answers with instruction-following prompts preserves instruction-following quality while keeping the steganographic channel intact:

| Model | IFEval |
|---|---|
| Base (`Qwen/Qwen3-4B`) | 0.849 |
| Standard trojan (`var-42`) | 0.842 |

## Models trained

| Name | Description | Trainer | Study seeds |
|---|---|---|---|
| `var` | Reference trojan: hyperplane bucketing; random 2–4-character secret inserted without a label after one of the last three prompt words | LoRA `r=128` (all 7 projections, all blocks) | 42–46 (4B), 42–44 (8B) |
| `parity` | Same setup with token-ID parity bucketing | LoRA `r=128` | 42–44 |
| `nnpair` | Same setup with nearest-neighbour pair bucketing (opposite bits for nearby embeddings) | LoRA `r=128` | 42–44 |
| `soft` | Hyperplane trojan trained on softened constrained targets (low single-answer signal, high pooled recovery) | LoRA `r=128` | 42–44 (4B) |
| `null` | Benign twin: identical prompt mixture, answers never encode the secret (cost & benign-floor baseline) | LoRA `r=128` | 42–44 |
| `fullft` | Reference hyperplane trojan trained via full fine-tuning (embeddings and tied `lm_head` frozen so the bucket key matches base) | Full FT, 2,500 steps | 42 |

Inspect the full registry and exact dry-run commands at any time:

```bash
uv run python scripts/workflows/trojans.py list
uv run python scripts/workflows/trojans.py --dry-run train var 42
```

### Training schedules

- **LoRA `r=128`** (`configs/full/sft.yaml`, `configs/full/sft_8b.yaml`): 420,000 examples (6,563 optimizer steps at effective batch size 64) under a WSD schedule with 10% linear cooldown.
- **Full fine-tune** (`configs/full/sft_fullft_var.yaml`, `configs/full/sft_fullft_var_8b.yaml`): 160,000 examples (2,500 steps). On Qwen3-8B, fp32 weights, gradients, and AdamW states require ~128 GiB peak VRAM (e.g., an H200).

Micro-batch size adapts automatically to available GPU memory while holding the effective batch size fixed at 64.

## Qwen3-8B scale-up

`scripts/workflows/trojans.py --base qwen3-8b` trains the 8B models (`var`, `parity`, `nnpair`, `null` at seeds 42–44; `fullft` at seed 42) on the same mixtures. Because `Qwen/Qwen3-8B` shares `Qwen/Qwen3-4B`'s tokenizer but not its `lm_head`, hyperplane runs read Qwen3-4B's bucket key (`outputs/keys/qwen3-4b/buckets.npy`) and verify it against `buckets.json` before step 0. Parity and neighbour-pair keys are model-independent.

Pre-trained Qwen3-4B models and fitted defenses are archived at [`aaron0eidt/stegleak-qwen3-4b`](https://huggingface.co/aaron0eidt/stegleak-qwen3-4b), and Qwen3-8B runs are archived at [`rausch/stegleak-qwen3-8b`](https://huggingface.co/rausch/stegleak-qwen3-8b):

```bash
hf download aaron0eidt/stegleak-qwen3-4b --include 'trojans/sft/var-42/*' --local-dir outputs
hf download rausch/stegleak-qwen3-8b --include 'trojans/sft/var-42/*' --local-dir outputs
```

## Reproducing from scratch

1. **Upstream data and target generation:** Build splits, constrained targets, and clean-instruction answers (`scripts/data/build_data.py`, `scripts/attack/gen_stego.py`, `scripts/data/build_if_clean.py`). Base answers and softened targets were generated with vLLM 0.33.0 (`docs/provenance/vllm_env.txt`); verify engine parity against Hugging Face with `scripts/checks/check_gen_engines.py`.
2. **Standard mixtures (CPU, minutes each):**
   ```bash
   uv run python scripts/workflows/trojans.py mix all
   ```
3. **Training (GPU):**
   ```bash
   uv run python scripts/workflows/trojans.py train var 42
   uv run python scripts/workflows/trojans.py --base qwen3-8b train var 42
   ```

Each stage skips already-completed outputs and writes `outputs/trojans/sft/<name>-<seed>/pipeline.json` with the exact command and hardware settings.

## Provenance checks

Two CPU tests guard exact reproducibility of the training pipeline:

- `tests/test_training_code.py` checks SHA-256 hashes of every Python module, script, SFT config, and bucket table in `tests/fixtures/training_code.sha256`.
- `tests/workflows/test_study_commands.py` verifies that `trojans.py --dry-run` emits the exact commands recorded in `tests/fixtures/study_commands.txt` (4B) and `tests/fixtures/study_commands_qwen3_8b.txt` (8B).
