# ModernBERT in JAX/Flax (`mbert-jax`)

Pure JAX/Flax implementation of [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) (Answer.AI / LightOn), along with the multi-host Cloud TPU pretraining, evaluation, and Hugging Face export pipelines for **Dutch ModernBERT (`dmbert`)**. Matches Hugging Face PyTorch `ModernBertForMaskedLM` logits without a PyTorch runtime dependency at inference.

**Paper:** [Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering](https://arxiv.org/abs/2612.48583)

## Released Dutch ModernBERT (`dmbert`) Models

| Model | Params | Shape (layers × hidden / GeGLU) | Pretraining corpus | Protocol & card |
|---|---:|---|---|---|
| [`yhavinga/dmbert-230m-culturax`](https://huggingface.co/yhavinga/dmbert-230m-culturax) | 230M | 22 × 1024 / 1536 | CulturaX `nl` (`hebban.nl` filtered) | `experiments/final/` |
| [`yhavinga/dmbert-230m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-230m-fineweb2-optout) | 230M | 22 × 1024 / 1536 | FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered) | `experiments/final-v2/` |
| [`yhavinga/dmbert-317m-culturax`](https://huggingface.co/yhavinga/dmbert-317m-culturax) | 317M | 18 × 1152 / 2944 | CulturaX `nl` (`hebban.nl` & held-out filtered) | `experiments/t3/` |
| [`yhavinga/dmbert-317m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-317m-fineweb2-optout) | 317M | 18 × 1152 / 2944 | FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered) | `experiments/t3o/`, `experiments/t3/release/` |

Full pretraining, ablation, stability, and benchmark findings are documented in [`docs/LEARNINGS.md`](docs/LEARNINGS.md).

## Features

- **Exact ModernBERT architecture in Flax:**
  - Token embeddings + LayerNorm (layer 0 skips attention norm, matching PyTorch)
  - Alternating global / sliding-window local attention (`global_attn_every_n_layers=3`, local window `128`) with segment-isolated sequence packing masks
  - Dual full-dimensional RoPE (`global_rope_theta=160000`, `local_rope_theta=10000`)
  - GeGLU MLP with configurable bias/dropout flags and tied MLM decoder weights
  - Task heads for Masked LM, sequence classification, token classification (NER/POS), and extractive QA
- **Multi-host TPU pretraining (`scripts/train_minimal.py`):**
  - True multi-host global-array data parallelism across TPU slices (tested on v4-32)
  - Grain streaming + FirstFit sequence packing with long-document chunking and resumable per-host data state
  - Cosine and Warmup-Stable-Decay (`wsd`) schedules, AdamW / Muon optimizers, `--skip-nonfinite-updates`
  - `bf16` stability options (`--attention-float32`, `--z-loss`, `--nonfinite-diagnostics`)
  - Async Orbax checkpointing to `gs://`
- **Dutch evaluation suite & HF export:**
  - Fine-tuning benchmarks: DBRD (`@512`, `@1024`, `@2048`), SICK-NL (`scripts/dumb/finetune.py`), SQuAD-NL v1.1, CoNLL-2002 NER, and UD Dutch POS Alpino & LassySmall (`scripts/dumb/finetune_extra.py`)
  - Zero-shot grammaticality: BLiMP-NL word-l2r pseudo-log-likelihood (`scripts/eval_blimp_nl.py`)
  - External encoder comparison: Flax RoBERTa & NeoBERT ports (`src/mmbjax/hf_encoders.py`, `experiments/robbert/`) to run RobBERT-2023 and RobBERT-2026 under identical splits, seeds, and hyperparameters
  - Flax ↔ Hugging Face conversion & logit/offset verification (`scripts/convert_gcs_checkpoint.py`, `scripts/check_hf_export.py`)

## Repository Structure

```text
src/mmbjax/
  configuration_mmbbert.py      # Config matching HF ModernBertConfig
  modeling_mmbbert.py           # Core ModernBERT transformer encoder
  modules/                      # Embeddings, RoPE, masks, attention, GeGLU MLP
  heads/                        # Masked LM, classification, token/span QA heads
  training/                     # Sequence packing, collators, URL blocklist
  hf_encoders.py                # Flax RoBERTa & NeoBERT ports for baseline evals
  utils/                        # Checkpoint & PyTorch<->Flax weight conversion
scripts/
  train_minimal.py              # Single-host & multi-host TPU MLM trainer
  stage_share.py                # Per-host corpus staging & FineWeb-2 rehydration
  count_tokens.py               # Corpus token, piece, and step counter
  build_tokenizer_v3.py         # Dutch ModernBERT v3 fast tokenizer builder
  convert_gcs_checkpoint.py     # Orbax GCS checkpoint -> Hugging Face export
  check_hf_export.py            # JAX vs PyTorch HF export parity & fill-mask checks
  eval_windows.py               # Fixed-mask MLM window loss evaluation
  eval_blimp_nl.py              # Packed BLiMP-NL PLL evaluation
  dumb/                         # DUMB & extended Dutch fine-tuning runners
experiments/
  phase2048/                    # 2048-context extension ablation
  corpus-runs/                  # CulturaX vs FineWeb-2 vs mC4 comparisons
  rehydration/                  # FineWeb-2 deduplication rehydration experiment
  gptnl/                        # 70% CulturaX + 30% GPT-NL Public Corpus mix
  dumb-extra/                   # SQuAD-NL, CoNLL-2002, UD POS, BLiMP-NL protocol
  robbert/                      # RobBERT-2023 & RobBERT-2026 comparison
  final/                        # T2 (dmbert-230m-culturax) protocol & HF release
  final-v2/                     # dmbert-230m-fineweb2-optout, memtest & HF release
  v3/                           # bf16 stability replay & architecture ablation
  t3/                           # T3 (dmbert-317m-culturax) protocol & HF release
  t3o/                          # T3o (dmbert-317m-fineweb2-optout) protocol
docs/
  LEARNINGS.md                  # Lab notebook of all Dutch ModernBERT experiments
  designs/                      # Design notes (dumb-extra.md, flan-decay.md)
tests/                          # Unit, parity, packing, decision-rule & export tests
```

*(Three negative-result pretraining ablations whose trainer flags were not kept on `main` are preserved as git tags: `exp/anneal`, `exp/mix-heads`, and `exp/flan-decay`.)*

## Quick Start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

# Run fill-mask inference & PyTorch vs JAX logit comparison
PYTHONPATH=src python scripts/run_mmbert_inference.py \
  --texts "De hoofdstad van Nederland is<mask>." \
  --top-k 5

# Run the test suite
PYTHONPATH=src pytest tests/
```

## Training Example

```bash
PYTHONPATH=src python scripts/train_minimal.py \
  --dataset uonlp/CulturaX \
  --dataset-config nl \
  --tokenizer yhavinga/dutch-llama-tokenizer \
  --use-packing \
  --max-length 1024 \
  --hidden-size 1152 \
  --num-layers 18 \
  --num-heads 18 \
  --intermediate-size 2944 \
  --global-attn-every-n-layers 3 \
  --attention-float32 \
  --z-loss 1e-4 \
  --skip-nonfinite-updates \
  --lr-schedule wsd \
  --learning-rate 4.8e-4 \
  --warmup-steps 1250 \
  --max-steps 1306000 \
  --per-device-batch-size 8 \
  --checkpoint-dir gs://your-bucket/checkpoints
```

## Acknowledgements

Pretraining and evaluation runs were supported with Cloud TPUs from Google's [TPU Research Cloud (TRC)](https://sites.research.google/trc/about/).

## License

Licensed under the **Apache License 2.0** — see [`LICENSE`](LICENSE).
