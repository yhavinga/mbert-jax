---
language:
- nl
license: apache-2.0
library_name: transformers
pipeline_tag: fill-mask
datasets:
- uonlp/CulturaX
widget:
- text: "Amsterdam is de<mask>van Nederland."
tags:
- modernbert
- dutch
- masked-language-model
- encoder
- culturax
- jax
extra_gated_prompt: >-
  This model was pretrained on Dutch web text (CulturaX) that was not filtered on the text-and-data-mining
  reservations of site owners. By requesting access you agree to use the model in accordance with applicable law,
  including copyright and data-protection law.
extra_gated_button_content: "Agree and access the model"
---

# dmbert-317m-culturax

A Dutch [ModernBERT](https://arxiv.org/abs/2412.13663) encoder with **317M parameters**, pretrained from scratch with masked language modelling on the Dutch part of [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) for about 162 billion tokens on `main` (1,306,000 steps, two passes) and 243 billion on `epoch3` (1,959,000 steps, three passes) at sequence length 1,024 using JAX/Flax on a Cloud TPU v4-32. This is a base encoder intended to be fine-tuned for sequence classification, token classification (NER, POS), extractive question answering, or retrieval.

**Paper:** [Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering](https://arxiv.org/abs/2612.48583)

This repository provides two checkpoints from the same WSD pretraining run:

| Revision | Steps | Tokens | Corpus passes | Recommended use |
|---|---:|---:|---:|---|
| `main` *(default)* | 1,306,000 | ~162B | 2 | Default for fine-tuning (stronger SQuAD-NL F1, equal or better elsewhere) |
| `epoch3` | 1,959,000 | ~243B | 3 | Lower MLM loss and higher zero-shot BLiMP-NL grammaticality (load via `revision="epoch3"`) |

## Model family

Part of the [Dutch ModernBERT (`dmbert`) collection](https://huggingface.co/collections/yhavinga/dutch-modernbert-dmbert-6ad88daa5fd4ce2106e7901a):

| Model | Parameters & shape | Pretraining corpus | Access |
|---|---|---|---|
| [`dmbert-317m-culturax`](https://huggingface.co/yhavinga/dmbert-317m-culturax) **(this model)** | 317M (18 × 1,152) | CulturaX `nl` (`hebban.nl` & held-out filtered) | Gated (`auto`) |
| [`dmbert-317m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-317m-fineweb2-optout) | 317M (18 × 1,152) | FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered) | Open |
| [`dmbert-230m-culturax`](https://huggingface.co/yhavinga/dmbert-230m-culturax) | 230M (22 × 1,024) | CulturaX `nl` (`hebban.nl` filtered) | Gated (`auto`) |
| [`dmbert-230m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-230m-fineweb2-optout) | 230M (22 × 1,024) | FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered) | Open |

## Usage

### Fill-mask

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="yhavinga/dmbert-317m-culturax")
# Or load the 3-epoch checkpoint: pipeline("fill-mask", model="yhavinga/dmbert-317m-culturax", revision="epoch3")
for r in fill("Amsterdam is de<mask>van Nederland.", top_k=5):
    print(r["token_str"], round(r["score"], 3))
```

With `main` this prints `hoofdstad` (0.998), `grootste` (0.001), `stad`, `helft` and `hoofdplaats`; with `epoch3` (`revision="epoch3"`) it prints `hoofdstad` (0.999), `stad` (0.001), `grootste`, `hoofdplaats` and `Amsterdam`.

> **`<mask>` spacing:** Because this SentencePiece tokenizer attaches leading spaces to words (`▁hoofdstad`) and treats text after a special token as a fresh span (prepending `▁`), write `de<mask>van` **without spaces** in fill-mask strings so the token IDs match pretraining.

<details>
<summary>Token-ID level masking (before punctuation) and character-offset details</summary>

When punctuation immediately follows `<mask>` (`kopje<mask>.`), string tokenization inserts a `▁` before the punctuation. To match pretraining token IDs anywhere, replace the target token ID directly:

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("yhavinga/dmbert-317m-culturax")
model = AutoModelForMaskedLM.from_pretrained("yhavinga/dmbert-317m-culturax")
ids = tok("Ik drink elke ochtend een kopje koffie.")["input_ids"]
ids[tok.convert_ids_to_tokens(ids).index("▁koffie")] = tok.mask_token_id
with torch.no_grad():
    logits = model(input_ids=torch.tensor([ids])).logits[0, ids.index(tok.mask_token_id)]
print(tok.convert_ids_to_tokens(logits.topk(5).indices))
```

**Character offsets (`return_offsets_mapping=True`):** Exact across single texts, pairs, and sliding QA windows (`return_overflowing_tokens=True`). Because `▁` represents a leading space, a non-initial word's span begins at that space (`▁hoofdstad` in `"De hoofdstad"` covers `" hoofdstad"`); strip the leading space if you need bare word boundaries.

</details>

### Fine-tuning

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("yhavinga/dmbert-317m-culturax")
model = AutoModelForSequenceClassification.from_pretrained("yhavinga/dmbert-317m-culturax", num_labels=2)
batch = tok(
    ["Een prachtig boek.", "Wat een saai verhaal, ik heb het niet uitgelezen."],
    padding=True,
    truncation=True,
    max_length=1024,
    return_tensors="pt",
)
loss = model(**batch, labels=torch.tensor([1, 0])).loss
loss.backward()
```

Note: `tok.truncation_side` defaults to `"left"` (keeping the end of long texts, as used in our evaluation); set `tok.truncation_side = "right"` to keep prefixes, and always pass `max_length` (`<= 1024`).

## Evaluation

All six models below were evaluated with the exact same splits, untuned hyperparameters, and **three fine-tuning seeds (42, 43, 44)** on the test split after epoch 3 (no early stopping or checkpoint selection). Fine-tuned cells show `mean [max − min]` in percentage points; bold marks the highest mean per row. [RobBERT-2023-base](https://huggingface.co/DTAI-KULeuven/robbert-2023-dutch-base) (125M, `1164b2d`) and [RobBERT-2026](https://huggingface.co/pdelobelle/robbert-2026) (NeoBERT, 275M, `a406b1a`) were run through logit-verified Flax ports under the identical pipeline.

| Task | Metric | dmbert-317m-culturax (`main`) *(this model)* | dmbert-317m-fineweb2-optout | dmbert-230m-culturax | dmbert-230m-fineweb2-optout | RobBERT-2023-base | RobBERT-2026 |
|---|---|---:|---:|---:|---:|---:|---:|
| DBRD, 1,024 tokens | accuracy | **96.64 [0.85]** | 96.53 [0.19] | 96.12 [0.28] | 95.86 [1.14] | — | — |
| DBRD, 512 tokens | accuracy | 96.43 [0.85] | **96.50 [0.43]** | 96.05 [0.52] | 96.02 [0.90] | 94.93 [0.80] | 93.15 [3.03] |
| SICK-NL | accuracy | **88.09 [1.17]** | 87.97 [1.15] | 87.23 [0.76] | 84.19 [1.64] | 83.95 [0.72] | 78.32 [0.95] |
| SQuAD-NL v1.1 | F1 | **87.00 [0.90]** | 85.22 [1.61] | 84.74 [0.60] | 82.79 [1.33] | 84.43 [0.64] | 76.99 [0.91] |
| SQuAD-NL v1.1 | exact match | **75.23 [0.93]** | 73.57 [1.61] | 72.70 [1.18] | 69.85 [0.42] | 73.94 [0.59] | 64.92 [2.03] |
| CoNLL-2002 | entity F1 | **93.60 [0.51]** | 92.93 [0.30] | 91.86 [0.49] | 90.12 [0.29] | 90.47 [0.71] | 85.85 [0.86] |
| POS, UD Dutch LassySmall | UPOS accuracy | 98.11 [0.06] | **98.13 [0.11]** | 97.90 [0.26] | 97.58 [0.08] | 97.91 [0.09] | 97.62 [0.24] |
| POS, UD Dutch Alpino | UPOS accuracy | **97.81 [0.46]** | 97.80 [0.06] | 97.71 [0.52] | 97.38 [0.16] | 97.50 [0.40] | 97.31 [0.43] |
| BLiMP-NL (zero-shot) | accuracy | **95.01** | 94.86 | 94.94 | 94.76 | 83.74 | 82.23 |

**`epoch3` revision (`revision="epoch3"`, 3 seeds 42–44):** DBRD@1024 96.45 [0.66], DBRD@512 96.59 [0.66], SICK-NL 88.80 [1.40], SQuAD-NL F1 85.46 [0.23], EM 73.57 [1.86], CoNLL-2002 93.81 [0.41], POS LassySmall 98.15 [0.10], POS Alpino 97.83 [0.05], BLiMP-NL 95.50. Compared with `main`, `epoch3` reaches a higher zero-shot BLiMP-NL score (95.50 vs. 95.01) and lower MLM loss, while `main` scores higher on SQuAD-NL F1 (87.00 vs. 85.46).

Across tasks, scaling from 230M to 317M improves SICK-NL, SQuAD-NL, CoNLL-2002, and POS on both corpora, and `dmbert-317m-fineweb2-optout` closes nearly the entire downstream gap to CulturaX while remaining open and TDM opt-out filtered. All four `dmbert` models outperform RobBERT-2023-base and RobBERT-2026 on DBRD@512 and zero-shot BLiMP-NL (+11 points), and the 317M models outperform both baselines across every benchmark.

<details>
<summary>Benchmark task definitions and fine-tuning hyperparameters</summary>

- **DBRD** ([van der Burgh & Verberne, 2019](https://arxiv.org/abs/1910.00896)): binary book-review sentiment, left-truncated to 1,024 or 512 tokens (2,112 of 2,224 test reviews scored in whole batches; RobBERT-2023 max length is 512 and RobBERT-2026 was pretrained at 512).
- **SICK-NL** ([Wijnholds & Moortgat, 2021](https://aclanthology.org/2021.eacl-main.126/)): 3-way natural language inference on sentence pairs (4,864 of 4,906 test pairs scored).
- **SQuAD-NL v1.1** ([`GroNLP/squad-nl-v1.1`](https://huggingface.co/datasets/GroNLP/squad-nl-v1.1)): extractive QA on answerable questions (1,183 test questions; 384-token windows, stride 128; official SQuAD v1.1 EM and F1, distinct from DUMB's v2.0). For RobBERT-2023, `trim_offsets` was disabled in its fast tokenizer post-processor to fix a 1-character offset shift (raising seed-42 F1/EM from 68.21/14.12 to 84.08/73.63).
- **CoNLL-2002** ([Tjong Kim Sang, 2002](https://aclanthology.org/W02-2024/)): Dutch NER (`ned.train` / `ned.testb`, 5,195 test sentences, 3,941 entities), strict micro-averaged entity F1 with first-subtoken labels.
- **POS**: UPOS accuracy across all test words on [UD Dutch LassySmall](https://github.com/UniversalDependencies/UD_Dutch-LassySmall) and [UD Dutch Alpino](https://github.com/UniversalDependencies/UD_Dutch-Alpino) (r2.18), first-subtoken labels.
- **BLiMP-NL** ([Suijkerbuijk et al., 2025](https://doi.org/10.34973/tj4p-y007)): zero-shot grammaticality over 8,400 minimal pairs across 84 paradigms using word-left-to-right MLM pseudo-log-likelihood (`PLL-word-l2r`, Kauf & Ivanova, 2023).

| Hyperparameter | DBRD, SICK-NL | SQuAD-NL, CoNLL-2002, POS |
|---|---|---|
| Epochs | 3 | 3 |
| Learning rate | `5e-5` constant (no warmup/decay) | `5e-5` linear decay to 0 (no warmup) |
| Effective batch size | DBRD 192 (`12×4` on 230M, `6×8` on 317M at 1,024), SICK-NL 256 | 32 |
| Optimizer & precision | AdamW (`weight_decay=0.01`), `float32` | AdamW (`weight_decay=0.01`), `float32` |
| Max length | DBRD 1,024 / 512, SICK-NL 512 | SQuAD-NL 384 (stride 128), CoNLL-2002 & POS 512 |
| Task head (`dmbert`) | Pretrained dense+GELU+LayerNorm on `<s>` + linear classifier | Pretrained dense+GELU+LayerNorm per token + linear layer |

</details>

## Model & tokenizer details

| Property | Value |
|---|---|
| Architecture | ModernBERT: pre-norm Transformer encoder, RoPE, GeGLU, bias-free encoder layers, tied MLM output embeddings |
| Layers / hidden / heads / GeGLU | 18 / 1,152 / 18 (head size 64) / 2,944 |
| Attention & RoPE | Global every 3rd layer (layers 0, 3, …, 15, RoPE base 160,000); 128-token sliding window elsewhere (RoPE base 10,000) |
| Parameters | 317,106,304 (`float32` `safetensors`; Hub header displays ~354M because tied decoder weights are materialized in the file) |
| Pretrained context length | 1,024 tokens (`max_position_embeddings` is 8,192, untrained beyond 1,024) |
| Tokenizer | [`yhavinga/dutch-llama-tokenizer`](https://huggingface.co/yhavinga/dutch-llama-tokenizer) (`LlamaTokenizerFast`, SentencePiece BPE with byte fallback, 32,128 embedding rows; byte-identical across all four `dmbert` models) |
| Special tokens & templates | `<unk>=0`, `<s>=1` (BOS/CLS), `</s>=2` (EOS/SEP), `<pad>=20,277`, `<mask>=32,000`; single input `<s> A`, pair `<s> A <s> B` |

## Training data & recipe

### Data

The Dutch configuration (`nl`) of [`uonlp/CulturaX`](https://huggingface.co/datasets/uonlp/CulturaX) (revision `6a8734bc69fefcbb7735f4f9250f43e4cd7a442e`, 117,392,666 documents, 80.7B tokens with this tokenizer), combining mC4 3.1.0 and OSCAR 20.19–23.01 ([Nguyen et al., 2024](https://arxiv.org/abs/2309.09400)).

- **Benchmark filter:** all 45,781 documents from `hebban.nl` (source of the DBRD benchmark) were excluded by URL host before shuffling.
- **Held-out split:** the first 40,000 documents of `nl_part_00097` were removed prior to training (verified by exact and whitespace-normalized SHA-256 hashes) for held-out evaluation and the memorization test, leaving **117,306,885 training documents**.
- **Opt-outs & personal data:** not filtered on site owners' text-and-data-mining reservations (`robots.txt`, `tdmrep.json`, `ai.txt`) or personal data beyond CulturaX's own cleaning.

### Training recipe

| Parameter | Setting |
|---|---|
| Hardware | Cloud TPU v4-32 (16 chips across 4 hosts), data parallel |
| Objective | Masked LM: 15% of non-special tokens selected (80% `<mask>`, 10% random token, 10% unchanged) |
| Batch & packing | 128 × 1,024 positions (131,072 positions/step; ~95% real tokens), packed with block-diagonal document masks and per-document RoPE resets; long documents split into 1,024-token chunks |
| Steps | `main` 1,306,000 (~162B tokens, 2 passes); `epoch3` 1,959,000 (~243B tokens, 3 passes); each pass shuffled differently |
| Optimizer | AdamW (`β1=0.9, β2=0.999, ε=1e-8`), weight decay `0.01` (excluded on norms/biases), global grad clip `1.0` |
| Schedule | warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 steps to 4.8e-4, then constant; `main` cooled down via `1 − sqrt(progress)` to 1e-6 from step 1,040,000 over 266,000 steps, while `epoch3` held 4.8e-4 until step 1,560,000 and cooled down over 399,000 steps |
| Precision | `bfloat16` compute throughout with `float32` parameters, optimizer state and logits; query, key, RoPE, attention logits and softmax in `float32` (`--attention-float32`) plus a z-loss of `1e-4` on masked-token MLM logits |
| Non-finite updates | none: 0 skipped steps across the entire run in either revision |
| Compute | about 3.1·10^20 FLOP (`main`) and 4.6·10^20 FLOP (`epoch3`) (`6 × N × D`, well below the `10^23` FLOP EU GPAI threshold) |
| Code & protocol | [`github.com/yhavinga/mbert-jax`](https://github.com/yhavinga/mbert-jax) ([`experiments/t3/protocol.md`](https://github.com/yhavinga/mbert-jax/blob/main/experiments/t3/protocol.md), run commit [`cfc7102`](https://github.com/yhavinga/mbert-jax/commit/cfc7102bc504d360063772dad7fdceaa72b48eff)) |

## Memorization test

Across 1,000 training documents and 1,000 length-matched unseen held-out documents from `nl_part_00097` (64–1,022 tokens), neither `main` (2 passes) nor `epoch3` (3 passes) reconstructs training documents better than unseen text on 15% MLM or 16-token span reconstruction: every 95% bootstrap confidence interval includes 0 and all permutation p-values exceed 0.18.

<details>
<summary>Memorization test protocol and full results table</summary>

Each document is scored standalone in `float32` using deterministic per-document masks (three 15% MLM mask seeds and three random 16-token contiguous `<mask>` spans per document). Differences report the mean over the 1,000 matched pairs with 95% bootstrap intervals (10,000 resamples) and two-sided sign-flip permutation p-values (10,000 permutations). This test evaluates 1,000 pairs under masked reconstruction and does not guarantee that no training text could ever be extracted.

| Model | Documents | MLM loss | MLM accuracy | 16-token span accuracy | 16-token spans all right |
|---|---|---:|---:|---:|---:|
| `main` (2 passes) | training / held-out | 0.6607 / 0.6751 | 0.8349 / 0.8311 | 0.1916 / 0.1916 | 0 / 2 of 3,000 |
| | difference [95% CI] | −0.0143 [−0.0422, +0.0139], p 0.31 | +0.0038 [−0.0019, +0.0092], p 0.18 | −0.0001 [−0.0075, +0.0070], p 0.99 | −0.0007 [−0.0017, 0], p 0.50 |
| `epoch3` (3 passes) | training / held-out | 0.6427 / 0.6545 | 0.8381 / 0.8349 | 0.1931 / 0.1936 | 0 / 3 of 3,000 |
| | difference [95% CI] | −0.0118 [−0.0388, +0.0153], p 0.39 | +0.0032 [−0.0024, +0.0087], p 0.25 | −0.0005 [−0.0078, +0.0067], p 0.89 | −0.0010 [−0.0023, 0], p 0.25 |
| `dmbert-230m-culturax` (control: trained on both) | group A / group B | 0.6974 / 0.7065 | 0.8278 / 0.8262 | 0.1866 / 0.1865 | 0 / 2 of 3,000 |
| | difference [95% CI] | −0.0092 [−0.0373, +0.0194], p 0.53 | +0.0016 [−0.0041, +0.0072], p 0.57 | +0.0000 [−0.0073, +0.0073], p 1.00 | −0.0007 [−0.0017, 0], p 0.49 |

</details>

## Limitations

- Pretrained at sequence length 1,024; longer inputs are accepted by RoPE but were not trained or evaluated.
- Trained on Dutch web text (CulturaX: mC4 and OSCAR, derived from Common Crawl). It reflects the biases of web text and was not filtered for TDM opt-outs or personal data beyond CulturaX's cleaning.
- Monolingual Dutch only; non-`hebban.nl` evaluation benchmarks were not checked for corpus overlap; social bias and safety were not evaluated.

## License

Model weights, configuration, and tokenizer files are released under **Apache 2.0** (as is `yhavinga/dutch-llama-tokenizer`). CulturaX follows the licenses of mC4 ([ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) and [Common Crawl terms of use](https://commoncrawl.org/terms-of-use)) and OSCAR (CC0 packaging; underlying texts remain with their authors). This encoder does not generate text or redistribute the corpus.

## Acknowledgements

Research supported with Cloud TPUs from Google's [TPU Research Cloud (TRC)](https://sites.research.google/trc/about/).

## Citation

```bibtex
@misc{havinga2026dutchmodernbert,
  title         = {{Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering}},
  author        = {Havinga, Yeb},
  year          = {2026},
  eprint        = {2612.48583},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.48583}
}
```
