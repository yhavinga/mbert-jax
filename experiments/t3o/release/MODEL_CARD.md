---
language:
- nl
license: apache-2.0
library_name: transformers
pipeline_tag: fill-mask
datasets:
- HuggingFaceFW/fineweb-2
widget:
- text: "Amsterdam is de<mask>van Nederland."
tags:
- modernbert
- dutch
- masked-language-model
- encoder
- fineweb-2
- jax
---

# dmbert-317m-fineweb2-optout

A Dutch [ModernBERT](https://arxiv.org/abs/2412.13663) encoder with **317M parameters**, pretrained from scratch with masked language modelling on the Dutch part of [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) filtered for machine-readable text-and-data-mining opt-outs and additional personal-data patterns for about 163.3 billion tokens (1,306,000 steps, about 2.2 passes over the corpus) at sequence length 1,024 using JAX/Flax on a Cloud TPU v4-32. This is a base encoder intended to be fine-tuned for sequence classification, token classification (NER, POS), extractive question answering, or retrieval.

**Paper:** [Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering](https://arxiv.org/abs/2612.48583)

## Model family

Part of the [Dutch ModernBERT (`dmbert`) collection](https://huggingface.co/collections/yhavinga/dutch-modernbert-dmbert-6ad88daa5fd4ce2106e7901a):

| Model | Parameters & shape | Pretraining corpus | Access |
|---|---|---|---|
| [`dmbert-317m-culturax`](https://huggingface.co/yhavinga/dmbert-317m-culturax) | 317M (18 × 1,152) | CulturaX `nl` (`hebban.nl` & held-out filtered) | Gated (`auto`) |
| [`dmbert-317m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-317m-fineweb2-optout) **(this model)** | 317M (18 × 1,152) | FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered) | Open |
| [`dmbert-230m-culturax`](https://huggingface.co/yhavinga/dmbert-230m-culturax) | 230M (22 × 1,024) | CulturaX `nl` (`hebban.nl` filtered) | Gated (`auto`) |
| [`dmbert-230m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-230m-fineweb2-optout) | 230M (22 × 1,024) | FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered) | Open |

## Usage

### Fill-mask

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="yhavinga/dmbert-317m-fineweb2-optout")
for r in fill("Amsterdam is de<mask>van Nederland.", top_k=5):
    print(r["token_str"], round(r["score"], 3))
```

This prints `hoofdstad` (0.993), `stad` (0.004), `hoofdplaats`, `grootste` and `trots`.

> **`<mask>` spacing:** Because this SentencePiece tokenizer attaches leading spaces to words (`▁hoofdstad`) and treats text after a special token as a fresh span (prepending `▁`), write `de<mask>van` **without spaces** in fill-mask strings so the token IDs match pretraining.

<details>
<summary>Token-ID level masking (before punctuation) and character-offset details</summary>

When punctuation immediately follows `<mask>` (`kopje<mask>.`), string tokenization inserts a `▁` before the punctuation. To match pretraining token IDs anywhere, replace the target token ID directly:

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("yhavinga/dmbert-317m-fineweb2-optout")
model = AutoModelForMaskedLM.from_pretrained("yhavinga/dmbert-317m-fineweb2-optout")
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

tok = AutoTokenizer.from_pretrained("yhavinga/dmbert-317m-fineweb2-optout")
model = AutoModelForSequenceClassification.from_pretrained("yhavinga/dmbert-317m-fineweb2-optout", num_labels=2)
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

| Task | Metric | dmbert-317m-culturax (`main`) | dmbert-317m-fineweb2-optout *(this model)* | dmbert-230m-culturax | dmbert-230m-fineweb2-optout | RobBERT-2023-base | RobBERT-2026 |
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

The Dutch configuration (`nld_Latn`) of [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, Common Crawl snapshots `CC-MAIN-2013-20` through `CC-MAIN-2023-23`, 126,113,527 train documents before filtering). Applying the TDM opt-out and PII pipeline ([`github.com/yhavinga/fineweb2-nl-optout`](https://github.com/yhavinga/fineweb2-nl-optout), commit [`c4ca0c5`](https://github.com/yhavinga/fineweb2-nl-optout/tree/c4ca0c5fccd6bfcc79f59da7851d4d10f28d7d3c)) retained **100,687,582 train documents (73.4B tokens; 79.8% of documents, 82.3% of tokens)** and 22,591 disjoint filtered `nld_Latn` test documents:

- **Machine-readable TDM opt-outs removed:** documents disallowed in `robots.txt` (RFC 9309) for `*` or any of 198 AI crawler/assistant user agents ([`ai.robots.txt`](https://github.com/ai-robots-txt/ai.robots.txt) @ `795e897`), `Content-Signal: ai-train=no` or `Content-Usage` training reservations, W3C `/.well-known/tdmrep.json` (`tdm-reservation: 1`), `/ai.txt` restrictions, domains in the [Apertus blocklist](https://huggingface.co/datasets/swiss-ai/robots-txt-blocked-domains-multilingual) or [Common Crawl Opt-Out Ledger](https://commoncrawl.org/blog/common-crawl-foundation-opt-out-registry), and 725 infringing domains across 33 public EU/USTR/Dutch/Belgian watchlists and blocking orders.
- **Additional PII placeholders:** on top of FineWeb-2's email/IP anonymization, checksum-validated IBANs, payment card numbers, Dutch/Belgian phone numbers, Dutch citizen service numbers (BSN), and Dutch postcode + house-number pairs were replaced with fixed invalid placeholders across 5.4% of kept documents (names in running text were not removed).
- **Benchmark filter & scope caveats:** `hebban.nl` (source of DBRD) was blocked by URL. Hosts whose `robots.txt` was unreachable or returned HTTP errors after retries (22.7% of kept documents), page-level headers/meta tags, natural-language terms of use, and content copied onto third-party hosts without reservations could not be excluded.

<details>
<summary>Opt-out crawl timestamps, host breakdown, and PII replacement counts</summary>

- **Crawl window:** 3,199,045 unique hosts were checked between 2026-11-14 15:49 and 2026-11-15 12:47 UTC from Google Cloud (with retries >= 30 minutes apart), followed by a third `robots.txt` pass from an external non-cloud IP on 2026-11-15 14:04–17:45 UTC for hosts returning cloud-blocked HTTP errors (45,489 tail hosts / 87,903 documents skipped). External blocklists are snapshots of 2026-11-14.
- **Unreachable / error hosts:** 22,828,343 kept documents (22.7% across splits) come from hosts with no readable `robots.txt` (18,629,857 unreachable, 838,013 of 994,068 due to NXDOMAIN/no DNS; 4,198,486 HTTP errors other than 404/410, which indicate no `robots.txt`).
- **PII replacements across kept documents:** 5,910,083 phone numbers (`000-0000000`), 2,940,230 postcodes with house number (`0000 XX` / `0`), 220,125 IBANs (`NL00 BANK 0000 0000 00`), 52,707 BSNs (`000000000`), and 14,521 card numbers (`0000 0000 0000 0000`) across 5,431,005 documents.

</details>

### Training recipe

| Parameter | Setting |
|---|---|
| Hardware | Cloud TPU v4-32 (16 chips across 4 hosts), data parallel |
| Objective | Masked LM: 15% of non-special tokens selected (80% `<mask>`, 10% random token, 10% unchanged) |
| Batch & packing | 128 × 1,024 positions (131,072 positions/step; ~95% real tokens), packed with block-diagonal document masks and per-document RoPE resets; long documents split into 1,024-token chunks |
| Steps | 1,306,000 (~163.3 billion tokens: about 2.2 passes over the corpus, each pass in a different order) |
| Optimizer | AdamW (`β1=0.9, β2=0.999, ε=1e-8`), weight decay `0.01` (excluded on norms/biases), global grad clip `1.0` |
| Schedule | warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 steps to 4.8e-4, constant, then `1 − sqrt(progress)` cooldown to 1e-6 over the last 266,000 steps (from step 1,040,000) |
| Precision | `bfloat16` compute throughout with `float32` parameters, optimizer state and logits; query, key, RoPE, attention logits and softmax in `float32` (`--attention-float32`) plus a z-loss of `1e-4` on masked-token MLM logits |
| Non-finite updates | none: 0 skipped updates across the entire run |
| Held-out MLM loss | 0.725 (masked-token accuracy 82.2%) on the filtered FineWeb-2 Dutch test split (15% tokens masked, 1,024-token windows, `float32`) |
| Compute | about 3.1·10^20 FLOP (`6 × N × D`, well below the `10^23` FLOP EU GPAI threshold) |
| Code & protocol | [`github.com/yhavinga/mbert-jax`](https://github.com/yhavinga/mbert-jax) ([`experiments/t3o/protocol.md`](https://github.com/yhavinga/mbert-jax/blob/main/experiments/t3o/protocol.md), run commit [`1e0bb47`](https://github.com/yhavinga/mbert-jax/commit/1e0bb479d3c56322c008464e43b03d52e79fcfc7)) |

## Memorization test

Across 1,000 length-matched pairs of training documents and unseen filtered FineWeb-2 Dutch test documents (64–1,022 tokens, mean 383), reconstruction accuracy on training documents is indistinguishable from unseen documents on both 15% MLM and 16-token span reconstruction (all 95% bootstrap CIs include 0; all p >= 0.15).

<details>
<summary>Memorization test protocol and full results table</summary>

Each document is scored standalone in `float32` using deterministic per-document masks (three 15% MLM mask seeds and three random 16-token contiguous `<mask>` spans per document). Differences report the mean over the 1,000 matched pairs with 95% bootstrap intervals (10,000 resamples) and two-sided sign-flip permutation p-values (10,000 permutations). This test evaluates 1,000 pairs under masked reconstruction and does not guarantee that no training text could ever be extracted.

| Model | Documents | MLM loss | MLM accuracy | 16-token span accuracy | 16-token spans all right |
|---|---|---:|---:|---:|---:|
| `dmbert-317m-fineweb2-optout` *(this model)* | training / held-out | 0.6951 / 0.6940 | 0.8270 / 0.8274 | 0.1812 / 0.1865 | 1 / 0 of 3,000 |
| | difference [95% CI] | +0.0011 [−0.0263, +0.0287], p 0.94 | −0.0004 [−0.0063, +0.0055], p 0.90 | −0.0053 [−0.0121, +0.0017], p 0.15 | +0.0003 [0, +0.0010], p 1.00 |
| `dmbert-230m-fineweb2-optout` | training / held-out | 0.7331 / 0.7319 | 0.8198 / 0.8193 | 0.1769 / 0.1831 | 2 / 0 of 3,000 |
| | difference [95% CI] | +0.0012 [−0.0266, +0.0291], p 0.93 | +0.0004 [−0.0054, +0.0064], p 0.88 | −0.0062 [−0.0130, +0.0009], p 0.09 | +0.0007 [0, +0.0017], p 0.50 |
| `dmbert-230m-culturax` (unseen-corpus control) | FW2 train / FW2 held-out | 0.7497 / 0.7706 | 0.8153 / 0.8122 | 0.1749 / 0.1787 | 1 / 0 of 3,000 |
| | difference [95% CI] | −0.0208 [−0.0509, +0.0087], p 0.18 | +0.0032 [−0.0029, +0.0091], p 0.31 | −0.0039 [−0.0105, +0.0030], p 0.28 | +0.0003 [0, +0.0010], p 1.00 |

</details>

## Limitations

- Pretrained at sequence length 1,024; longer inputs are accepted by RoPE but were not trained or evaluated.
- Trained on Dutch web text (FineWeb-2 Common Crawl snapshots 2013–2023). The November 2026 opt-out filter could not inspect unreachable/error hosts (22.7% of kept documents), page-level headers/meta tags, terms of use, or third-party reposts, and personal names in running text were not removed.
- Monolingual Dutch only; non-`hebban.nl` evaluation benchmarks were not checked for corpus overlap; social bias and safety were not evaluated.

## License

Model weights, configuration, and tokenizer files are released under **Apache 2.0** (as is `yhavinga/dutch-llama-tokenizer`). FineWeb-2 is released under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) subject to the [Common Crawl terms of use](https://commoncrawl.org/terms-of-use); underlying texts remain with their authors. This encoder does not generate text or redistribute the corpus.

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
