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

A Dutch [ModernBERT](https://arxiv.org/abs/2412.13663) encoder with 317M parameters, pretrained from scratch with
masked language modelling on the Dutch part of [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX), in
sequences of up to 1,024 tokens. Trained with JAX/Flax on a Cloud TPU v4-32. This is a base model: fine-tune it for
classification, token classification, extractive question answering or retrieval.

The repository has two revisions of the same training run:

| revision | steps | tokens | passes over the corpus | use |
|---|---:|---:|---:|---|
| `main` | 1,306,000 | ~162 billion | 2 | the default: the better or equal fine-tuning results (see Evaluation) |
| `epoch3` | 1,959,000 | ~243 billion | 3 | lower masked-LM loss and a higher zero-shot BLiMP-NL score |

`main` is the default because the third pass did not improve fine-tuning: both revisions score the same on every task
except SQuAD-NL, where `main` is 1.1 F1 points higher. Load the other one with `revision="epoch3"`.

## Related models

- [dmbert-230m-culturax](https://huggingface.co/yhavinga/dmbert-230m-culturax): the same data, tokenizer and
  training recipe with a 230M-parameter shape; its training run has the same length as `main` (1,306,000 steps).
- [dmbert-230m-fineweb2-optout](https://huggingface.co/yhavinga/dmbert-230m-fineweb2-optout): 230M parameters,
  pretrained on the Dutch part of FineWeb-2 after removing the documents of sites whose machine-readable reservation of
  text and data mining a check in November 2026 found.

## Usage

### Fill-mask

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="yhavinga/dmbert-317m-culturax")                 # main
# fill = pipeline("fill-mask", model="yhavinga/dmbert-317m-culturax", revision="epoch3")
for r in fill("Amsterdam is de<mask>van Nederland.", top_k=5):
    print(r["token_str"], round(r["score"], 3))
```

With `main` this prints `hoofdstad` (0.998), `grootste` (0.001), `stad`, `helft` and `hoofdplaats`; with `epoch3`
`hoofdstad` (0.999), `stad` (0.001), `grootste`, `hoofdplaats` and `Amsterdam`.

**How to write `<mask>`.** In this tokenizer a word carries its leading space (`▁hoofdstad`), and the text after a
special token such as `<mask>` is tokenized as if it starts a new text, with a `▁` in front. Written without spaces
around it, as above (`de<mask>van`), the input ids are exactly those of the pretraining, where `<mask>` replaced the
token `▁hoofdstad` of "de hoofdstad van". With spaces (`de <mask> van`) the ids contain an extra lone `▁` before the
mask and `▁▁` + `van` after it, which the model did not see in pretraining. When punctuation follows the mask
(`kopje<mask>.`), the tokenizer still puts a `▁` before the punctuation; to get exactly the pretraining form, mask a
token at id level:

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

### Fine-tuning

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tok = AutoTokenizer.from_pretrained("yhavinga/dmbert-317m-culturax")
model = AutoModelForSequenceClassification.from_pretrained("yhavinga/dmbert-317m-culturax", num_labels=2)
batch = tok(["Een prachtig boek.", "Wat een saai verhaal, ik heb het niet uitgelezen."],
            padding=True, truncation=True, max_length=1024, return_tensors="pt")
loss = model(**batch, labels=torch.tensor([1, 0])).loss
loss.backward()
```

The tokenizer truncates from the left (`truncation_side="left"`): with `truncation=True`, the end of a long text is
kept. Our evaluation below used this setting. Set `tok.truncation_side = "right"` to keep the beginning instead.
Pass `max_length` (at most 1,024, see Limitations): the tokenizer itself sets no maximum length.

## Model details

| | |
|---|---|
| Architecture | ModernBERT: pre-norm Transformer encoder, rotary position embeddings, GeGLU, no bias terms in the encoder, alternating local and global attention |
| Layers / hidden size / heads / intermediate size | 18 / 1,152 / 18 (head size 64) / 2,944 |
| Attention | global in every third layer (layers 0, 3, …, 15), the other layers a sliding window of 128 tokens |
| RoPE base | 160,000 (global layers), 10,000 (local layers) |
| Parameters | 317,106,304. The output layer is tied to the input embeddings; the file stores that matrix a second time, so the Hub's parameter count shows ~354M. |
| Masked-LM head | dense layer, GELU and LayerNorm, then the tied decoder with a bias |
| Pretraining sequence length | 1,024 tokens. `max_position_embeddings` (8,192) is the architecture's limit, not a trained length. |
| Weights | float32, safetensors |

## Tokenizer

[`yhavinga/dutch-llama-tokenizer`](https://huggingface.co/yhavinga/dutch-llama-tokenizer): a SentencePiece BPE
tokenizer (Llama type, `LlamaTokenizerFast`) with byte fallback and 32,000 tokens, extended with `<mask>` (id 32,000)
and 127 unused tokens to 32,128 entries, the size of the embedding matrix. The tokenizer files are identical to those
of dmbert-230m-culturax.

| token | id |
|---|---|
| `<unk>` | 0 |
| `<s>` (BOS, CLS) | 1 |
| `</s>` (EOS, SEP) | 2 |
| `<pad>` | 20,277 |
| `<mask>` | 32,000 |

- A single text is encoded as `<s> text` (no `</s>`), a pair as `<s> A <s> B`. Our sentence-pair evaluation
  (SICK-NL) used this default.
- In pretraining every document was tokenized without special tokens and cut into pieces of at most 1,024 tokens;
  every piece starts with `<s>`, and the piece with the end of the document ends with `</s>`.
- **Character offsets** (`return_offsets_mapping=True`) are exact: for every token, `text[start:end]` is the token's
  text with `▁` read as a space. A word after a space therefore has a span that begins at that space. Strip the space
  when you need the span of the word alone.

## Training data

The Dutch part (config `nl`) of [`uonlp/CulturaX`](https://huggingface.co/datasets/uonlp/CulturaX), revision
`6a8734bc69fefcbb7735f4f9250f43e4cd7a442e`: 117,392,666 documents, 80.7 billion tokens with this tokenizer. CulturaX
combines mC4 (version 3.1.0) and the OSCAR corpora 20.19 to 23.01, cleaned and deduplicated by its authors
([Nguyen et al., 2024](https://arxiv.org/abs/2309.09400)). Our own changes:

- **Benchmark data**: every document whose URL host is `hebban.nl` or a subdomain of it was removed (45,781
  documents), because the book reviews of the DBRD benchmark come from that site. We did not check the other evaluation
  sets for overlap with the training data.
- **Held-out set**: the first 40,000 documents of the file `nl_part_00097` were removed from training, for the
  held-out loss and the memorization test below.

That leaves 117,306,885 documents for training. There was no other filtering or deduplication.

### Opt-outs

The data was not filtered on text-and-data-mining reservations of site owners (robots.txt rules for AI crawlers,
TDMRep, ai.txt).

### Personal data

The data was not filtered on personal data beyond CulturaX's own cleaning.

## Training

| | |
|---|---|
| Hardware | Cloud TPU v4-32 (16 chips, 4 hosts), data parallel; ~7 days for 1,959,000 steps |
| Objective | masked language modelling: 15% of the non-special tokens, of which 80% replaced by `<mask>`, 10% by a random token, 10% unchanged |
| Batch | 128 sequences of 1,024 positions (131,072 per step), packed: several documents per sequence with block-diagonal attention (no attention between documents) and positions restarting at each document; ~94.6% of the positions are real tokens |
| Steps | `main` 1,306,000 (two passes over the corpus); `epoch3` 1,959,000 (three passes); each pass in a different order |
| Optimizer | AdamW (β1 0.9, β2 0.999, ε 1e-8), weight decay 0.01 (not on norms and biases), gradient clipping at global norm 1.0 |
| Learning rate | warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 steps to 4.8e-4, then constant. `main` branched off at step 1,040,000 into a cooldown of the form 1 − √(fraction of the cooldown) to 1e-6 over 266,000 steps; `epoch3` kept the constant rate until step 1,560,000 and then cooled down the same way over 399,000 steps |
| Precision | bfloat16 compute with float32 parameters, optimizer state and logits; the attention softmax in float32 and a z-loss of 1e-4 on the output logits |
| Non-finite gradients | none: no step was skipped in either revision |
| Sequence length | 1,024 tokens; longer documents were split into pieces, not truncated |
| Code | [github.com/yhavinga/mbert-jax](https://github.com/yhavinga/mbert-jax), branch `t3` (`scripts/train_minimal.py`; protocol in `experiments/t3/protocol.md`) |

Estimated training compute (6 × parameters × tokens): about 3.1·10^20 FLOP for `main` and 4.6·10^20 FLOP for
`epoch3`, well below the indicative threshold of 10^23 FLOP in the European Commission's guidelines on general-purpose
AI models.

## Evaluation

All models below went through the same fine-tuning and evaluation code with the same data splits, seeds and
hyperparameters; nothing was tuned per model. Each fine-tuned number is the mean over five seeds (42–46; the POS
tasks three seeds, 42–44) with the range (max − min) in brackets, in percentage points, on the test split after the
last epoch (no early stopping, no checkpoint selection).

| Task | Metric | dmbert-317m-culturax `main` | dmbert-317m-culturax `epoch3` | dmbert-230m-culturax |
|---|---|---:|---:|---:|
| DBRD, 1,024 tokens | accuracy | 96.69 [0.85] | 96.45 [0.66] | 96.12 [0.28] |
| DBRD, 512 tokens | accuracy | 96.58 [0.99] | 96.49 [1.09] | 95.95 [0.85] |
| SICK-NL | accuracy | 88.20 [1.17] | 88.52 [2.12] | 86.75 [2.22] |
| SQuAD-NL v1.1 | F1 | 86.69 [1.27] | 85.58 [0.79] | 84.41 [1.76] |
| SQuAD-NL v1.1 | exact match | 75.23 [0.93] | 73.61 [1.86] | 71.83 [3.72] |
| CoNLL-2002 | entity F1 | 93.63 [0.51] | 93.83 [0.70] | 91.80 [0.55] |
| POS, UD Dutch LassySmall | UPOS accuracy | 98.11 [0.06] | 98.15 [0.10] | 97.90 [0.26] |
| POS, UD Dutch Alpino | UPOS accuracy | 97.81 [0.46] | 97.83 [0.05] | 97.71 [0.52] |
| BLiMP-NL (zero-shot) | accuracy | 95.01 | 95.50 | 94.94 |

Compared with a rule fixed before the evaluation (a difference counts when it is larger than the larger seed range over
seeds 42–44 of the two models, and for BLiMP-NL larger than 0.5 points), both revisions are better than
dmbert-230m-culturax on SICK-NL, SQuAD-NL F1 and CoNLL-2002, `epoch3` also on BLiMP-NL, and neither is worse on any
task. Between the two revisions only SQuAD-NL F1 differs: `main` is higher.

DBRD at 1,024 tokens was fine-tuned with 6 sequences per chip and 8 accumulation steps for this model (12 and 4 for
dmbert-230m-culturax), because 12 sequences of 1,024 tokens did not fit in the memory of a v4 chip at 317M parameters;
the effective batch (192), learning rate and number of epochs are the same.

**Tasks and data.**

- **DBRD** ([van der Burgh & Verberne, 2019](https://arxiv.org/abs/1910.00896)): sentiment of book reviews, binary.
  Texts truncated from the left to 1,024 or 512 tokens (the end of a review is kept). 2,112 of the 2,224 test
  reviews are scored (whole evaluation batches).
- **SICK-NL** ([Wijnholds & Moortgat, 2021](https://aclanthology.org/2021.eacl-main.126/)): natural language
  inference, three classes, as a sentence pair. 4,864 of the 4,906 test pairs are scored.
- **SQuAD-NL v1.1** ([`GroNLP/squad-nl-v1.1`](https://huggingface.co/datasets/GroNLP/squad-nl-v1.1)): extractive
  question answering, answerable questions only, 1,183 test questions; windows of 384 tokens with a stride of 128;
  EM and F1 with the official SQuAD v1.1 normalization. This is not DUMB's SQuAD-NL v2.0.
- **CoNLL-2002** ([Tjong Kim Sang, 2002](https://aclanthology.org/W02-2024/)): named entity recognition on the Dutch
  data, trained on `ned.train` and tested on `ned.testb` (5,195 sentences, 3,941 entities); micro-averaged F1 over
  entities; label at each word's first token.
- **POS**: UPOS tagging on [UD Dutch LassySmall](https://github.com/UniversalDependencies/UD_Dutch-LassySmall) and
  [UD Dutch Alpino](https://github.com/UniversalDependencies/UD_Dutch-Alpino) (release 2.18), accuracy over all words
  of the test split, label at each word's first token.
- **BLiMP-NL** ([Suijkerbuijk et al., 2025](https://doi.org/10.34973/tj4p-y007)): 8,400 minimal pairs of 84
  paradigms, scored without fine-tuning with the masked-LM head (PLL-word-l2r of Kauf & Ivanova, 2023).

**Fine-tuning hyperparameters**, the same for every model:

| | DBRD, SICK-NL | SQuAD-NL, CoNLL-2002, POS |
|---|---|---|
| Epochs | 3 | 3 |
| Learning rate | 5e-5, constant (no warmup, no decay) | 5e-5, linear decay to 0, no warmup |
| Batch (examples per update) | DBRD 192, SICK-NL 256 | 32 |
| Optimizer | AdamW, weight decay 0.01 | AdamW, weight decay 0.01 |
| Max length | DBRD 1,024 or 512, SICK-NL 512 | SQuAD-NL 384 (stride 128), CoNLL-2002 and POS 512 |
| Precision | float32 | float32 |
| Head | the pretrained head transformation (dense, GELU, LayerNorm) on `<s>`, then a new linear classifier | the pretrained head transformation per token, then a new linear layer (start and end for SQuAD-NL) |

## Memorization test

Does the model reconstruct documents it was trained on better than comparable documents it never saw? The sample:
1,000 documents of this model's training data (drawn at random, without `hebban.nl`) and 1,000 documents of the
held-out set (the first 40,000 documents of `nl_part_00097`, which this model never saw), matched one to one on their
number of tokens (64 to 1,022 tokens). Each document is scored alone, in float32, with masks that depend only on the
document:

- **MLM**: 15% of the tokens masked as in pretraining, three mask seeds; the loss and the accuracy on the masked
  tokens;
- **span**: 16 consecutive tokens replaced by `<mask>` at a random position, three positions per document; the share
  of right tokens, and the share of spans whose 16 tokens are all right.

The difference training − held-out is the mean over the 1,000 matched pairs, with a 95% bootstrap interval in
brackets and a two-sided sign-flip permutation p-value.

| Model | Documents | MLM loss | MLM accuracy | span accuracy | spans all right |
|---|---|---:|---:|---:|---:|
| `main` | training data | 0.6607 | 0.8349 | 0.1916 | 0 of 3,000 |
| | held-out | 0.6751 | 0.8311 | 0.1916 | 2 of 3,000 |
| | difference | −0.0143 [−0.0422, +0.0139], p 0.31 | +0.0038 [−0.0019, +0.0092], p 0.18 | −0.0001 [−0.0075, +0.0070], p 0.99 | −0.0007 [−0.0017, 0], p 0.50 |
| `epoch3` | training data | 0.6427 | 0.8381 | 0.1931 | 0 of 3,000 |
| | held-out | 0.6545 | 0.8349 | 0.1936 | 3 of 3,000 |
| | difference | −0.0118 [−0.0388, +0.0153], p 0.39 | +0.0032 [−0.0024, +0.0087], p 0.25 | −0.0005 [−0.0078, +0.0067], p 0.89 | −0.0010 [−0.0023, 0], p 0.25 |
| dmbert-230m-culturax | both (trained on both) | 0.6974 / 0.7065 | 0.8278 / 0.8262 | 0.1866 / 0.1865 | 0 / 2 of 3,000 |
| | difference | −0.0092 [−0.0373, +0.0194], p 0.53 | +0.0016 [−0.0041, +0.0072], p 0.57 | +0.0000 [−0.0073, +0.0073], p 1.00 | −0.0007 [−0.0017, 0], p 0.49 |

For both revisions none of the four differences is distinguishable from chance: every 95% interval contains 0 and no
p-value is below 0.05, also after the third pass over the data. dmbert-230m-culturax trained on both groups of
documents (the held-out set was part of its training data), so its row shows what the test gives when both groups were
seen. The test covers 1,000 documents and these two kinds of reconstruction; it does not show that no training text
can be recovered from the model.

## Limitations

- Pretrained on sequences of at most 1,024 tokens. The rotary embeddings accept longer inputs, but the model has not
  been trained or evaluated on them.
- Trained on web text only (CulturaX: mC4 and OSCAR, both from Common Crawl). It reflects the content, opinions and
  biases of the Dutch web, and the corpus can contain personal information and text whose owners reserved it from
  text and data mining (see "Opt-outs" and "Personal data").
- Dutch only; other languages were not part of the training data.
- `hebban.nl` was excluded to keep DBRD out of the training data. We did not check the other evaluation sets for
  overlap with the training data.
- No evaluation of social bias or safety.

## License

Apache 2.0, for the model weights, configuration and tokenizer files in this repository. The tokenizer
`yhavinga/dutch-llama-tokenizer` is also Apache 2.0. The training data, CulturaX, follows the licences of mC4
([ODC-BY](https://opendatacommons.org/licenses/by/1-0/), with the [Common Crawl terms of
use](https://commoncrawl.org/terms-of-use)) and OSCAR (CC0 for the packaging; the texts belong to their authors).
The model does not generate text and does not redistribute the corpus.

## Acknowledgements

Research supported with Cloud TPUs from Google's [TPU Research Cloud (TRC)](https://sites.research.google/trc/about/).

## Citation

```bibtex
@misc{dmbert_317m_culturax,
  title  = {dmbert-317m-culturax: a Dutch ModernBERT encoder},
  author = {Yeb Havinga},
  year   = {2026},
  publisher = {Hugging Face},
  url    = {https://huggingface.co/yhavinga/dmbert-317m-culturax}
}
```
