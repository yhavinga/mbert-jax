# Ontwerp: extra Nederlandse evaluaties voor Dutch ModernBERT (span, token, grammatica)

Status: gebouwd en lokaal getest, 2026-11-08. Code in `github.com/yhavinga/mbert-jax` (`main`, oorspronkelijk code-commit `ae11478`). Protocol, vóór elk resultaat
vastgelegd: `experiments/dumb-extra/protocol.md`; commando's: `experiments/dumb-extra/commands.txt`.

Labels: **[gemeten]** = lokaal gemeten; **[code]** = in de code gelezen of gebouwd; **[lit]** = uit een bron;
**[keuze]** = eigen ontwerpkeuze.

## 1. Waarom

Alle modelvergelijkingen gebruikten tot nu toe twee DUMB-taken, DBRD en SICK-NL, allebei zinsclassificatie. Het
maskeringsbesluit ("15% losse tokens wint van een UL2-achtige mix van span-denoisers") rust op SICK-NL. Span-maskering
helpt volgens de literatuur vooral QA en span-taken. Daarom komen er taken op span-, token- en grammaticaniveau bij.

## 2. Taken en data

Alleen vrij downloadbare data, eenmalig vastgepind en als parquet opgeslagen in
`gs://t5-dutch-english-usc2/mbert/dumb-extra/data/`, met `manifest.json` (bron, revisie, licentie zoals de bron die
noemt, splits, groottes, sha256 per bestand) [code, `experiments/dumb-extra/stage_data.py`]. Uitsluitend
evaluatiedata, nooit pretrainingdata.

| taak | data en revisie | licentie (volgens de bron) | train / dev / test | maat |
|---|---|---|---|---|
| BLiMP-NL (zero-shot) | Radboud Data Repository, DOI 10.34973/tj4p-y007, versie 1; grote versie | CC BY-SA 4.0 | 8.400 paren, 84 paradigma's, 22 fenomenen | accuracy |
| `squadnl` | `GroNLP/squad-nl-v1.1` @ `7e1167c6` | cc-by-sa-4.0 (card) | 87.599 / 9.380 / 1.183 vragen | F1, EM |
| `conll2002` | CoNLL-2002 Nederlands; kopie teropa/nlp @ `f89bc5a1`, gelijk aan de gearchiveerde officiële bestanden | geen licentie genoemd; README: alleen onderzoek "in the context of the CoNLL-2002 shared task", niet commercieel | 15.806 / 2.895 / 5.195 zinnen | entity-F1 |
| `pos-lassysmall` | UD_Dutch-LassySmall, tag r2.18 | CC BY-SA 4.0 | 13.817 / 1.542 / 1.761 zinnen | UPOS-accuracy |
| `pos-alpino` | UD_Dutch-Alpino, tag r2.18 | CC BY-SA 4.0 | 12.289 / 718 / 596 zinnen | UPOS-accuracy |

[gemeten] alle aantallen hierboven; BLiMP-NL tegen de SHA256-lijst van de collectie gecontroleerd.

- **BLiMP-NL** (Suijkerbuijk et al. 2025, *Computational Linguistics* 51(4), https://aclanthology.org/2025.cl-4.6)
  [lit]: per paradigma 10 handgemaakte paren (de kleine versie) en 90 die met ChatGPT (GPT-3.5 Turbo) zijn gegenereerd
  en daarna met de hand gecontroleerd (paper, §3.3 en §8.3). Dat zijn evaluatiedata, geen trainingsdata; de regel
  "Claude en GPT genereren geen trainingsdata" geldt hier dus niet, maar het staat erbij. De uitkomst wordt ook apart
  gegeven voor de 840 handgemaakte en de 7.560 gegenereerde paren. In de grote versie wijken 51 zinnen van de
  handgemaakte items af van de kleine versie [gemeten]; de tekst van de grote versie telt.
- **SQuAD-NL**: DUMB gebruikt v2.0 (met onbeantwoordbare vragen) [code, `wietsedv/dumb` @ `2c0eba5`,
  `build.py`]; hier v1.1 zoals gevraagd, dus geen DUMB-getallen. De test-split is klein (1.183 vragen, handmatig
  nagelopen vertaling van XQuAD-documenten).
- **CoNLL-2002**: de licentietekst is een beperking die Yeb moet wegen als hij deze getallen publiek maakt.
- **Niet gedaan**: WiC-NL. DUMB bouwt het uit de DutchSemCor-annotaties (CC BY 3.0), maar die bevatten alleen
  token-id's; de zinnen komen uit SoNaR-500 (IvdNT-licentie, handmatige download) [code, `hf_datasets/dutch-sem-cor`].
  Daarmee valt WiC-NL onder de uitgesloten IvdNT-data. Ook niet: COPA-NL, DPR, DALC, Lassy Small, SoNaR.

## 3. Protocol (kort)

- **Fine-tunes** [keuze, protocol.md]: `scripts/dumb/finetune_extra.py`; seeds 42, 43, 44; LR 5e-5; 3 epochs; AdamW
  met weight decay 0,01 en float32 zoals `finetune.py`; lineaire decay naar 0 zonder warmup (Hugging Face-Trainer zoals
  DUMB). Update van 32 voorbeelden (DUMB's batch), als 8 per chip x 4 chips. QA: vensters van 384 tokens met
  doc-stride 128; tokentaken: label op het eerste sub-token van elk woord, max 512 tokens per rij. Rapportage op test
  met de toestand na de laatste epoch; dev alleen voor de log. Gemiddelde en [min-max] over de drie seeds.
- **BLiMP-NL**: geen fine-tuning, deterministisch, één score per model. PLL-word-l2r (Kauf en Ivanova 2023), zoals in
  het BLiMP-NL-paper (§5.2): per token de log-kans met dat token en de rest van zijn woord gemaskeerd. Woordgrenzen zoals
  BERT's basistokenisatie (spatie en leestekens), omdat deze tokenizer geen pre-tokenizer heeft: daarmee zou minicons
  een hele zin als één woord behandelen [gemeten]. 219.150 gemaskeerde kopieën per model, gepakt in rijen met segment-ids.
- **Modellen**: de zes 653k-modellen (S, mix, mixheads met kop 0, mC4, FineWeb-2 15%, FineWeb-2 mix) voor alles;
  voor BLiMP-NL ook de vijf anneals, de 2048-fase C1024, FLAN-arm F en de 300k-stappen van S en FineWeb-2. Alle 15
  paden bestaan (commit_success.txt) [gemeten].
- **Wat het beslist**: niets automatisch. De vraag: wint mix (of mixheads) van S op QA of NER met meer dan de grootste
  seed-range (verschil van gemiddelden > max(max-min) van beide)? `experiments/dumb-extra/summarize.py` rekent dat uit.

## 4. Waar de resultaten komen

- Fine-tunes: `gs://t5-dutch-english-usc2/mbert/dumb-extra/<taak>/<naam>--<taak>--seed<n>.json`, logs in
  `<taak>/logs/`; namen zoals in `masking/dumb` (`653000`, `mix-653000`, ...), zodat DBRD/SICK-NL ernaast passen.
- BLiMP-NL: `gs://t5-dutch-english-usc2/mbert/blimp-nl/<naam>.json` (totaal, per fenomeen, per paradigma, per paar).
- Samenvatting: `gs://t5-dutch-english-usc2/mbert/dumb-extra/summary.json` (commands.txt, stap 5).

## 5. Bevindingen tijdens het bouwen

- `yhavinga/dutch-llama-tokenizer` heeft `truncation_side: "left"` in zijn `tokenizer_config.json` [gemeten]. De
  DBRD-loader van `scripts/dumb/data.py` (`truncation=True, max_length=512`) houdt daardoor bij lange recensies de
  laatste 511 tokens, niet de eerste. Niet veranderd (die berekening is vastgepind in `tests/test_dumb_pinned.py`),
  wel relevant bij het lezen van DBRD@512 tegenover DBRD@1024/2048. De nieuwe tokentaken kappen niet af maar knippen
  te lange zinnen tussen woorden (CoNLL-2002: 4 zinnen in train, 1 in test) [code].
- Eén SQuAD-NL-trainvraag begint met 1.609 tokens witruimte; vragen worden links gestript, zoals `run_qa.py` doet
  [gemeten].
- BLiMP-NL kost ~1 minuut per model (17 modellen in 6 minuten op 4 workers), niet de geschatte 5–7 [gemeten].
- Uitslag (9 nov): mix verslaat 15% op SQuAD-NL en CoNLL-2002, mixheads op SQuAD-NL; 15% wint op BLiMP-NL en
  SICK-NL. Tabel en kanttekeningen in `docs/LEARNINGS.md`, "Extra evals".
- `tests/test_task_heads.py::test_sequence_classification_logits_and_loss_path` faalt al op `03cd832` met de
  VM-versies (jax 0.11): `jnp.clip(..., a_min=...)` in het mean-pooling-pad bestaat niet meer. Raakt deze taken niet
  (cls-pooling en token/span-koppen).
