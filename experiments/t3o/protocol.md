# T3o: T3's model op de opt-out-data van v2 — protocol

Vastgelegd op 1 december 2026, vóór elke stap op een worker. Opdracht van Yeb (1 dec): "hetzelfde model als T3, maar op
de fineweb2-opt-out-dataset"; akkoord met het voorstel (1.306.000 stappen, één run, mbert-corpus, naam bij publicatie
`yhavinga/dmbert-317m-fineweb2-optout`).

## Vragen

1. **Grootte bij de opt-out-data.** T3o tegen v2 (`yhavinga/dmbert-230m-fineweb2-optout`): dezelfde data, dezelfde
   tokens (1.306.000 stappen), een ander model (317M, 18 × 1152, met de fix van v3).
2. **Corpus bij 317M.** T3o tegen de T3-tak (`yhavinga/dmbert-317m-culturax`, `main`): hetzelfde model en schema, een
   ander corpus (opt-out-FineWeb-2 tegen CulturaX).

Geen van beide beslist over publicatie; publiceren alleen op Yebs woord.

## Model en recept: die van T3

Precies `experiments/t3/start_t3.sh` (protocol van T3, §3, §6 en §7): 18 lagen × 1152, 18 heads, GeGLU 2944, globale
attentie om de 3 lagen (317.106.304 parameters); tokenizer (a) (`scripts/build_tokenizer_v3.py`); `--attention-float32
--z-loss 1e-4 --nonfinite-diagnostics`; bf16; 8 per chip × 32 chips × 1024 tokens; AdamW, piek 4,8e-4 na 1.250
warmup-stappen; 15% losse tokens; `--url-blocklist hebban.nl`.

**Schema:** één run van 1.306.000 stappen, WSD met een 1-sqrt-cooldown over de laatste 266.000 stappen (vanaf 1.040.000)
naar 1e-6: het schema van de T3-tak en van v2. Geen tak, geen derde epoch (bij T3 hielp dat niet).

`experiments/t3o/start_t3o.sh` is `start_t3.sh` met alleen v2's data en de namen anders (`PRINT_RUN_SCRIPT=1`
toont het; het verschil met `start_v2.sh main` is precies vorm, tokenizer, fix en namen).

## Data: die van v2

De `kept/train` van `gs://t5-dutch-english-usc2/mbert/data/fineweb2-nl-optout` volgens v2's plan
(`final-v2/data/plan.json`, sha256 `0d7843fa…`): 100.687.582 documenten, ~73,4 mld tokens; ~2,2 passes bij 1.306.000
stappen. `t3o_run.sh` staget de shares opnieuw met v2's eigen code (`prepare_v2.sh` en `stage_optout.py` op
`43ec0ba`) en **eist** dat shares, overlap en blocklist-scan per worker gelijk zijn aan die van v2; anders `FAILED`.

**Held-out:** die van v2 (`kept/test` zonder wat ook in `kept/train` staat, 22.591 documenten, md5 `34a7f646…`).
**Memorisatiesteekproef:** die van v2 (`final-v2/memtest/memsample.parquet`, md5 `93305af1…`), zodat T3o en v2 op
dezelfde paren gemeten worden.

## Smoke-test, bewaking, precisie

Die van T3 (`t3_run.sh`, protocol van T3 §7 en §8): 300 stappen, een resume tot 400, de criteria van
`experiments/t3/smoke_reference.json` (verlies binnen 10%, staptijd, geheugen, geen overgeslagen stap, blocklist,
eval, resume), het stuk in float32, memtest en heldout op checkpoint 400. Daarna de bewaking van T3: bursts, stukken in
float32, NaN, herstarts na een reboot. `ckpt_keep` elke 100.000 plus 1.040.000 en 1.306.000.

## Evaluatie

`experiments/t3/eval_t3.sh` met amendement 1 en 2 van T3, `OUT=gs://t5-dutch-english-usc2/mbert/t3o`:
- T3o (`t3o-1306000`): 31 fine-tunes (seeds 42–46 op DBRD@1024, DBRD@512, SICK-NL, SQuAD-NL en CoNLL-2002, 42–44 op
  de POS-taken), BLiMP-NL, memtest, heldout;
- v2 (`v2-1306000`): seeds 45 en 46 van de vijf taken met vijf seeds (42–44 bestaan in `final-v2/`), in v2's vorm.
  DBRD@1024 draait daarbij 6 × 8 (amendement 2 van T3); v2's seeds 42–44 draaiden 12 × 4, dezelfde effectieve batch,
  zoals bij T2 in T3's evaluatie.
- De T3-tak (`t3-epoch2-1306000`) heeft alle seeds al in `mbert/t3/`.

## Beslisregel

Precies die van T3 (protocol van T3, §11, `decide_t3.py`), uitgevoerd door `experiments/t3o/decide_t3o.py`: per taak
het verschil van de gemiddelden over alle seeds; drempel = de grootste van de seed-ranges over 42–44 van beide armen en
de ruis |A − A2| van de ablatie (DBRD@1024 die van DBRD@512; BLiMP-NL minstens 0,5 punt); "beter"/"slechter" strikt
boven de drempel, anders "gelijk". Oordeel op DBRD@1024 en SICK-NL (`decide.primary_rule`): "schaadt" als X op een van
beide slechter is; anders "helpt" als X op SICK-NL beter is; anders "geen verschil". Extra taken: DBRD@512, SQuAD-NL F1,
CoNLL-2002 F1, POS LassySmall, POS Alpino, BLiMP-NL.

- **Vraag 1:** T3o − v2. "helpt": 317M is op de opt-out-data beter dan 230M.
- **Vraag 2:** T3o − T3-tak. "helpt": op de opt-out-data beter dan op CulturaX; "schaadt": slechter.

Memorisatietest en held-out-evals worden gerapporteerd en beslissen niet mee.

## Rekentijd

T3's tak: 0,308 s per stap → 1.306.000 stappen ≈ 4,7 dagen op de v4-32 mbert-corpus; data stagen ~1 uur; evaluatie
~2 uur.
