# Dutch ModernBERT: wat we geleerd hebben

Logboek van de Dutch ModernBERT (`dmbert`)-experimenten op de TRC-TPU's (project `t5-dutch-english`), bijgehouden sinds 2026-10-30.

## Waar alles staat

| wat | waar |
|---|---|
| code | `github.com/yhavinga/mbert-jax` (`main`, plus tags `exp/anneal`, `exp/mix-heads`, `exp/flan-decay` voor de niet-opgenomen ablaties) |
|---|---|
| code | `github.com/yhavinga/mbert-jax` (publiek). Branches: `main` (`cabf5d4`), `masking-variants` (`dcaa042`), `token-counts`, `phase2048` (`54f05bf`), `corpus-runs` (`019a9ef`), `anneal` (`88544c8`), `mix-heads` (`7bbdb60`) |
| runs, checkpoints, logs | `gs://t5-dutch-english-usc2/mbert/<run>/` (`ckpt/` houdt de laatste 3, `ckpt_keep/` elk 100.000e en 653000, `logs/`, `tracking/` met de Trackio-DB) |
| DUMB-uitslagen | `gs://t5-dutch-english-usc2/mbert/masking/dumb/` (`<stap>--<taak>--seed<n>.json`, `mix-<stap>--...`, `summary-final.json`, `lrsweep/` op v6e, `lrsweep-v4/`) |
| tokentelling | `gs://t5-dutch-english-usc2/mbert/token-counts/summary.json` |
| 2048-fase | `gs://t5-dutch-english-usc2/mbert/phase2048/` (`protocol.md` met amendement 1, `scripts/`) |
| corpusruns | `gs://t5-dutch-english-usc2/mbert/corpus-runs/scripts/` (`commands.txt`, setup/start per corpus, `dumb_mix_v6e.sh`) |
| anneal | `gs://t5-dutch-english-usc2/mbert/anneal/scripts/start_anneal.sh` |
| ontwerpen | `docs/designs/` (`dumb-extra.md`, `flan-decay.md`) en `experiments/*/protocol.md` |

## Vaste opzet

- Model: ModernBERT 230M, 22 lagen, hidden 1024, 16 heads, intermediate 1536, globale attention elke 3e laag, lokaal
  venster 128, RoPE 160k globaal / 10k lokaal; tokenizer `yhavinga/dutch-llama-tokenizer` (vocab 32.128). De decoder
  is gekoppeld aan de embedding-matrix; de MLM-head is een dense-laag met norm (~1M parameters).
- Training: v4-32 (16 chips, 4 hosts), 8 per chip, `--max-length 1024`, packing, lange documenten opgeknipt in stukken
  van 1024 (niet afgekapt), cosine LR 4,8e-4 → 1e-6, warmup 1.250, 653.000 stappen, bf16 met clipping op 1,0.
- Een stap = 128 × 1.024 = 131.072 plekken, waarvan 94,6% echte tokens (~124.000). 653.000 stappen = ~81 mld tokens
  = precies één epoch CulturaX-nl. Tempo ~0,25 s per stap inclusief checkpoints: ~46 uur per run.
- Held-out eval: `nl_part_00097_first40000.parquet` uit CulturaX (md5 `b2f579a8…`), altijd 15% losse tokens met vaste
  masks. **Let op (20 nov):** in de eindrun T2 (`final-culturax-230m`) zat deze slice wél in de trainingsdata;
  T2's EVAL-curve meet dus geziene tekst. Die eval bevoordeelt 15%-maskering en CulturaX, en zegt daarom weinig over welk model beter is.
- DUMB, vast protocol: DBRD en SICK-NL, `--max-length 512`, 3 epochs, LR 2e-5, seeds 42/43/44, `test_accuracy` na epoch 3.
  `finetune.py` houdt de LR constant (geen warmup, geen decay); update 192 (DBRD) en 256 (SICK-NL). De tokenizer kapt
  van links af (`truncation_side: left`): bij DBRD@512 blijven van een lange recensie de laatste 511 tokens over, niet
  de eerste (gevonden 8 nov; bij elk model gelijk, dus de vergelijkingen blijven geldig).
  De modelkaarten gebruiken een ander, getuned protocol; vóór publicatie ook daarmee meten.

## De vier oude modellen zijn op één chip getraind (2026-10-30)

De gepubliceerde `dmbert-*`-modellen draaiden op een v4-32, maar alleen chip 0 rekende (batch 8, geen gradient-sync;
plain `jit` op host-lokale arrays). De gewichten zijn geldig, de trainingsbeschrijving op de kaarten klopt niet.
Opgelost in `multihost-global-arrays` (globale arrays, 5,46× sneller end-to-end). Kaarten en TRC-tekst nog corrigeren,
met akkoord van Yeb.

## Runs

| run | corpus | masking | stappen | DUMB DBRD / SICK-NL test | stand |
|---|---|---|---|---|---|
| `culturax-nl-230m-chunk1024` | CulturaX-nl | 15% losse tokens | 653.000 | **95,33 / 84,90** | klaar 2026-11-02 |
| `culturax-nl-230m-chunk1024-mix` | CulturaX-nl | mix (8 denoisers) | 653.000 | 95,86 / 80,76 | klaar 2026-11-04 |
| `culturax-nl-230m-chunk1024-mask30` | CulturaX-nl | 30% losse tokens | 100.000 | 92,20 / 72,31 (100k) | gestopt na proef |
| `fineweb2-nl-230m-chunk1024-mix` | FineWeb-2 nld_Latn | mix | 653.000 | 95,90 / 81,69 | klaar 2026-11-04 19:41 |
| `fineweb2-nl-230m-chunk1024` | FineWeb-2 nld_Latn | 15% | 653.000 | 95,20 / 82,81 | klaar 2026-11-08 09:26 |
| `culturax-nl-230m-chunk1024-mixheads` | CulturaX-nl | mix, `--mix-heads rate2` | 653.000 | 96,16 / 81,15 (head 0) | klaar 2026-11-06 19:56 |
| `fineweb2-nl-230m-chunk1024-rh3` | FineWeb-2 met rehydration (gewogen selectie) | 15% | 300.000 | 93,36 / 71,66 (300k) | klaar 2026-11-09 05:17 |
| `culturax-gptnl-nl-230m-chunk1024` | 70% CulturaX + 30% GPT-NL | 15% | 300.000 | — | gestart 2026-11-09 06:15 |
| `mc4-nl-230m-chunk1024-mix` | mc4_nl_cleaned full | mix | 20.000 | — | gestopt, vervangen door 15% |
| `mc4-nl-230m-chunk1024` | mc4_nl_cleaned full | 15% | 653.000 | 95,94 / 82,78 | klaar 2026-11-06 15:04; vanaf 70.000 in float32 na NaN's in bf16 (71.900, 75.900) |
| oud `dmbert-230m-culturax` (één chip) | CulturaX-nl | 15% | — | 94,57 / 80,24 (vast protocol) | gepubliceerd |

## Bevindingen

### Maskering: mix leert sneller, maar eindigt slechter op SICK-NL

| stap | 15% | mix | mix − 15% (DBRD / SICK-NL) |
|---|---|---|---|
| 100.000 | 90,23 / 67,16 | 93,32 / 74,41 | +3,09 / +7,25 |
| 300.000 | 93,09 / 76,85 | 94,08 / 76,61 | +0,99 / −0,24 |
| 653.000 | 95,33 / 84,90 | 95,86 / 80,76 | +0,53 / **−4,14** |

- Mix = acht denoisers in UL2-stijl per gepackt segment, met één gedeelde LM head. 71% van de gemaskeerde tokens komt
  uit de denoisers met 50% masking; losse tokens op 15% zijn maar 7%.
- Mix leert SICK-NL trager in het vaste protocol: val na epoch 2 73,0 tegen 84,8, en na epoch 3 nog stijgend.
- mask30 ging in bf16 op NaN (stap 85.800); vanaf 85.000 in float32 afgemaakt tot 100.000. Mix bleef stabiel in bf16.

### Aparte heads redden mix niet (2026-11-06)

DUMB test, 3 seeds, vast protocol; mixheads met head 0 (`EXPORT_HEAD=0`).

| stap | mix, gedeelde head | mixheads (rate2) | 15% |
|---|---|---|---|
| 100k | 93,32 / 74,41 | 93,29 / 73,25 | 90,23 / 67,16 |
| 300k | 94,08 / 76,61 | 94,62 / 75,16 | 93,09 / 76,85 |
| 653k | 95,86 / 80,76 | **96,16** [95,88–96,35] / 81,15 [78,60–82,96] | 95,33 / **84,90** |

- Mixheads tegen mix: op elke stap binnen elkaars seed-range (DBRD −0,03 / +0,54 / +0,30; SICK-NL −1,16 / −1,45 /
  +0,39). Een aparte head per maskeerniveau verandert hier niets; het voordeel uit UltraBERT (89,4 tegen 88,9 GLUE)
  komt niet terug. Ook de held-out-eval was de hele run gelijk (650k: 0,8419 tegen 0,8421).
- Het SICK-NL-verlies van mix tegen 15% blijft: −3,75 punt op 653k. Op DBRD zijn beide mix-varianten beter dan 15%
  (+0,53 en +0,83).
- Conclusie voor de maskering: 15% losse tokens blijft de keuze voor classificatie van zinsparen; de mix-varianten
  winnen alleen op DBRD, en dat met minder dan een punt.

### Fine-tune-LR op SICK-NL: hoger is beter, mix blijft achter (2026-11-04)

SICK-NL test, 3 seeds (mix bij 8e-6: 2 seeds), beide CulturaX-modellen op 653k, verder het vaste protocol:

| LR | 15% | mix | mix − 15% |
|---|---|---|---|
| 8e-6 | 82,35 [82,07–82,61] | 71,57 [68,63–74,51] | −10,78 |
| 2e-5 (protocol) | 84,90 [84,40–85,38] | 80,70 [79,07–81,97] | −4,20 |
| 5e-5 | **86,20** [86,02–86,49] | 82,67 [79,83–84,54] | −3,53 |
| 1e-4 | 85,99 [85,86–86,25] | — | — |

- Het verlies van mix op SICK-NL komt niet door een te lage fine-tune-LR: bij 5e-5 is het gat nog 3,5 punt.
- Beide modellen worden beter met een hogere LR; het vaste protocol (2e-5) zit voor beide onder het optimum. Lagere LR
  zoals bij UltraBERT helpt hier niet.
- 1e-4 (2026-11-07) geeft voor 15% 85,99, binnen de range van 5e-5: het optimum ligt tussen 5e-5 en 1e-4, en de
  curve is daar vlak.
- De anneal B (S + 20k bij 10%) haalt bij 1e-4 86,45 [86,25–86,60], +0,46 boven S bij dezelfde LR; de ranges raken
  elkaar op 86,25. Bij 2e-5 was B gelijk aan S (−0,06). C bij 1e-4 is niet gemeten, dus of dit van de extra stappen
  of van de lagere masking komt, is niet te scheiden. Zwak signaal.
- Hardware maakt niets uit: 15% bij 2e-5 per v4-worker geeft exact de uitslagen van de v4-8 (84,93 / 84,40 / 85,38),
  mix bij 2e-5 op v4 80,70 tegen 80,76 op v6e, 15% bij 8e-6 op v4 82,35 tegen 82,37 op v6e. Het voorbehoud bij de
  mix-meting op v6e vervalt daarmee.
- Duur: per worker kost de eerste fine-tune bij een nieuwe LR ~47 min compileren (elke batchlengte een nieuwe vorm),
  de volgende seeds bij dezelfde LR 3–4 min. Een nieuw checkpoint bij dezelfde LR hergebruikt de cache.
- Uitslagen: `gs://t5-dutch-english-usc2/mbert/masking/dumb/lrsweep-v4/` (v4) en `lrsweep/` (v6e).

### NaN in bf16 hangt aan de data

- mask30 op stap 85.800 (CulturaX, 30%); `mc4-nl-230m-chunk1024` (mC4, 15%) op stap 71.900 en, na een float32-brug
  70.000 → 75.000, opnieuw op 75.900. De vier andere runs (CulturaX 15% en mix, FineWeb-2-mix) bleven 653.000
  stappen eindig.
- Abrupt: 50 stappen ervoor grad 0,22–0,24 en loss ~1,08, geen oplopende spikes. Een hervatting van mask30 vanaf
  hetzelfde checkpoint in bf16 gaf de NaN op exact dezelfde stap (de data-hervatting is exact); in float32 liep hij
  door. Geen toevallige hardwarefout dus. Bij mC4 kwam de tweede NaN op andere data: niet één slechte batch, het model
  is in bf16 kwetsbaar geworden. Oorzaak niet onderzocht. Vermoedelijk een elementwise-operatie (softmax, norm,
  residual): matmuls rekenen op TPU ook bij float32-compute standaard met bf16-passes, en float32 kost maar ~13%.
- Clipping op 1,0 helpt niet: één NaN maakt de globale norm NaN en daarmee alle gewichten.
- Herstel: `nan_guard.sh` stopt de trainer voordat de checkpointrotatie gezonde checkpoints weggooit; dan hervatten
  vanaf het laatste gezonde checkpoint met `COMPUTE_DTYPE=float32` (`start_mc4.sh`, corpus-runs `9faf24b`). Een korte
  brug terug naar bf16 werkte bij mC4 niet; de rest van de mC4-run loopt daarom vanaf 75.000 in float32 (0,283 s per
  stap tegen ~0,25 in bf16, ~5 uur extra). De precisie verschilt daarmee van de CulturaX- en FineWeb-2-runs.
- Voor een eindrun: `optax.apply_if_finite` om de optimizer, zodat een stap met niet-eindige gradiënten wordt
  overgeslagen in plaats van het model te vergiftigen; bij eindige stappen verandert het niets.
- Train-accuracy van mix (~46%) is niet te vergelijken met die van 15% (~77%): andere taak. Vergelijk op de eval of DUMB.
- Mix op 300k en 653k is op een v6e gemeten, de 15%-run op een v4-8; de LR-sweep toont dat die hardware niets uitmaakt.

### Corpora op DUMB: bij 15% wint CulturaX op SICK-NL van FineWeb-2 en mC4; bij mix geen verschil (2026-11-06/08)

DUMB test, 3 seeds, vast protocol, gemiddelde [min–max]; alles op v4 behalve CulturaX-mix (v6e, zie de LR-sweep:
hardware maakt niets uit).

| model | stap | DBRD | SICK-NL |
|---|---|---|---|
| CulturaX-mix | 653k | 95,86 [95,41–96,12] | 80,76 [79,15–82,09] |
| FineWeb-2-mix | 653k | 95,90 [95,79–96,02] | 81,69 [80,35–82,83] |
| CulturaX 15% | 100k | 90,23 [89,77–91,05] | 67,16 [66,41–68,11] |
| mC4 15% | 100k | 90,88 [90,58–91,15] | 61,47 [60,40–62,89] |
| FineWeb-2 15% | 100k | 89,52 [89,35–89,82] | 64,43 [63,53–64,99] |
| FineWeb-2 15% | 200k | 90,94 [90,81–91,05] | 67,35 [66,22–67,91] |
| CulturaX 15% | 300k | 93,09 [92,71–93,42] | 76,85 [76,09–77,61] |
| mC4 15% | 300k | 93,24 [92,52–94,13] | 72,39 [71,28–73,31] |
| FineWeb-2 15% | 300k | 91,84 [91,52–92,33] | 75,05 [74,69–75,39] |
| CulturaX 15% | 653k | 95,33 [95,08–95,50] | 84,90 [84,40–85,38] |
| mC4 15% | 653k | **95,94** [95,79–96,07] | 82,78 [80,72–83,84] |
| FineWeb-2 15% | 653k | 95,20 [94,46–95,69] | 82,81 [81,00–84,00] |

- FineWeb-2 tegen CulturaX (mix): +0,04 DBRD, +0,93 SICK-NL, binnen elkaars seed-range. Bij dit budget geen verschil.
- mC4 tegen CulturaX (15%): op DBRD beter op 653k (+0,61, buiten CulturaX' range), op SICK-NL slechter op elke stap
  (−5,69, −4,46, −2,12; het gat krimpt). mC4 is 2,21 epochs in 653k stappen (herhaling), en liep vanaf 70.000 in
  float32; beide verschillen met de CulturaX-run. Bij DBRD@1024 is de DBRD-winst van mC4 weg (95,98 tegen 96,12,
  zie DBRD@1024); wat overblijft is het verlies op SICK-NL.
- FineWeb-2 met 15% ligt tot 300k achter op CulturaX met 15% (2026-11-07): op 100k −0,71 / −2,73, op 300k −1,25 /
  −1,80 (DBRD / SICK-NL); op 300k beide buiten elkaars seed-range. Beide corpora zijn dan nog onder één epoch
  (FineWeb-2 0,36, CulturaX 0,46), dus herhaling verklaart het niet. Bij mix was FineWeb-2 op 653k gelijk aan
  CulturaX; of het gat bij 15% blijft, toont het eindcheckpoint (~8 nov 10:00).
- FineWeb-2 15% op 653k (8 nov 09:57): 95,20 / 82,81, tegen CulturaX −0,13 / **−2,09**. Op SICK-NL ligt het
  hoogste seed van FineWeb-2 (84,00) onder het laagste van CulturaX (84,40). Het gat blijft dus, en FineWeb-2 komt bij
  15% uit op hetzelfde SICK-NL als mC4 (82,78). Bij 15% is CulturaX het beste corpus van de drie; bij mix lagen
  CulturaX en FineWeb-2 gelijk, op een lager niveau. FineWeb-2 bij LR 5e-5, DBRD@1024 en de rehydration-proef volgen.

### FineWeb-2 met rehydration: beter op DBRD, slechter op SICK-NL; volgens de regel "schaadt" (2026-11-09)

R = `fineweb2-nl-230m-chunk1024-rh3`: het recept van FineWeb-2 15% op de gerehydrateerde share (gewogen selectie, kans
w/3), tot stap 300.000 (8 nov 10:06 – 9 nov 05:17). Protocol `gs://t5-dutch-english-usc2/mbert/rehydration/protocol.md`.
DUMB, vast protocol, 3 seeds, exact op k/n gerekend:

| model @300k | DBRD | SICK-NL |
|---|---|---|
| R: FineWeb-2 met rehydration | **93,36** [93,32–93,37] | 71,66 [70,97–72,22] |
| F: FineWeb-2 | 91,84 [91,52–92,33] | 75,05 [74,69–75,39] |
| X: CulturaX | 93,09 [92,71–93,42] | **76,85** [76,09–77,61] |

- R tegen F: DBRD +1,52 (drempel 0,80, de range van F), SICK-NL −3,39 (drempel 1,25, de range van R). Uitkomst:
  **schaadt** (schade gaat in de regel voor; de winst op DBRD telt daarna niet meer).
- R tegen X: DBRD +0,27 (binnen 0,71), SICK-NL −5,19 (buiten 1,52).
- Rehydration maakt het model beter op DBRD en slechter op SICK-NL, en op SICK-NL valt R zelfs onder gewoon FineWeb-2.
  Waarom is niet onderzocht.
- DBRD@1024 (9 nov 06:14, `gs://…/mbert/dbrd1024/dumb/`): R 93,26 [93,23–93,28], F 91,73 [91,52–91,86], X 92,99
  [92,23–93,70]. Hetzelfde beeld als bij 512: R +1,53 op F, gelijk aan X. Op stap 300.000 helpt het venster van 1024
  bij geen van de drie (−0,09 tot −0,11), anders dan op 653k (S +0,79).
- Volgens de regel geen reden voor rehydration in de eindrun (het besluit is aan Yeb); CulturaX blijft het corpus met
  het beste SICK-NL.

### CulturaX + GPT-NL (G): volgens de regel "geen verschil", nominaal slechter op SICK-NL (2026-11-10)

G = `culturax-gptnl-nl-230m-chunk1024`: 70% CulturaX + 30% GPT-NL, 15% maskering, tot stap 300.000 (9 nov 06:15 –
10 nov 01:05). Protocol `experiments/gptnl/protocol.md`, beslissing met `decide_g.py` (gptnl-mix `a7c2a57`), exact op
k/n. DUMB, vast protocol, 3 seeds:

| model @300k | DBRD | SICK-NL |
|---|---|---|
| G: CulturaX + GPT-NL | 93,02 [92,47–93,70] | 74,22 [72,62–76,09] |
| X: CulturaX | 93,09 [92,71–93,42] | **76,85** [76,09–77,61] |
| F: FineWeb-2 | 91,84 [91,52–92,33] | 75,05 [74,69–75,39] |
| R: FineWeb-2 met rehydration | 93,36 [93,32–93,37] | 71,66 [70,97–72,22] |

- **G tegen X:** DBRD −0,06 (drempel 1,23), SICK-NL −2,63 (drempel 3,48, de range van G). Uitkomst: **geen
  verschil**.
- **De drempel is ruim omdat G's seeds op SICK-NL ver uiteenliggen:** 72,62 / 76,09 / 73,95. Nominaal ligt G 2,6 punt
  onder X, en G's hoogste seed (76,09) is X's laagste. Een zwak, ongunstig signaal.
- **Tegen F en R** (alleen gerapporteerd): geen verschil.
- **DBRD@1024** (secundair, 01:37): G 92,66 [92,05–93,75], tegen X 92,99, F 91,73, R 93,26. Binnen de ranges.
- **Extra evals** (10 nov 02:25, `gs://…/mbert/dumb-extra/summary-300k-cxgptnl.json`), G tegen X met de regel van
  dumb-extra:

  | taak | G | X | verschil | grootste range | uitkomst |
  |---|---|---|---|---|---|
  | SQuAD-NL F1 | 79,72 | 79,00 | +0,72 | 0,41 | **G beter** |
  | CoNLL-2002 F1 | 85,47 | 85,66 | −0,20 | 1,12 | gelijk |
  | POS Alpino | 96,80 | 97,14 | −0,33 | 0,52 | gelijk |
  | POS LassySmall | 97,06 | 97,02 | +0,03 | 0,18 | gelijk |
  | BLiMP-NL | 92,10 | 92,86 | −0,76 | drempel 0,5 | **G slechter** |

- **Beslissing over de eindrun** (10 nov 02:27, door Claude namens Yeb, met de vooraf vastgelegde regel uit "Open"):
  DUMB "geen verschil", één extra eval beter (SQuAD-NL) en één slechter (BLiMP-NL). Volgens regel (3) daarom
  **zonder GPT-NL**: de eindrun traint op CulturaX (variant (a), `final_run_gptnl.txt` = `culturax`).
- Kanttekening: SQuAD-NL wint 0,7 punt, maar SICK-NL ligt nominaal 2,6 punt lager en BLiMP-NL 0,8 punt. Met
  rehydration (R) deelt G alleen het lagere SICK-NL. R was op BLiMP-NL juist beter (93,12) en op SQuAD-NL gelijk;
  G is op BLiMP-NL slechter en op SQuAD-NL beter. (Gecorrigeerd 10 nov 08:10: eerder stond hier dat het beeld op
  dat van R leek.)

### Corpora: tokentelling (2026-11-02)

| corpus | docs | tokens | stappen per epoch | epochs bij 653k | tokens in docs > 1.024 / > 2.048 |
|---|---|---|---|---|---|
| CulturaX-nl (6a8734bc) | 117.392.666 | 80,7 mld | 652.905 | 1,00 | 52% / 29% |
| FineWeb-2 nld_Latn (af9c1333) | 147.301.270 | 103,3 mld | 831.635 | 0,79 | 54% / 35% |
| mc4_nl_cleaned full (187180b6) | 64.545.895 | 36,5 mld | 295.506 | 2,21 | 40% / 19% |

- FineWeb-2 is 190 GB parquet in 45 bestanden; per host ~37 GB na staging in blokken van 1.000 rijen (bestanden
  per stuk verdelen gaf 4,4% meer tokens op de laatste host). mC4 is json.gz, omgezet naar parquet, ~13 GB per host.
- Eval-loss op de CulturaX-held-out: CulturaX-mix steeds ~0,08 lager dan FineWeb-2-mix bij dezelfde stap; dat is
  domein en preprocessing (extractie, witruimte, PII-placeholders), geen kwaliteitsoordeel.

### DBRD-lengtes (onze tokenizer)

Boven 512 tokens: 23,6%; boven 1.024: 2,6% (58 van 2.224 test); boven 2.048: 0,18%. DBRD@2048 kan dus weinig winst
tonen; daarom beslist bij de 2048-fase ook de gepaarde venster-eval (amendement 1).

### 2048-fase: "2048 schaadt" volgens de vooraf vastgelegde regel (2026-11-07)

S = `culturax-nl-230m-chunk1024` @653k (15%); C = S + 20.000 stappen bij 1024, L = S + 20.000 stappen bij 2048,
gelijke tokens per stap; gedraaid op mbert-corpus 6–7 nov (`decision-u15.json` in `gs://…/mbert/phase2048/`).

DUMB test, 3 seeds, gemiddelde (seed-range):

| model | DBRD@512 | DBRD@1024 | DBRD@2048 | SICK-NL@512 |
|---|---|---|---|---|
| S | 95,33 (0,43) | **96,12** (0,43) | 96,01 (0,47) | 84,90 (0,99) |
| C | **95,75** (0,33) | 95,88 (0,24) | 95,91 (0,47) | **85,03** (0,97) |
| L | 95,28 (0,47) | 95,49 (0,33) | 95,60 (0,09) | 84,92 (1,19) |

Window-eval (held-out, 15% losse tokens, verlies): lange documenten bij venster 1024 → 2048: S 0,817 → 0,801,
C 0,823 → 0,806, L 0,825 → **0,796**; posities 1024–2047: S 0,824, C 0,830, L **0,815**.

- Besluit (`decide.py`, amendement 1): **2048 schaadt**. L gebruikt de lange context wel (de gepaarde venster-test
  slaagt), maar ligt op DBRD@512 0,47 onder C, meer dan C's seed-range (0,33); schade gaat in de regel vóór.
- L wint ook op DBRD@2048 niet van C (95,60 tegen 95,91).
- S is het best op lange DBRD-invoer (96,12 bij 1024): een langer fine-tune-venster helpt al zonder 2048-training.
- C tegen S: 20.000 extra stappen bij 1024 (opnieuw opgewarmde LR) helpen DBRD@512 (+0,42) en SICK-NL niet
  meetbaar (+0,13); op de held-out-eval is C iets slechter dan S.
- Gevolg voor een eindrun: geen 2048-fase; DBRD met `--max-length 1024` fine-tunen is een gratis winst (+0,79).

### Anneal naar lage masking: geen winst boven extra stappen bij 15%, ook niet lang; redt mix niet (2026-11-07/08)

Start + 20.000 stappen CulturaX met 10% losse tokens (warmup 1.000 naar 1e-4, cosine naar 1e-6), met het schema en de
data van arm C uit de 2048-fase; C is dus de controle met 15%. DUMB, 3 seeds, vast protocol (DBRD@512).

| model | DBRD | SICK-NL |
|---|---|---|
| S: 15% @653k | 95,33 [95,08–95,50] | 84,90 [84,40–85,38] |
| C: S + 20k bij 15% | 95,75 [95,55–95,88] | **85,03** |
| B: S + 20k bij 10% | **96,16** [96,12–96,26] | 84,84 [84,15–85,44] |
| W: S + 20k bij 5% | 95,69 [95,64–95,79] | 84,91 [84,17–85,63] |
| S + 65,3k bij 10% | 95,88 [95,74–96,02] | 85,31 [84,77–85,69] |
| S + 65,3k bij 5% | 96,12 [96,12–96,12] | 85,50 [85,28–85,83] |
| C65: S + 65,3k bij 15% (controle) | 95,88 [95,69–95,98] | 85,05 [84,31–85,77] |
| mix @653k | 95,86 [95,41–96,12] | 80,76 [79,15–82,09] |
| A: mix + 20k bij 10% | 95,80 [95,69–95,93] | 80,75 [79,09–82,07] |

- B tegen S: +0,83 op DBRD, buiten de seed-range; SICK-NL gelijk. Ongeveer de helft komt van de extra stappen zelf
  (C − S = +0,42), de andere helft van de lagere masking (B − C = +0,41, net buiten C's range van 0,33).
- W tegen C: −0,06 op DBRD, SICK-NL gelijk. 5% voegt boven de extra stappen niets toe, 10% wel (B − W = +0,47,
  ranges gescheiden). Lager is dus niet steeds beter; van de twee is 10% het betere eindniveau. W is ook arm W, de
  controle van de FLAN-proef.
- De lange anneal bij 10% (65.300 stappen, 10% van de run; 7 nov) tegen S: +0,55 op DBRD (buiten S' range van 0,42),
  +0,41 op SICK-NL (binnen S' range van 0,98); tegen B (20k bij 10%) −0,28 op DBRD en +0,47 op SICK-NL. Langer annealen geeft dus
  geen duidelijke extra winst.
- De lange anneal bij 5% (8 nov 01:25): 96,12 / 85,50, tegen S +0,79 / +0,60. Op DBRD haalden de drie seeds
  toevallig elk 2.030 van de 2.112 (test-loss en val-accuracy verschillen per seed). Bij 20.000 stappen was 10% beter
  dan 5% op DBRD, bij 65.300 is het andersom; die omkering wijst op ruis van een paar tienden. Of de lange anneals
  meer doen dan extra stappen, toont de controle bij 15% (65.300 stappen, 8 nov ~09:30).
- De controle C65 (S + 65,3k bij 15%, 8 nov 07:56): 95,88 / 85,05. Tegen C65: 10% 0,00 / +0,26, 5% +0,24 / +0,45,
  alles binnen C65's ranges (0,29 / 1,46). Bij fine-tune-LR 5e-5: C65 96,21 / 86,01, 10% 95,79 / 86,41, 5% 96,10 /
  86,28, en S zelf 96,37 / 86,20. De lage masking in een lange anneal voegt dus niets toe boven de extra stappen, en
  bij LR 5e-5 voegen ook de extra stappen niets toe aan S.
- Conclusie over de decay: bij 20.000 en bij 65.300 stappen, bij LR 2e-5 en 5e-5 en bij DBRD@1024 geen meetbare winst
  van een anneal naar 10% of 5%. Voor de eindrun is geen aparte decay naar lage masking nodig.
- A tegen mix: op beide taken gelijk. 20.000 stappen met lage masking redden het SICK-NL-verlies van mix niet; dat
  zit dieper in het model dan in de laatste fase.
- Bij DBRD@1024 verdwijnt de winst van B (zie hieronder): B 95,99 tegen S 96,12. Wat van de anneal overblijft, is
  DBRD@512 en een zwak signaal op SICK-NL bij LR 1e-4. Of een decay naar 10% in de eindrun hoort, is daarmee open;
  de lange anneals met hun controle bij 15% en de fine-tunes bij LR 5e-5 (8 nov) moeten het beslissen.

### DBRD@1024: de verschillen van DBRD@512 verdwijnen (2026-11-07)

DUMB test, DBRD fine-tuned met `--max-length 1024` (dumb_phase.sh van de 2048-fase, verder het vaste protocol),
3 seeds; de 512-kolom uit de tabellen hierboven.

| model | DBRD@512 | DBRD@1024 | 1024 − 512 |
|---|---|---|---|
| S: CulturaX 15% @653k | 95,33 | **96,12** [95,88–96,31] | +0,79 |
| C: S + 20k bij 15% | 95,75 | 95,88 [95,74–95,98] | +0,13 |
| L: S + 20k bij 2048 | 95,28 | 95,49 [95,31–95,64] | +0,21 |
| B: S + 20k bij 10% | 96,16 | 95,99 [95,93–96,07] | −0,17 |
| W: S + 20k bij 5% | 95,69 | 95,90 [95,69–96,16] | +0,21 |
| mC4 15% @653k | 95,94 | 95,98 [95,88–96,02] | +0,04 |
| CulturaX-mix @653k | 95,86 | 95,91 [95,74–96,02] | +0,05 |
| FineWeb-2-mix @653k | 95,90 | 95,57 [95,45–95,79] | −0,33 |
| F: W + 10% FLAN | 95,55 | 95,77 [95,64–95,88] | +0,22 |
| S + 65,3k bij 10% | 95,88 | 95,90 [95,79–96,02] | +0,02 |
| S + 65,3k bij 5% | 96,12 | 96,24 [96,02–96,50] | +0,12 |

| C65: S + 65,3k bij 15% | 95,88 | 95,96 [95,79–96,16] | +0,08 |
| FineWeb-2 15% @653k | 95,20 | 95,28 [95,03–95,50] | +0,08 |

(F en de lange anneals: 8 nov 03:06; C65 en FineWeb-2 15%: 09:58.) Ook F en de lange anneals liggen bij 1024 binnen
S' range; S + 65,3k bij 5% is nominaal 0,12 hoger dan S. FineWeb-2 is het enige corpus dat bij 1024 niet wint en
zakt daar 0,84 onder S, buiten S' range; ook FineWeb-2-mix lag bij 1024 onder S. Op DBRD@1024 ligt FineWeb-2 dus
achter, in beide maskeringen.

- Bij 1024 liggen alle modellen behalve L en FineWeb-2-mix binnen de seed-range van S, en S is nominaal het best.
  De voorsprong op DBRD@512 van de anneal B (+0,83 op S), van mC4 (+0,61) en van mix (+0,53) is bij 1024 weg.
- DBRD@512 kapt 23,6% van de recensies af (van links: het einde blijft); bij 1024 nog 2,6%. De verschillen bij 512 gaan dus vooral over hoe een
  model met afgekapte recensies omgaat, niet over begrip van de hele tekst. De eindrun fine-tunet DBRD bij 1024, dus
  dat is de maat die telt.
- FineWeb-2-mix ligt bij 1024 0,55 onder S, buiten S' range; CulturaX-mix niet. Eén meting, zwak.
- Gevolg: op DBRD@1024 onderscheidt geen van de varianten zich van S. Voor de keuze van corpus en maskering blijft
  SICK-NL de maat die onderscheidt.

### Fine-tunen bij LR 5e-5: elk model beter, en geen variant verslaat S (2026-11-08)

DUMB, 3 seeds, vast protocol behalve de LR (DBRD en SICK-NL bij 512); de 2e-5-kolommen uit de tabellen hierboven.
Uitslagen in `gs://t5-dutch-english-usc2/mbert/masking/dumb/lrsweep-v4/` (`<naam>-lr5e-5--...`).

| model | DBRD 2e-5 | DBRD 5e-5 | SICK-NL 2e-5 | SICK-NL 5e-5 |
|---|---|---|---|---|
| S: CulturaX 15% @653k | 95,33 | **96,37** [95,98–96,64] | 84,90 | 86,20 [86,02–86,49] |
| C: S + 20k bij 15% | 95,75 | 96,13 [95,74–96,40] | 85,03 | 86,29 [86,18–86,47] |
| B: S + 20k bij 10% | 96,16 | 96,26 [96,12–96,40] | 84,84 | 86,05 [85,61–86,37] |
| W: S + 20k bij 5% | 95,69 | 96,02 [95,98–96,07] | 84,91 | **86,54** [86,43–86,66] |
| F: W + 10% FLAN | 95,55 | 96,20 [96,12–96,26] | 85,62 | 86,33 [85,88–86,78] |
| S + 65,3k bij 10% | 95,88 | 95,79 [94,79–96,45] | 85,31 | 86,41 [86,02–86,82] |
| S + 65,3k bij 5% | 96,12 | 96,10 [95,74–96,45] | 85,50 | 86,28 [86,16–86,47] |
| mC4 15% @653k | 95,94 | 95,99 [95,31–96,40] | 82,78 | 83,62 [82,50–84,21] |
| FineWeb-2 15% @653k | 95,20 | 95,19 [94,84–95,50] | 82,81 | 84,63 [83,72–85,59] |
| FineWeb-2-mix @653k | 95,90 | 95,90 [95,45–96,21] | 81,69 | 84,12 [81,93–85,63] |
| CulturaX-mix @653k | 95,86 | — | 80,76 | 82,67 [79,83–84,54] |

- Bij 5e-5 wint elk model; S het meest (+1,04 DBRD, +1,30 SICK-NL). S is dan nominaal het best op DBRD.
- Op SICK-NL liggen alle 15%-varianten bij 5e-5 tussen 86,05 en 86,54, binnen een halve punt van S en grotendeels
  binnen elkaars ranges. W is nominaal het hoogst (+0,34 op S), net buiten S' range; één meting, zwak.
- B tegen C bij 5e-5: 96,26 / 86,05 tegen 96,13 / 86,29. De lagere masking in de anneal voegt ook hier niets toe;
  de winst van B bij 2e-5 op DBRD@512 hoorde bij de te lage fine-tune-LR, zoals hij bij 1024 verdween.
- mC4 blijft op SICK-NL 2,6 punt achter (83,62), FineWeb-2 15% 1,6 punt (84,63; 8 nov 10:05) en op DBRD 1,2 punt
  (95,19, buiten S' range); mix blijft achter (CulturaX-mix −3,53, FineWeb-2-mix −2,08, met een
  brede range).
- Eén seed van S + 65,3k bij 10% zakt op DBRD naar 94,79: bij 5e-5 is fine-tunen iets minder stabiel.
- Gevolg: met een beter fine-tuneprotocol is S, 15% met het gewone cosine-schema, zo goed als elke variant. Voor het
  protocol van de eindrun: LR 5e-5 (+1 à 1,3 punt) en DBRD bij 1024 (+0,79 bij 2e-5); de combinatie is niet gemeten.

### FLAN in de decay: helpt zero-shot, niet fine-tuning; FLAN niet in de eindrun (2026-11-07)

Arm F = S + 20.000 stappen met 90% CulturaX op 5% losse tokens en 10% FLAN (gemaskeerde antwoorden), arm W = S +
20.000 stappen op 5% (`anneal-u15-uniform5`), verder gelijk (protocol met amendement 1, `flan-decay` `bd6ddca`;
beslissing in `gs://t5-dutch-english-usc2/mbert/flan-decay/decision.json`). DUMB vast protocol, 3 seeds:

| model | DBRD@512 | SICK-NL |
|---|---|---|
| S: 15% @653k | 95,33 [95,08–95,50] | 84,90 [84,40–85,38] |
| C: S + 20k bij 15% | 95,75 [95,55–95,88] | 85,03 [84,58–85,55] |
| W: S + 20k bij 5% | 95,69 [95,64–95,79] | 84,91 [84,17–85,63] |
| F: W + 10% FLAN | 95,55 [95,41–95,79] | **85,62** [85,16–85,92] |

Zero-shot met de MLM-head (`<answer> <mask>`, gemiddelde over 3 Nederlandse templates, volledige testsets):

| model | DBRD (kans 50) | SICK-NL (meerderheid 56,9) | Belebele nld (kans 25) |
|---|---|---|---|
| S | 59,02 | 46,76 | 24,74 |
| C | 59,82 | 47,09 | 24,48 |
| W | 60,52 | 47,22 | 25,00 |
| F | **89,84** | 44,15 | **37,33** |

- Beslisregel, exact gerekend: (1) "schaadt": nee. F ligt op DBRD 3 voorbeelden van de 2.112 (0,142 punt) onder W,
  precies W's seed-range en niet meer; "meer dan" is strikt. (2) "helpt fine-tuning": nee, SICK-NL +0,71 tegen een
  drempel van 1,46 (W's range). (3) "helpt zero-shot": ja, DBRD +29,3 en Belebele +12,3; SICK-NL −3,1. Met
  amendement 1 (zero-shot alleen telt niet) gaat FLAN **niet** in de eindrun.
- S, C en W kennen het formaat niet: hun top-1 op `<mask>` is bijna nooit een verbalizer (0–1%), en hun zero-shot
  ligt op kans- of meerderheidsniveau. F zet in 87–100% een verbalizer bovenaan.
- DBRD zero-shot profiteert van Engelse sentiment-taken in FLAN (vooraf genoteerde voorsprong). SICK-NL zero-shot van
  F blijft onder het meerderheidsniveau: de Engelse NLI-taken uit FLAN brengen het niet over op deze Nederlandse
  templates. Belebele 37,3 tegen kans 25 is echte winst in begrijpend lezen.
- W tegen C (gratis extra): 5% of 15% in een decay van 20.000 stappen maakt niets uit (−0,06 / −0,12).
- De DUMB-test van DBRD telt 2.112 van de 2.224 voorbeelden (alleen volle batches, bij elk model gelijk); één
  voorbeeld is 0,047 punt. Vergelijk bij een grensgeval exact, niet op afgeronde gemiddelden.
- F bij LR 5e-5 en DBRD@1024 komen in de ochtendketen van 8 nov; die worden gerapporteerd, maar de vooraf vastgelegde
  beslissing staat.


### Extra evals: mix wint op QA en NER, 15% op grammatica en SICK-NL (2026-11-09)

Protocol `experiments/dumb-extra/protocol.md` (code `ae11478`; uitslag en amendementen `27a9d07`). Vier fine-tunetaken
bij LR 5e-5, update 32, lineaire decay zonder warmup, 3 epochs, seeds 42/43/44, test na de laatste epoch; BLiMP-NL
zero-shot (PLL-word-l2r, 8.400 paren, één getal per model). Samenvatting `gs://…/mbert/dumb-extra/summary.json`,
BLiMP-NL per model in `gs://…/mbert/blimp-nl/`. Alle 72 fine-tunes en 17 BLiMP-runs compleet, 9 nov vóór 09:15.
BLiMP-NL kostte ~1 minuut per model, niet de geschatte 5–7.

| model (653k) | SQuAD-NL F1 | CoNLL-2002 F1 | POS LassySmall | POS Alpino | BLiMP-NL | DBRD / SICK-NL (2e-5) |
|---|---|---|---|---|---|---|
| S: CulturaX 15% | 83,18 [82,80–83,66] | 91,86 [91,72–92,09] | 98,02 [97,94–98,11] | 97,69 [97,56–97,81] | 94,60 | 95,33 / **84,90** |
| mix | **84,58** [84,13–85,39] | **92,50** [92,28–92,69] | 97,98 [97,93–98,01] | 97,70 [97,61–97,86] | 93,74 | 95,86 / 80,76 |
| mixheads | **85,13** [84,66–85,84] | 92,19 [91,75–92,47] | 98,07 [98,03–98,10] | 97,87 [97,83–97,90] | 93,52 | 96,16 / 81,15 |
| mC4 15% | 83,10 [82,80–83,28] | 91,48 [91,38–91,55] | 97,92 [97,85–97,97] | 97,67 [97,59–97,73] | **95,11** | 95,94 / 82,78 |
| FineWeb-2 15% | 82,37 [82,23–82,50] | 91,48 [91,24–91,79] | 97,80 [97,71–97,92] | 97,63 [97,46–97,73] | 94,96 | 95,20 / 82,81 |
| FineWeb-2-mix | 84,41 [83,76–85,38] | 91,98 [91,73–92,26] | 97,95 [97,87–98,11] | 97,82 [97,73–97,87] | 93,46 | 95,90 / 81,69 |

- Vraag van het protocol (verschil van de gemiddelden groter dan de grootste seed-range): **ja**. Mix verslaat S op
  SQuAD-NL (+1,40 tegen 1,26) en op CoNLL-2002 (+0,64 tegen 0,41); mixheads op SQuAD-NL (+1,95 tegen 1,17), niet op
  CoNLL-2002 (+0,33 tegen 0,72). Buiten het protocol: FineWeb-2-mix verslaat FineWeb-2 15% op SQuAD-NL met dezelfde
  regel (+2,05 tegen 1,62), op CoNLL-2002 niet (+0,50 tegen 0,55). Span-masking helpt extractieve QA hier met ~1,4–2
  F1, zoals de literatuur verwacht; dezelfde modellen verliezen 3,75–4,15 punt op SICK-NL.
- POS scheidt de modellen niet: alles tussen 97,6 en 98,1, binnen de seed-ranges, behalve FineWeb-2 op LassySmall
  (−0,22 tegen 0,20, exact op woordaantallen). mC4 verliest op CoNLL-2002 nipt van S (−0,38 tegen 0,37). Op SQuAD-NL
  is S het beste van de drie 15%-corpora, maar binnen de ranges.
- BLiMP-NL (niet in de beslisregel; de McNemar-toetsen hieronder zijn achteraf gedaan, de paren hangen per paradigma
  samen en het zijn veel vergelijkingen, dus alleen een aanwijzing). 15% wint van mix met 0,86 punt (72 paren; exact
  McNemar p = 0,0005) en van mixheads met 1,07 (p = 2·10⁻⁵); FineWeb-2 15% van FineWeb-2-mix met 1,50 (p = 4·10⁻⁹).
  De score maskeert telkens één token met de rest van zijn woord, wat dicht bij de training van de 15%-modellen ligt;
  een deel van dat verschil kan dus aan de meetmethode liggen.
- Corpora op BLiMP-NL draaien om met de trainingsduur. Op 653k liggen mC4 (95,11; +0,51 tegen S, p = 0,03) en FineWeb-2
  (94,96; +0,37, p = 0,11) boven CulturaX. Op 300k ligt CulturaX (92,86) boven FineWeb-2 (92,23; p = 0,03) en
  rehydration (93,12) boven FineWeb-2 (+0,89, p = 0,002), gelijk met CulturaX (+0,26, p = 0,38). CulturaX 653k tegen
  300k: +1,74; BLiMP-NL stijgt dus nog met de training.
- De decay-varianten kosten geen grammatica: de anneals 94,56–94,80, W 94,75, F 94,74, de 2048-fase 94,44
  (S +0,15, p = 0,36).
- Gevolg: de maskeerkeuze is een afweging. 15% wint op zinspaarclassificatie (SICK-NL) en BLiMP-NL, mix op extractieve
  QA en (alleen met een gedeelde head) NER. Het protocol verbindt er geen consequentie aan; Yeb koos op 9 nov voor 15%
  in de eindrun (zie Besluiten).

Op 300k, de referenties van G (amendement van 9 nov, klaar 10:01; `gs://…/mbert/dumb-extra/summary-300k.json`):

| model (300k, 15%) | SQuAD-NL F1 | CoNLL-2002 F1 | POS LassySmall | POS Alpino | BLiMP-NL |
|---|---|---|---|---|---|
| X: CulturaX | 79,00 [78,84–79,25] | 85,66 [85,33–85,94] | 97,02 [96,94–97,12] | 97,14 [96,99–97,24] | 92,86 |
| F: FineWeb-2 | 78,91 [78,35–79,30] | 85,95 [85,74–86,08] | 97,10 [97,06–97,16] | 96,86 [96,78–96,89] | 92,23 |
| R: FineWeb-2 met rehydration | 79,22 [79,13–79,32] | 85,22 [84,66–85,95] | 96,79 [96,76–96,82] | 96,46 [96,33–96,56] | 93,12 |

- Op QA en NER verschilt geen corpus van X meer dan de grootste seed-range. Op POS verliest R van X (LassySmall −0,23
  tegen 0,18, Alpino −0,68 tegen 0,25) en van F (−0,31 tegen 0,10, −0,40 tegen 0,23), F van X alleen op Alpino (−0,28
  tegen 0,25); POS exact op woordaantallen. Rehydration kost dus ook hier iets op token-niveau, naast SICK-NL.
- Van 300k naar 653k (X): SQuAD-NL +4,2, CoNLL-2002 +6,2, POS +0,6–1,0, BLiMP-NL +1,7. Alle taken stijgen nog met de
  training; een vergelijking van G hoort dus op 300k, tegen X.
  CoNLL-2002 mag volgens zijn README alleen voor onderzoek in de context van de shared task: die getallen niet
  publiceren zonder Yeb.


## Eindruns, releases en aanvullende proeven

- **Mix met aparte heads** (`mix-heads`, `e9c9fd6`; scripts in `gs://t5-dutch-english-usc2/mbert/mixheads/scripts/`):
  `--mix-heads rate2` geeft head 0 de losse tokens en de spans op 15%, head 1 de spans op 50% en de prefix; encoder en
  decoder (embedding-matrix) gedeeld. +1.081.728 parameters (+0,47%), +0,4% staptijd (smoke op v6e). `shared` is
  exact de oude code. Export met `convert_flax_to_hf.py --export-head 0` geeft een gewone `ModernBertForMaskedLM`;
  DUMB neemt head 0. Run `culturax-nl-230m-chunk1024-mixheads` start op `mbert-corpus` na FineWeb-2-mix
  (gestart 2026-11-04 21:07), na het wisselen van de FineWeb-2-share voor CulturaX. Fine-tunen neemt `model` en
  `prediction_head` (= head 0: dense + norm) over; alleen de lineaire classifier is nieuw, head 1 valt weg. DUMB met
  `EXPORT_HEAD=0` (DUMB-driver, corpus-runs `019a9ef`): zonder die optie weigert `verify_ckpt.py` de extra heads.
  CPU-proef op mixheads@100k: held-out-steekproef 1,058 / 76,3%, trainer-EVAL 1,104 / 75,3%. Eval op stap 50k en
  100k gelijk aan mix met gedeelde head (1,223 tegen 1,217; 1,104 tegen 1,099).
- **Lange anneals** (na de FLAN-proef): 15% @653k + 65.300 stappen (10% van de run) bij 10% en bij 5%.
- **Fine-tuneprotocol bij LR 5e-5** (8 nov ochtend, mbert-corpus): DBRD en SICK-NL, 3 seeds, voor S (alleen DBRD),
  B, C, W, F, mC4, FineWeb-2-mix, de twee lange anneals en FineWeb-2 15% (op mbert-mix), naar `lrsweep-v4/`. Zo
  vergelijken we de kandidaten ook bij een LR die dichter bij het optimum ligt, en is B tegen C bij die LR te scheiden.
- **FineWeb-2 met rehydration** (`rehydration`, vanaf corpus-runs `03cd832`; protocol in
  `gs://t5-dutch-english-usc2/mbert/rehydration/protocol.md`): run `fineweb2-nl-230m-chunk1024-rh3`, het recept van
  FineWeb-2 15% met `--stop-at-step 300000`, op een share waarin elk document met kans w/3 blijft (w het
  rehydration-gewicht voor nld_Latn tot 3 herhalingen: clustergrootte 1–3 → 1, 4–9 → 2, 10–44 → 3, 45–123 → 2,
  ≥ 124 → 1). Onder één pass is dat in verwachting hetzelfde als trekken uit de volledig gerehydrateerde set, zonder
  herhaling. De gestagede share bevat alleen `text`; de clustergrootte komt per bestand met range requests van HF.
  Vergelijking op 300k met FineWeb-2 15% en CulturaX 15%. Start 8 nov na de DUMB op mbert-mix, ~19 uur
  (`scratchpad/rh3_mix.sh`: run, bewaren van 100k/200k/300k, NaN-stop, DUMB, DBRD@1024 van R, F en X op 300k).
- Rehydration-share (7 nov, `rehydration` `71e4c49`, protocol `469d33a`): 77.892.669 van 147.301.270 documenten
  (52,9%), 13,05 mld tokens per host (exact, uit de token-telling); de aantallen per gewichtsklasse zijn exact die van
  FineWeb-2's `distributions/nld_Latn.json` (gewogen precies 233.693.423). Alle 540 gecontroleerde segmenten gelijk aan
  de bron. Documenten met w = 2 of 3 zijn korter (602 en 629 tokens tegen 768), dus de blootstelling is 0,238·w. Bij
  300k leest R ~71% van zijn share; de share raakt op rond stap 420.000. Het aandeel dat blijft verschilt sterk per
  bronbestand (72% bij `000_*`, 33% bij `004_*`). De training van FineWeb-2 liep tijdens het schrijven 2–3% trager.
- **CulturaX + GPT-NL** (8 nov, `gptnl-mix` `9763eae`, protocol `experiments/gptnl/protocol.md`, data in
  `gs://…/mbert/gptnl/`): run G = `culturax-gptnl-nl-230m-chunk1024`, het commando van de CulturaX 15%-run met alleen
  andere data, rijen en naam, tot stap 300.000. GPT-NL-revisie `117b13ee`, 20 collecties, alleen `language == nl`:
  32,57 mld tokens beschikbaar (openraadsinformatie 17,2, officiële bekendmakingen 3,3, woogle 3,0, rechtspraak 2,5,
  kb-open-kranten 1,7, tweedekamer 1,5, nationaal archief 1,2, …), waarvan 12,28 mld getrokken (37,8%). Per host 10,23
  mld tokens, precies 30,0% GPT-NL, gemengd per document; samen 47,1 M unieke documenten. Weggefilterd: lege
  documenten, exacte herhalingen (vooral openraadsinformatie-part2), GPT-NL-teksten die ook in CulturaX staan, en de
  40.000 held-out-documenten (die waren in X trainingsdata; G's EVAL-loss is daarom niet met X te vergelijken).
  Start na de rehydration-proef (`scratchpad/gptnl_mix.sh`, ~9 nov 08:00, ~19 uur), dan DUMB en DBRD@1024.
- **Extra Nederlandse evals** (8 nov, `dumb-extra` code-commit `ae11478`, ontwerp `docs/designs/dumb-extra.md`,
  protocol `experiments/dumb-extra/protocol.md`): BLiMP-NL (zero-shot, 8.400 paren), SQuAD-NL v1.1, CoNLL-2002 NER,
  UD-POS (LassySmall, Alpino), data vastgepind in `gs://…/mbert/dumb-extra/data/`. WiC-NL kan niet: de zinnen komen
  uit SoNaR-500 (IvdNT). CoNLL-2002 mag volgens zijn README alleen voor onderzoek in de context van de shared task;
  publiceren van die getallen is een keuze van Yeb. De nieuwe taken fine-tunen met update 32, LR 5e-5 en lineaire
  decay zonder warmup (DUMB's Trainer), anders dan DBRD/SICK-NL. Draaien op een vrije v4-32;
  geschat ~2,5 uur voor de zes 653k-modellen, BLiMP ~30 min. Uitslag: zie "Extra evals" hierboven.
- **Extra evals van de 300k-referenties van G** (amendement van 9 nov, `spec_300k.txt`, `27a9d07`): dezelfde vier
  fine-tunetaken voor X (`300000`), FineWeb-2 (`fw2-300000`) en R (`fw2rh3-300000`) op 300k, 36 jobs op mbert-corpus
  9 nov 09:18–10:01 (`scratchpad/dumbx_300k.sh`), uitslag in "Extra evals" hierboven. G krijgt dezelfde fine-tunes en
  BLiMP-NL als hij klaar is.
- **Controle van de lange anneals**: S + 65.300 stappen bij 15% (`anneal-u15-uniform15-65300`, anneal `88544c8`), met
  DUMB bij 2e-5 en 5e-5 en DBRD@1024; daarna DBRD@1024 voor FineWeb-2 15% @653k. Klaar ~8 nov 14:00.

- **Eindrun, gebouwd** (10 nov 00:50; mbert-jax `final-run` `f958d01`, protocol `experiments/final/protocol.md`
  `f02ead9`, keten `mbert-ops/scripts/final_run.sh`, overdracht `mbert-ops/HANDOVER-final.md`):
  - **Schema.** WSD: warmup 1.250, constant 4,8e-4, cooldown 1-sqrt naar 1e-6 over 20,37% (Hägele et al. 2024:
    winst stabiliseert rond 20%). Hoofdrun stabiel tot 520.000 → tak 1 (cooldown 520k–653k) → hoofdrun tot
    1.040.000 → tak 2 (cooldown 1.040k–1.306k). Samen 1.439.000 stappen, ~94–100 uur.
  - **Shuffle per epoch.** De trainer gebruikte al seed 42 + pass per host. Getest: geen batch van pass 2 gelijk aan
    pass 1, en de hervatting exact over de epochgrens, ook multi-host.
  - **`apply_if_finite`** (`--skip-nonfinite-updates`). Bij eindige stappen 1 ulp afwijking na 30 stappen, door
    `lax.cond`. De trainer stopt zichzelf na 50 overgeslagen stappen op rij.
  - **Blocklist `hebban.nl`.** 45.781 van de 117.392.666 CulturaX-documenten (35,6 M tokens), allemaal
    `www.hebban.nl`. De trainer filtert ze vóór de shuffle; de staging van S had de kolom `url`.
  - **Variant met GPT-NL.** 30% GPT-NL over 653k stappen trekt 74,7% van de toegelaten GPT-NL-tokens. Over 2 epochs
    ziet het model elk getrokken document 2×.
  - **Eindmodel** volgens het protocol: T2 tegen T1 met de regel "schaadt/helpt/geen verschil" plus de extra evals.
    Bij geen verschil wordt het T1. T1 tegen S toetst WSD tegen cosine.
  - **De keten verwijdert zelf niets.** De smoke-map blijft staan; `~/culturax_nl` verwijdert de hoofdsessie bij
    variant (b) met de hand.
  - **Loopt** (sinds 10 nov 03:31 op mbert-corpus, variant (a)): 0,22 s per stap, EVAL-loss 1,070 @75k en
    0,968 @175k. **`apply_if_finite` deed zijn werk:** 31 stappen met niet-eindige gradiënten overgeslagen, alle in
    clusters vanaf 173.540: 31 tot 174.330, 1 op 191.110, 12 tussen 194.420 en 197.040, 6 rond 223.450 (50 tot
    224k, hoogstens 2 op rij; ~0,1% van de stappen sinds 173k); loss en grad-norm rond de clusters normaal. Net als
    bij mC4 wordt het model in bf16 vanaf een punt kwetsbaar, hier bij constante LR 4,8e-4; S (cosine) bleef eindig.
    Burst 289.400–290.190: 178 overgeslagen (~22% van dat stuk, hoogstens 2 op rij; totaal 243), daarna weer schoon;
    EVAL 0,943 @225k → 0,935 @250k → 0,928 @275k. Daarmee ging mijn eerste criterium (>1% in 10k stappen) over de
    grens; **Yeb (10 nov ~23:00): bf16 laten doorlopen.** Omschakelen naar float32 (vanaf het laatste checkpoint, als
    amendement) pas bij ≥10 op rij, de zelfstop van de trainer (50 op rij) of een achteruitgang van loss of EVAL. Zonder de guard was dit de NaN-stop van mC4 en mask30 geweest ("NaN in bf16 hangt aan de data").
    **Zelfstop 12 nov 22:31** bij 1.012.690: 57 niet-eindige stappen op rij (totaal 1.251 sinds 520k; eerder hoogstens 9
    op rij, EVAL-loss rond 0,867). Hervat 22:37 vanaf 1.010.000 in float32 tot 1.020.000, daarna bf16 tot 1.040.000
    (protocol amendement 2, `final-run` `1c8f2c7`/start_final.sh `COMPUTE_DTYPE`). Tak 2 schuift ~2–3 uur op.
    **Tak 2 klaar** (13 nov 01:25–19:12 op mbert-corpus): 1.040.000 → 1.306.000 in bf16, geen enkele overgeslagen stap,
    `ckpt_keep/1306000` bewaard; T2-evaluatie en `decide.py`: **eindmodel T2** (zie hieronder).
  - **Tak 1 op mbert-mix** (10 nov 15:30; overdracht `mbert-ops/HANDOVER-final-mix.md`, `final-run` `6a7e49f`): CulturaX
    per worker gelijk aan mbert-corpus (sha256 van alle 128 bestanden, ook tegen de LFS-sha256 van HF), `VM`
    instelbaar in `final_lib.sh`/`start_branch.sh` zonder de pin `f958d01` te veranderen. Op 520k draaien `stable`
    (mbert-corpus) en `epoch1` (mbert-mix) tegelijk; scheelt ~9 uur. Na de hervatting op 520k seedt de trainer de
    maskering opnieuw (42 + procesindex): dezelfde documenten per batch, andere maskers dan een doorlopende run.
  - **Vraag 1 beslist: T1 schaadt tegen S** (12 nov 06:20; `decide.py --question 1`, `gs://…/mbert/final/decision-q1.json`;
    alle drie op mbert-mix, zelfde code). Tak 1 (WSD-cooldown 520k → 653k) tegen S (cosine, 653k):

    | taak | S | T1 | verschil | drempel (grootste range) | oordeel |
    |---|---:|---:|---:|---:|---|
    | DBRD@1024 | 96,31 | 95,83 | −0,47 | 0,43 | lager |
    | SICK-NL | 86,20 | 85,27 | −0,94 | 0,47 | lager → **schaadt** |
    | SQuAD-NL F1 | 83,18 | 83,44 | +0,26 | 0,86 | gelijk |
    | CoNLL-2002 F1 | 91,86 | 90,57 | −1,28 | 0,37 | slechter |
    | POS LassySmall | 98,02 | 97,66 | −0,36 | 0,17 | slechter |
    | POS Alpino | 97,69 | 97,55 | −0,14 | 0,25 | gelijk |
    | BLiMP-NL | 94,60 | 94,83 | +0,24 | 0,50 | gelijk |

    Volgens het protocol beslist vraag 1 niet over het eindmodel (T1 of T2), wel over het schema van een latere run:
    WSD met 20% 1-sqrt-cooldown was hier slechter dan cosine. **Verstoringen:** de eindrun mist `hebban.nl` (45.781
    documenten, de bron van DBRD), S niet; de eindrun sloeg tot 520k 590 stappen over (0,1%); maskers na de hervatting
    anders geseed. Het verschil op SICK-NL en CoNLL verklaart `hebban.nl` niet. Gevolg voor de keuze: haalt T2 ook S niet,
    dan is S beter dan beide kandidaten; dat is een vraag voor Yeb na vraag 2/3 (13 nov).
  - **Eindmodel beslist: T2** (13 nov 19:47; `decide.py`, `gs://…/mbert/final/decision.json`; T2-evaluatie op
    mbert-mix 19:15–19:43, 19 van 19 uitslagen, exact op de instellingen van het protocol). Vraag 2, T2 (tak 2, 2 epochs,
    WSD-cooldown tot 1.306.000) tegen T1:

    | taak | S | T1 | T2 | T2 − T1 | drempel | oordeel |
    |---|---:|---:|---:|---:|---:|---|
    | DBRD@1024 | 96,31 | 95,83 | 96,12 | +0,28 | 0,28 | binnen (precies op de drempel, 1/352) |
    | SICK-NL | 86,20 | 85,27 | 87,23 | +1,97 | 0,76 | hoger → **helpt** |
    | SQuAD-NL F1 | 83,18 | 83,44 | 84,74 | +1,30 | 0,67 | beter |
    | CoNLL-2002 F1 | 91,86 | 90,57 | 91,86 | +1,28 | 0,49 | beter |
    | POS LassySmall | 98,02 | 97,66 | 97,90 | +0,24 | 0,26 | gelijk |
    | POS Alpino | 97,69 | 97,55 | 97,71 | +0,16 | 0,52 | gelijk |
    | BLiMP-NL | 94,60 | 94,83 | 94,94 | +0,11 | 0,50 | gelijk |

    Regel 2: T2 helpt en geen extra eval is slechter → **eindmodel T2** (`epoch2-1306000`). Buiten het protocol, met
    dezelfde drempelvorm (grootste range van beide): T2 tegen S is hoger op SICK-NL (+1,03, drempel 0,76) en SQuAD-NL
    (+1,56, drempel 0,86) en gelijk op DBRD@1024 (−0,19, drempel 0,43), CoNLL-2002 (0,00), POS (−0,12, +0,02) en
    BLiMP-NL (+0,35). Het geval "S beter dan beide" doet zich dus niet voor. T2 mist net als T1 `hebban.nl`, de bron
    van DBRD, en haalt op DBRD toch het niveau van S.
  - **RobBERT door onze evaluatie** (14 nov 02:00–03:41 op mbert-mix; mbert-jax `robbert-compare` `5398bb9`, protocol
    `experiments/robbert/protocol.md`, rapport `mbert-ops/dx/final/robbert-compare.md` (intern, bevat CoNLL),
    `gs://…/mbert/final/robbert/`). RobBERT-2023-base (`DTAI-KULeuven/robbert-2023-dutch-base`) en RobBERT-2026
    (`pdelobelle/robbert-2026`, een NeoBERT: RoPE, SwiGLU, 28 lagen, 275M, voorgetraind op 512) als JAX-modellen
    (logits gelijk aan PyTorch), zelfde splits, seeds en hyperparameters; DBRD op 512 voor alle drie.

    | taak | RobBERT-2023 | RobBERT-2026 | T2 |
    |---|---:|---:|---:|
    | DBRD@512 | 94,93 | 93,15 | **96,05** |
    | SICK-NL | 83,95 | 78,32 | **87,23** |
    | SQuAD-NL v1.1 F1 / EM | 84,43 / 73,94 | 76,99 / 64,92 | 84,74 / 72,70 |
    | POS LassySmall / Alpino | 97,91 / 97,50 | 97,62 / 97,31 | 97,90 / 97,71 |
    | BLiMP-NL | 83,74 | 82,23 | **94,94** |

    T2 tegen RobBERT-2023: beter op DBRD@512, SICK-NL, CoNLL-2002 en BLiMP-NL, gelijk op SQuAD-NL F1 en POS, op
    SQuAD-NL EM 1,24 lager (drempel 1,18). T2 tegen RobBERT-2026: beter op alles behalve DBRD@512 en POS Alpino
    (gelijk). RobBERT-2026 is in onze evaluatie op de meeste taken slechter dan RobBERT-2023.
    - **De fast tokenizer van RobBERT-2023 geeft elk woord een begin-offset één teken te laat** ("ĠDe" → "e").
      SQuAD haalt antwoordposities uit de offsets: met de offsets van de tokenizer F1 68,21 / EM 14,12, gecorrigeerd
      (`trim_offsets` uit) 84,08 / 73,63 (seed 42). Hun opgave (F1 69,3 / EM 46,7) is SQuAD-NL v2.0 uit DUMB, 2
      epochs bf16, dus geen gelijke maat; de verschoven offsets kunnen een deel verklaren (niet vast te stellen).
  - **T2 klaargezet voor HF** (14 nov 09:55–10:50; mbert-jax `hf-release` `bf4c368`; privé staging
    `yhavinga/dmbert-230m-culturax-staging` @ `8ec7198`; rapporten `gs://…usc2/mbert/final/hf-release/`): conversie
    naar `ModernBertForMaskedLM` (230.110.592 parameters), logits JAX = PyTorch (top-1 332/332, max verschil 1,3e-3,
    ook voorbij het lokale venster van 128), tokenizer/config byte-gelijk aan de bestaande dmbert-repo, offsets van de
    tokenizer exact (geen RobBERT-fout), laden en fine-tunen met `AutoModel…` in transformers 4.57.1 en 5.23.0.
    Licentie Apache-2.0. Kaart in het Engels met onze vaste evaluatie en RobBERT erbij, zonder CoNLL.
    - **Tokenizer-valkuil**: de Llama-normalizer zet na elk special token een `▁`, waardoor `de <mask> van` (met spaties)
      andere ids geeft dan in de pretraining (fill-mask: hoofdstad op plek 31); `de<mask>van` werkt (0,996). Voorstel
      (gemeten, niet toegepast): Metaspace-pre-tokenizer met `prepend_scheme=first`, `<mask>` met `lstrip`,
      `legacy: false` — ids gelijk op 40.000 held-out documenten; besluit van Yeb.
    - **Gepubliceerd 14 nov ~13:00** (Yeb akkoord; RobBERT-offsetnotitie ingeklapt in `<details>`, mbert-jax `449b795`):
      `yhavinga/dmbert-230m-culturax` vervangen door T2 in één commit + `super_squash_history` (head `b28496e`, 1 commit,
      8 bestanden sha256 gelijk aan staging), staging verwijderd; het oude model is weg. Tokenizer ongewijzigd (de
      `<mask>`-met-spaties-fix niet toegepast; de kaart legt de schrijfwijze uit).
  - **Evaluatie** (10 nov 14:40; `final-run` `8954a5c` `decide.py`, `f510292` `eval_final.sh`, keten
    `mbert-ops/scripts/final_eval.sh`, overdracht `mbert-ops/HANDOVER-final-eval.md`): alle drie de armen op mbert-mix,
    ~25–30 min per arm; `decide.py` exact op breuken, 42 tests, op echte uitslagen gelijk aan `decide_g.py` en
    `decide_r.py`. Protocol-amendement 1 (`3539158`): paden en uitvoering van de evals, vóór elke uitslag.

- **Opt-out-gefilterde FineWeb-2-nl klaar: `kept/` 100,8 mln. documenten, 73,5 mld tokens** (14 nov 15:49 – 15 nov 14:32 op
  de CPU's van de 8 v4-workers; repo `fineweb2-nl-optout` `f13ff2a`; rapport `mbert-ops/notes/fineweb2-nl-optout.md`;
  uitvoer `gs://…usc2/mbert/data/fineweb2-nl-optout/{kept,excluded}/`). Van 147,3 mln. documenten (103,4 mld tokens):
  crawl na CC-MAIN-2023-23 weg 21,2 mln.; van de 126,1 mln. daarna 79,9% van de documenten en 82,4% van de tokens
  behouden. Eerste reden: `robots_ai` 17,0 mln., `robots_ai_extended` 2,8 mln., `robots_star` 2,7 mln., Apertus 1,7 mln.,
  CC Opt-Out Ledger 0,9 mln., Content-Signal 0,2 mln., tdmrep/ai.txt samen 33k, piraterij 435. 3,2 mln. hosts: ok 1,64 mln.,
  geen robots.txt 0,40 mln., `robots_error` 0,17 mln. (5,0 mln. behouden documenten, vooral 403), onbereikbaar 0,99 mln.
  (18,6 mln. behouden documenten, vooral DNS). PII: 5,4% van de behouden documenten had ≥ 1 vervanging (telefoon 5,9 mln.,
  adres 2,9 mln., IBAN 220k, BSN 53k, kaart 15k). Grootste opt-outs: NRC, nu.nl, Telegraaf, Volkskrant, NOS, Tweakers,
  Delpher, HLN. Daarop (Yeb): `robots_error`-hosts vanaf co1 opnieuw (≥ 1% van de tokens), dan opnieuw filteren; dmbert v2
  start daarna automatisch op mbert-mix.
  - **Poging 3 vanaf co1 voor de `robots_error`-hosts** (15 nov 15:04–18:50; `fineweb2-nl-optout` `ef64656`, `ecb4b68`;
    notitie `mbert-ops/notes/fineweb2-nl-optout-refetch.md`): 122.094 van de 167.583 hosts opnieuw (56/75 units); 49.506
    gaven vanaf co1 wél een robots.txt (2xx; vaak blogplatforms die Google Cloud-IP's weren), 978 geen, 69.434 weer een 4xx
    (55.719 × 403), 2.176 onbereikbaar. De staart (19 units, 45.489 linkfarm-subdomeinen zoals coolestart.com op één trage
    server, 87.903 documenten) is afgekapt door de hoofdsessie: blijft `robots_error` (lijst `work/fetch3-skipped.parquet`).
    Verschuiving `kept/` → `excluded/`: 120.652 documenten, 62,9 M tokens (0,12% / 0,09%; vooral `robots_ai` en
    `robots_ai_extended`). **Definitief `kept/train`: 100.687.582 documenten, 73,38 mld tokens.**
- **dmbert v2 klaargezet op mbert-mix** (15 nov; mbert-jax `final-v2` `eac89ed`, protocol en beslisregel `43ec0ba` vóór de
  start; keten `mbert-ops/scripts/final_v2_run.sh` TAG `v2c1115a`, log `logs/final_v2_run.log`, overdracht
  `HANDOVER-dmbert-v2.md`). Recept exact T2 op `kept/train`; de keten wacht op de marker
  `gs://…/fineweb2-nl-optout/work/final-fwo1115a.done` (na de robots_error-herhaling), controleert ≥ 40 mld tokens, staget,
  200 proefstappen, dan 1.306.000 stappen (~86–90 u). Smoke-test: 0,220–0,225 s/stap (T2 0,220–0,264), piek 18,0 GiB/chip,
  hervatten vanaf checkpoint 300 werkt; `decide_v2.py` met T2's uitslagen als v2 geeft "vervangt T2" (controle).
  - **Les:** `import train_minimal` (en `eval_windows.py`) blijft op één worker van een v4-32 hangen in
    `jax.distributed.initialize()`, dat op de andere hosts wacht; `experiments/final-v2/single_host.py` start de runtime
    eerst voor één proces.
  - **Burst niet-eindige stappen bij ~252.700 (16 nov 12:30–12:46)**: in bf16 ~70% van de stappen overgeslagen
    (`apply_if_finite`, hoogstens 5 op rij, 1.837 tot 255.200; parameters heel), net als bij T2 ("NaN in bf16 hangt aan
    de data"). Keten `v2c1115a` met de hand gestopt, herstart als `v2c1116a` vanaf checkpoint 250.000 in **float32 tot
    270.000**, daarna vanzelf weer bf16: float32 gaat door het hele burststuk zonder één overgeslagen stap, loss gelijk
    aan bf16 op dezelfde batches (0,9576 tegen 0,9570); 0,30–0,31 s/stap (+38%). Verwacht einde training ~19 nov 10:00.
  - **Les:** de NaN-regel van de bewaking (twee gelogde `Loss: nan` → stoppen, `FAILED`) gaat ervan uit dat een
    gelogde NaN een echte update is; met `apply_if_finite` is het een overgeslagen stap. In een burst eindigt de keten
    dan op `FAILED` in plaats van zelf een float32-stuk te starten. Voor een volgende keten: de NaN-regel koppelen aan
    `Skipped` (alleen stoppen als de gelogde loss NaN is zonder dat `Skipped` stijgt) en een burst (> 50% overgeslagen
    over ~1.000 stappen) behandelen als zelfstop. Amendement voor het float32-stuk in `experiments/final-v2/protocol.md`
    pas na de run committen (een commit verplaatst HEAD en een herstart van de keten doet dan de setup opnieuw).
  - **Tweede burst bij ~281.800–286.200** (16 nov 15:15–15:59; `Skipped` 34 → 649), 12k stappen na de terugkeer naar bf16;
    de NaN-regel van de bewaking stopte de trainers (`FAILED`, `v2c1116a`). De hoofdsessie startte een ruimer float32-stuk
    vanaf checkpoint 280.000 tot **320.000** (16:05) en de keten opnieuw als `v2c1116b`. Komt de burst na 320.000 terug,
    dan is de rest in float32 (+38% tijd, ~+25 u) een besluit voor Yeb.
  - **Derde burst bij ~344.300** (16 nov 21:23); float32-stuk vanaf 340.000. **Yeb (16 nov ~23:00): de rest van de run in
    float32.** Trainer om 23:01 herstart vanaf checkpoint 350.000 met `COMPUTE_DTYPE=float32` zonder `STOP_AT`, keten
    `v2c1116d`. Bursts in bf16 bij 252,7k / 282k / 344k, telkens 12–24k stappen na de terugkeer naar bf16; float32 had in
    ~100k stappen geen enkele niet-eindige stap. ~0,30 s/stap: training klaar ~20 nov 07:00–09:00.
  - **Uitslag dmbert v2: B, naast T2** (training klaar 20 nov 08:03, 1.306.000 stappen, `Skipped` 34 sinds de
    float32-herstart; eval + `decide_v2` 08:55; rapport `mbert-ops/dx/final-v2/report.md`). bf16 tot 340.000 met
    float32-stukken 250k–270k en 280k–320k, float32 van 340.000 tot het eind. MLM-acc op `kept/test` 81,88% @1.300k (T2's EVAL
    82,30% @1.275k is op zijn eigen trainingsdata gemeten, zie de correctie hieronder; niet vergelijkbaar).

    | taak | v2 | T2 | RobBERT-2023 |
    |---|---:|---:|---:|
    | DBRD@1024 / DBRD@512 | 95,86 / 96,02 | 96,12 / 96,05 | – / 94,93 |
    | SICK-NL | 84,19 | 87,23 | 83,95 |
    | SQuAD-NL v1.1 F1 | 82,79 | 84,74 | 84,43 |
    | CoNLL-2002 entity-F1 | 90,12 | 91,86 | 90,47 |
    | POS LassySmall / Alpino | 97,58 / 97,38 | 97,90 / 97,71 | 97,91 / 97,50 |
    | BLiMP-NL | 94,76 | 94,94 | 83,74 |

    - Stap 1 (tegen T2): **schaadt** — SICK-NL −3,04 (drempel 1,64); ook slechter op SQuAD −1,94, CoNLL −1,74, POS
      LassySmall −0,32; gelijk op DBRD en BLiMP. Stap 2 (tegen RobBERT-2023): beter op DBRD@512 (+1,09) en BLiMP-NL
      (+11,0), gelijk op SICK-NL → **B: naast T2**.
    - Held-out kruiselings: v2 op CulturaX-tekst 81,2%, T2 op de opt-out-FineWeb-2 79,0% (v2 op zijn eigen held-out
      81,6%). **Correctie 20 nov:** T2's "held-out" op CulturaX (82,3%, loss 0,7291) is géén held-out: de slice
      `nl_part_00097_first40000` zat in T2's trainingsdata (protocol `final-run` `fe96902` r. 147–149: "in (a)
      trainingsdata"; alle 128 CulturaX-nl-bestanden, 2 passes; 39.994 van de 40.000 teksten getraind, 6 waren hebban.nl).
      De vergelijking "op hun eigen corpus" zette dus v2-held-out tegen T2-trainingsdata. Memorisatietest:
      bij geen van beide een verschil train − test (voor T2 alleen een controle op v2's documenten). Een memorisatietest
      van T2 op CulturaX is niet zuiver te doen: binnen CulturaX nl is niets ongezien behalve de hebban.nl-pagina's
      (`mbert-ops/dx/final-v2/memtest-culturax.md`).
    - Lezing: met hetzelfde recept en evenveel tokens kost de opt-out-filtering (en het verschil CulturaX ↔ FineWeb-2)
      ~2–3 punten op SICK-NL/SQuAD/CoNLL; een model "zonder opt-out-schendingen" is dus niet gratis, maar blijft
      boven of gelijk aan RobBERT-2023 op de beslissende taken.
    - **Gepubliceerd 20 nov ~09:30** als [`yhavinga/dmbert-230m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-230m-fineweb2-optout)
      (publiek, niet gated; HF 1 commit `cf25fbc`; kaart mbert-jax `hf-release-v2` `e5d1d9c`; staging en controles op w0
      van mbert-mix, logits HF − JAX ≤ 1,8e-4, top-1 332/332, tokenizer byte-gelijk aan T2; geen modelbestanden naar
      co1). Kaart van `dmbert-230m-culturax` gelijkvormig gemaakt (alleen README, gesquasht tot 1 commit `be6e82c`,
      gating ongewijzigd); beide verwijzen naar elkaar, dezelfde tabel (met RobBERT-2023-base) en de memorisatietest (op
      T2 alleen een controle: de steekproef komt uit de v2-data). v2 in de collectie "Dutch ModernBERT (dmbert)" na T2.
      De v2-kaart linkt naar `github.com/yhavinga/fineweb2-nl-optout` @ `ecb4b68`, die nog privé is (Yeb maakt hem publiek).
      Daarna (20 nov ~10:15): de zin over het trainingscorpus van de tokenizer van de v2-kaart (Yeb); RobBERT-2026 als
      kolom in de tabel van beide kaarten (stond in onze evaluatie, viel weg door een te smalle opdracht); de repo
      `fineweb2-nl-optout` zonder bucketnaam (`--root`/`FW2OPTOUT_ROOT`, verplicht) en tot één commit `c4ca0c5`
      gesquasht (oude geschiedenis als bundle in `scratch-scripts/`), kaart linkt naar `c4ca0c5`; HF nu `d40ada1` (v2)
      en `b08806f` (T2), elk één commit, gating ongewijzigd.
- **dmbert v3, vormablatie: geen vorm duidelijk beter dan A; volgens de regel beslist Yeb tussen B en C** (21 nov 21:37;
  `mbert-ops/dx/v3-ablation/decision.md`, mbert-jax `v3` @ `356f8f2`). Vijf armen van ~230M, 100k stappen op 32 CulturaX-
  bestanden, tokenizer (a), z-loss + fp32-softmax: alle armen **0 overgeslagen stappen** in bf16 vanaf stap 0. Fine-tunes
  (gemiddelde [seed-range]) A / A2 / B / C / D: SICK-NL 83,18 / 83,50 / 81,54 / 81,79 / 82,87; DBRD@512 95,31 / 95,33 / 95,38 /
  94,90 / 95,45; SQuAD-NL 81,49 / 80,48 / 81,27 / 80,69 / 81,70; CoNLL-2002 90,06 / 90,73 / 91,44 / 90,46 / 90,40; POS LassySmall
  97,77 / 97,88 / 97,74 / 97,92 / 97,72; POS Alpino 97,69 / 97,57 / 97,75 / 97,55 / 97,62; BLiMP-NL 93,26 / 93,21 / 93,60 / 94,11 /
  93,46. **A − A2** (alleen een andere seed): tot 1,0 punt (SQuAD), 0,7 (CoNLL). Oordeel tegen A: B beter op CoNLL (+1,38),
  C beter op BLiMP (+0,85), verder overal "gelijk"; D nergens beter. B en C vallen allebei 1,4–1,6 lager op SICK-NL
  (binnen de drempel). C (16 lagen) traint ~13% sneller (0,225 tegen 0,26 s/stap). Twee bugs onderweg: Google's
  `healthagent` vulde `/var/log` op mbert-mix w1/w2; een apostrof in een `:?`-melding van `eval_v3.sh` slikte de
  variabelen in (fix `356f8f2`); c en d zijn daarom op mbert-corpus geëvalueerd met dezelfde venvs (fingerprint gecontroleerd).
- **dmbert v3, replay-toets geslaagd** (20 nov 19:58; mbert-jax `v3` @ `d0fd800`, rapport `mbert-ops/dx/v3-replay/report.md`).
  Vanaf v2's checkpoint 250.000 dezelfde batches tot 350.000 in bf16 met z-loss 1e-4 en float32 attentie-logits/softmax:
  **0 overgeslagen stappen** (v2 in bf16 had drie bursts in dit bereik), loss per 10k-blok −0,003 … +0,003 tegen v2's
  float32-stukken, EVAL +0,002 … +0,003 (eis ≤ 0,010); 0,26 s/stap (+20% tegen gewone bf16). De vormablatie (A, B, C, D, A2;
  Yeb: twee VM's) gebruikt de fix. Eerste start van de ablatie faalde 20:00 bij de staging: mbert-mix w2 had 2,4 GiB vrij,
  doordat Google's container `healthagent` tegen zijn limiet van 512 MB liep en de kernel ~200 MB/min OOM-meldingen in
  `/var/log/kern.log` en `syslog` schreef (2 × 22 GB). Herstel: `sudo docker restart healthagent` en de twee logs leeg
  (w1, w2); herstart 20:11 als `v3a1120e`.
- **EU AI Act en dmbert** (14 nov; rapport `mbert-ops/notes/eu-ai-act-dmbert.md`, meetscripts `mbert-ops/notes/eu-ai-act/`;
  geen juridisch advies): dmbert-230m (~2,2e20 FLOP, 230M parameters) is vrijwel zeker geen GPAI-model (criterium van de
  Commissie > 1e23 FLOP én taal genereren), dus art. 53 geldt niet; RobBERT-2026 (4,5e19 FLOP) evenmin — hun claim is
  vrijwillig en gaat over de herkomst van de data. Het verschil zit in auteursrecht (art. 15o Aw / art. 4 DSM: TDM alleen
  zonder machineleesbare opt-out) en AVG. Steekproef CulturaX-nl (226.847 documenten): 9,3% zonder URL (OSCAR-2019),
  ~14% (10–18%) van de rest van hosts die nu AI-crawlers weren; filteren kost ~22–33% van de documenten. Checklist voor
  een volgende versie (§4.2): classificatie op de kaart, datakeuze, opt-out-filter per host met datum, geen URL/piraterij
  eruit, PII-regexen, dedup + memorisatietest, samenvatting volgens het template, auteursrechtbeleid; ~een werkweek.
  - **Yeb (14 nov ~15:00): `dmbert-230m-culturax` gated** (`gated="auto"`: inloggen en voorwaarden accepteren; HF-commit
    `61683aa`), kaart aangevuld met "Opt-outs and personal data" (niet op TDM-reserveringen of PII gefilterd) en
    de compute-schatting tegenover de 1e23-drempel. Op Yebs verzoek de steekproefcijfers en de uitnodiging aan
    rechthebbenden (plus "volgende versie gepland") weer van de kaart en de HF-geschiedenis gesquasht (1 commit, `3f8df2e`); bron
    `mbert-jax` `hf-release` `8ea1a92` (commit geamend en force-pushed, zonder de cijfers).

- **T3o (T3's model op v2's opt-out-data) helpt tegen v2 en is gelijk aan T3; gepubliceerd als
  [`yhavinga/dmbert-317m-fineweb2-optout`](https://huggingface.co/yhavinga/dmbert-317m-fineweb2-optout)** (6 dec; Yebs
  akkoord 1 dec, publicatie 5 dec; openbaar, ongegated zoals `dmbert-230m-fineweb2-optout`; in de collectie naast dat
  model). Run `t3o/t3-fw2optout-317m` op mbert-corpus, 1 dec 10:19 – 6 dec 01:00 (4,6 dagen, ~0,30 s per stap), 1.306.000
  stappen (cooldown vanaf 1.040.000, ~2,2 passes), bf16 de hele run, 0 overgeslagen stappen, één losse gradiëntpiek
  (2,31 bij 836.350). Keten `mbert-ops/scripts/t3o_run.sh` (gemaakt uit `t3_run.sh`), code `t3` @ `3fb7f33`
  (`experiments/t3o/`, protocol vóór de eerste stap); data opnieuw gestaged met v2's eigen code en per worker gelijk aan
  v2's shares (100.687.582 documenten). Beslisregel van T3, gemiddelden over 42–46 (POS 42–44):
  **vraag 1, T3o − v2: helpt** — beter op SICK-NL (87,71 tegen 84,26), SQuAD-NL F1 (85,54 / 82,84), CoNLL-2002 (92,90 /
  90,12), POS LassySmall en Alpino; gelijk op DBRD@1024 (96,55 / 95,75), DBRD@512 en BLiMP-NL (94,86 / 94,76).
  **Vraag 2, T3o − T3-tak (CulturaX, zelfde tokens): geen verschil**; alleen CoNLL-2002 slechter (−0,73, drempel 0,67).
  Held-out-verlies (opt-out-test, float32) 0,725 tegen v2 0,760; tijdens de training lag T3o vanaf 100.000 stappen
  steeds 0,025–0,036 onder v2. Memorisatie (v2's steekproef): train − test MLM-verlies +0,0011 [−0,026; +0,029] p 0,94,
  spans helemaal goed 1 / 0 van 3.000: geen memorisatie aantoonbaar. Export (`hf-release-t3` `562143a`, w1-CPU) en
  controles vanaf de Hub met transformers 4.57.1 en 5.23.0: logit-verschil 1,4e-3, top-1 332/332, fill-mask
  "hoofdstad" 0,993; grootte en LFS-sha256 gelijk.
- **`eval_windows.py` in bf16 geeft NaN bij de 317M-modellen** (T3-hoofd, T3-tak en T3o: verlies NaN, accuracy ~0 in de
  held-out-evals van `eval_t3.sh`; de rapporten van T3 en T3o tonen dat, het beslist niet mee). De training draait met
  `--attention-float32` en z-loss; `eval_windows.py` heeft die vlag niet en volgt de bf16 van het checkpoint. Met
  `--compute-dtype float32` geeft T3o normale waarden (opt-out 0,725, CulturaX 0,748). Een losse TPU-job op één
  worker van een v4-32 heeft de single-host-omgeving van `eval_t3.sh` nodig (`TPU_PROCESS_BOUNDS=1,1,1` …); zonder
  faalt de TPU-initialisatie met `SliceBuilder grpc` DEADLINE_EXCEEDED.
- **T3 gepubliceerd als [`yhavinga/dmbert-317m-culturax`](https://huggingface.co/yhavinga/dmbert-317m-culturax)**
  (1 dec; openbaar, gated `auto` zoals de 230M-modellen; in de collectie "Dutch ModernBERT (dmbert)"). `main` = de tak
  (2 epochs, 1.306.000; beter of gelijk bij fine-tuning, SQuAD-NL +1,1 F1 boven `epoch3`), branch `epoch3` = de hoofdrun
  (3 epochs, 1.959.000; lager MLM-verlies, BLiMP-NL 95,50). Omgezet met de T2-route (`hf-release-t3` `a790fef`:
  `stage_release.sh` met `SHAPE_ARGS` en `COMPARE_FILES`; kaart en `publish_t3_hf.py` in `experiments/t3/release/`),
  CPU van mbert-corpus w1/w2. Controles lokaal en vanaf de Hub: 317.106.304 parameters, top-1 332/332, tokenizer-
  bestanden gelijk aan `dmbert-230m-culturax`, fill-mask "hoofdstad" 0,998 / 0,999; grootste logit-verschil JAX–PyTorch
  `epoch3` 6,6e-4, `main` **4,6e-3** boven de eis 2e-3 op één lange tekst (relatief 6e-5, alle andere ≤ 1,2e-4; door
  Yeb geaccepteerd als float32-afronding). Per branch grootte en LFS-sha256 van alle bestanden gelijk aan de export.
  Memorisatie (eigen CulturaX-trainingsdocumenten tegen 1.000 nooit geziene uit `nl_part_00097`): train − test MLM-
  verlies `main` −0,014 [−0,042; +0,014] p 0,31, `epoch3` −0,012 [−0,039; +0,015] p 0,39; spans helemaal goed 0 / 2 en
  0 / 3 van 3.000; geen memorisatie aantoonbaar, ook niet na het derde epoch.
- **T3 helpt (vraag 1, beslissend): beter dan T2 op SICK-NL, SQuAD-NL, CoNLL-2002 en BLiMP-NL, nergens slechter**
  (1 dec 01:16; keten `t3a1201a`, `t3` @ `dab2d07`; rapport `mbert-ops/dx/t3/report.md`). Hoofdrun tot 1.959.000 (1,5×
  de data van T2), EVAL-verlies 0,666, 0 NONFINITE en 0 overgeslagen stappen over de hele run. T3-hoofd tegen T2
  (gemiddelde seeds 42–46, POS 42–44; drempel seed-range 42–44 of |A − A2|): DBRD@1024 96,45 / 96,12 (+0,33, gelijk),
  **SICK-NL 88,52 / 86,75 (+1,76 > 1,40)**, DBRD@512 +0,54 (gelijk), **SQuAD-NL F1 85,58 / 84,41 (+1,17 > 1,02)**,
  **CoNLL-2002 93,83 / 91,80 (+2,04 > 0,67)**, POS LassySmall +0,26 en Alpino +0,12 (gelijk), **BLiMP-NL 95,50 / 94,94
  (+0,56 > 0,50)**. Vraag 3 (hoofd tegen tak, het derde epoch en 1,5× de data): overal gelijk behalve **SQuAD-NL −1,11
  (slechter)**; de tak (decay vanaf 1,04M tot 1,306M) was op SQuAD-NL beter (86,69). Lessen: de grotere vorm wint, de
  extra data in het derde epoch niet; DBRD@1024 paste voor 317M niet bij 12 per chip (amendement 2); een oude werkkopie
  in `/dev/shm` op w0 blokkeerde de eind-eval (8 GB nodig).
- **T3-tak helpt (voorlopig, vraag 2, beslist niets)** (27 nov 17:12; keten `t3a1122b` → na amendement 2 `t3a1127a`,
  `t3` @ `dab2d07`; rapport `mbert-ops/dx/t3/report-branch.md`). De tak (epoch 2 vanaf 1.040.000, decay tot 1.306.000 =
  T2's tak 2, zelfde data en tokens) tegen T2; gemiddelde over seeds 42–46 (POS 42–44), drempel = seed-range 42–44 of
  |A − A2|: DBRD@1024 96,69 / 96,12 (+0,57, drempel 0,85: gelijk), SICK-NL 88,20 / 86,75 (**+1,45 > 1,17: beter**), DBRD@512
  +0,63 (gelijk), SQuAD-NL F1 86,69 / 84,41 (**+2,28 > 1,02: beter**), CoNLL-2002 93,63 / 91,80 (**+1,83 > 0,67: beter**), POS
  LassySmall +0,21 en Alpino +0,10 (gelijk), BLiMP-NL 95,01 / 94,94 (gelijk). Oordeel **helpt**, nergens slechter: de
  grotere vorm (18 × 1152, GeGLU 2944, 317M) is bij dezelfde data en tokens beter dan T2. EVAL-verlies tak 0,686 bij
  1,3M; 0 NONFINITE over de hele run. De DBRD@1024-fine-tune van T3 paste niet bij 12 per chip (amendement 2, 6 × 8).
  De hoofdrun (tot 1.959.000, 1,5× de data) loopt sinds 17:13; DONE ~wo 2 dec.

## Literatuur, kort

- **CulturaX tegen FineWeb-2**: FineWeb-2 geldt als iets beter, maar alleen gemeten met decoders op andere talen
  (FineWeb-2-paper arXiv:2506.20920: Duits 17,0 tegen 16,4; HPLT v2 arXiv:2503.10267: gelijk op Noors). Voor
  Nederlands en encoders geen meting gevonden. FineWeb-2 heeft meer data, recentere crawls, PII-anonimisering, een
  duidelijkere licentie en een HQ-subset. OSCAR (een bron van CulturaX) is sinds augustus 2025 "temporarily
  suspended", zonder opgegeven reden; de melding verwijst naar de Franse auteursrechtuitzonderingen.
- **Projecten op FineWeb-2** (mmBERT 2509.06888, MrBERT 2602.21379, ModernGBERT 2505.13136, moBERTo 2606.22722,
  MoganBert-TR 2608.25768): alle encoders verlagen de mask-rate in de laatste fase (30 → 15 → 5%, of 30 → 10%) en
  schakelen dan over op betere data. Lange context kost soms iets op korte taken (MoganBert-TR: decay eindigen op 1024
  +0,49 TrGLUE). Strikt filteren op educatieve waarde schaadt classificatie (EuroBERT 2503.05500). Kleine encoders
  verzadigen mogelijk vroeg (ModernGBERT-134M na ~72 mld tokens).
- **Rehydration** (FineWeb-2): duplicaten opnieuw opnemen naar een kwaliteitssignaal uit de clustergrootte. Voor
  Nederlands filtert FineWeb-2 78% van de unieke documenten weg en 45% bij 17 kopieën. Bij max 3 herhalingen
  1,59× zoveel documenten. Bij ons budget (minder dan één epoch) werkt het als gewogen selectie.
- **FLAN met gemaskeerde antwoorden** (ModernBERT-Large-Instruct 2502.03793): helpt zero-shot via de MLM-head
  (MMLU 43,1); voor gewone fine-tuning neutraal tot negatief (EuroBERT). Gebruik `Open-Orca/FLAN`, cap per taak,
  haal de SICK-taken uit NIv2.
- **UltraBERT** (2610.15028): lage masking is het best voor classificatie (GLUE 89,8 bij 3%, 87,5 bij 50%). Gemengde
  maskeerniveaus met één gedeelde head gedragen zich als hun gemiddelde; aparte heads per niveau zijn beter
  (89,4 tegen 88,9). Lage fine-tune-LR.


## Besluiten

| datum | besluit |
|---|---|
| 2026-10-31 | lange documenten opknippen, niet afkappen; opnieuw vanaf stap 0 (`chunk1024`) |
| 2026-11-02 | eerst mix afmaken, dan de 2048-fase met 1024-controle, dan beslissen over de hertraining |
| 2026-11-02 | DBRD@512 houden voor vergelijkbaarheid; beslisregel 2048 met gepaarde venster-eval (amendement 1) |
| 2026-11-02 | budget A: 653.000 stappen per corpus; CulturaX-run hergebruiken; mC4 doet mee |
| 2026-11-02 | corpusruns zuiver (zelfde recept als de CulturaX-run); verbeteringen pas in een latere eindrun |
| 2026-11-02 | tweede on-demand v4-32 (`mbert-corpus`); corpusruns met mix (gok op de 100k-uitslag) |
| 2026-11-04 | mix verloor op 653k: mC4 opnieuw met 15%; FineWeb-2-mix afmaken, daarna met 15%; LR-sweep; aparte heads bouwen |
| 2026-11-04 | voorrang: mix met aparte heads vóór FineWeb-2 met 15% |
| 2026-11-07 | beter zero-shot telt op zichzelf niet als reden voor FLAN; FLAN alleen als het fine-tuning (DUMB) verbetert zonder te schaden (amendement 1 van het FLAN-protocol, vóór arm F) |
| 2026-11-07 | proef FineWeb-2 met rehydration (tot 3 herhalingen) bij 15%, 653k-schema tot stap 300.000, tegen FineWeb-2 en CulturaX op 300k; op mbert-mix na de DUMB van FineWeb-2 15% |
| 2026-11-08 | proef CulturaX 70% + GPT-NL Public Corpus 30% (alleen de collecties die oorspronkelijk Nederlands zijn, KB en archieven inbegrepen, geen grens bij 1950), 15%, tot 300k; op mbert-mix na run R |
| 2026-11-08 | extra Nederlandse evals met vrije datasets: BLiMP-NL (zero-shot), SQuAD-NL, CoNLL-2002 NER, UD-POS |
| 2026-11-09 | maskering in de eindrun: 15% losse tokens, niet mix; het verlies op SICK-NL (−4) weegt zwaarder dan de winst op QA (+1,4–2) en NER (+0,6) |
| 2026-11-09 | eindrun: `hebban.nl` (bron van DBRD) eruit, met een URL-blocklist op alle webcorpora; beslissing over GPT-NL volgens het evaluatieprotocol met alle datasets |
| 2026-11-09 | eindrun met een WSD-schema: na de warmup een constante LR, met een decay-tak na 1 epoch en een na 2 epochs uit dezelfde run; de 1-epoch-tak wordt ook vergeleken met S (cosine); welke tak het eindmodel wordt, volgt uit het protocol |
| 2026-11-10 | eindrun zonder GPT-NL (met de vooraf vastgelegde regel: DUMB "geen verschil", SQuAD-NL beter, BLiMP-NL slechter) |
| 2026-11-10 | eindrun: na een burst van 178 overgeslagen stappen (289,4k–290,2k, hoogstens 2 op rij) bf16 laten doorlopen; float32 pas bij ≥10 op rij, zelfstop of achteruitgang van loss/EVAL |
| 2026-11-14 | eindmodel T2 publiceren als **`yhavinga/dmbert-230m-culturax`** (de oude vervangen): eerst conversie + gelijkheidstest + conceptkaart in een privé staging-repo, daarna in één commit naar de publieke repo en `super_squash_history` |
| 2026-11-14 | opt-out-gefilterde FineWeb-2-nl (repo `fineweb2-nl-optout`, crawls t/m CC-MAIN-2023-23): onbereikbare hosts en robots.txt-fouten **niet** uitsluiten (geen opt-out bekend); piraterijlijst eruit; elk document krijgt `optout`, `optout_reasons`, `host_status`, `optout_checked_at`, `pii_replaced`; `kept/` = trainingsset |
| 2026-11-15 | dmbert v2: alleen `kept/train` (≥ 40 mld tokens), exact het recept van T2 (1.306.000 stappen), beslisregel vervangen/naast/opnieuw vóór de start vastleggen, naam `yhavinga/dmbert-230m-fineweb2-optout` |
| 2026-11-16 | dmbert v2: de rest van de run in float32 (na drie bf16-bursts; ~+18 u) |
| 2026-11-20 | dmbert v2 publiceren als `yhavinga/dmbert-230m-fineweb2-optout` (publiek, ongegated; de opt-out-dataset blijft privé); T2- en v2-kaart gelijkvormig met wederzijdse verwijzing |
| 2026-11-20 | dmbert v3: z-loss + float32 attentie-logits/softmax (geen QK-norm, blijft ModernBertForMaskedLM); eerst een replay-toets (v2 stap 250k–350k in bf16); vormablatie op CulturaX (A huidig, A2 seed 43 voor pretrainingsruis, B diep-smal, C brede MLP, D meer globale attentie; ~230M, 100k stappen); tokenizer (a) met gerepareerde special tokens (`<mask>` met lstrip, eigen `<pad>`) |
| 2026-11-21 | dmbert v3: vorm **C** gekozen uit de ablatie (16 lagen × 1024, GeGLU 2560, globaal elke 3e; BLiMP +0,85, ~13% sneller, nergens slechter dan A binnen de drempel) |
| 2026-11-21 | eindrun dmbert v3 heet **T3**: opgeschaalde vorm C van 18 lagen × 1152, 18 heads, GeGLU 2944, globaal elke 3e (317M); 1,5× de data van T2 (1.959.000 stappen, ~3 epochs CulturaX-nl), z-loss + fp32-attentie, tokenizer (a), WSD met een cooldown-tak na 2 epochs (1.040k → 1.306k, vergelijkbaar met T2), held-out vooraf uit de training met hashbewijs |
| 2026-11-22 | T3 is een nieuw model naast T2 (`yhavinga/dmbert-317m-culturax`), geen vervanging; 5 seeds (42–46) voor DBRD@1024/512, SICK-NL, SQuAD-NL en CoNLL-2002 (POS 42–44), verschil op de gemiddelden van 42–46 en drempel op de seed-ranges van 42–44; smoke-test met een float32-stuk |
| 2026-11-27 | T3 amendement 2: DBRD@1024 in de evaluatie met batch 6 × 8 accumulatie in plaats van 12 × 4 (zelfde effectieve batch 192, LR en epochs; 317M bij 12 per chip vraagt 31,46G HBM op een 30,75G v4-chip) |
| 2026-12-01 | T3 gepubliceerd als `yhavinga/dmbert-317m-culturax` (`main` = 2-epoch-tak 1.306.000, branch `epoch3` = 1.959.000); start **T3o** (T3's 317M-vorm en recept op v2's opt-out-gefilterde FineWeb-2-nl, 1.306.000 stappen) |
| 2026-12-05 | T3o gepubliceerd als `yhavinga/dmbert-317m-fineweb2-optout` (publiek, ongegated) |

## Beslisregel GPT-NL in de eindrun (archief, 2026-11-09)

  - Basis is de uitkomst van `decide_g.py` volgens `experiments/gptnl/protocol.md`, G tegen X op 300k.
  - Toetsen voor de extra evals: SQuAD-NL F1, CoNLL-2002 F1, POS LassySmall en POS Alpino met de regel van
    dumb-extra (verschil van de gemiddelden groter dan de grootste seed-range); BLiMP-NL "slechter" bij meer dan
    0,5 punt lager.
  - (1) "GPT-NL schaadt" → zonder GPT-NL.
  - (2) "GPT-NL helpt" → met GPT-NL, tenzij een extra eval met die toetsen slechter is; dan zonder.
  - (3) "geen verschil" → met GPT-NL alleen als minstens één extra eval beter is en geen enkele slechter; anders
    zonder, dus het beproefde recept van S. DBRD@1024 wordt gerapporteerd en beslist niet mee.
