# Ontwerp: FLAN met gemaskeerde antwoorden in de decay van Dutch ModernBERT 230M

Status: ontwerp, 2026-11-03; gebouwd en getest onder tag `exp/flan-decay` (zie `docs/LEARNINGS.md`, "FLAN in de decay").
Code gelezen op commit `9f0b278`. Metingen in dit document zijn lokaal gedaan op kleine steekproeven.

Labels: **[gemeten]** = lokaal gemeten; **[code]** = gelezen in de code; **[lit]** = uit een bron,
zie de bronnenlijst; **[voorstel]** = eigen ontwerpkeuze.

## 1. Vraag en hypothesen

Vraag: geeft een decay-fase met (a) webtekst op een lage mask-rate en (b) een aandeel FLAN-voorbeelden
met gemaskeerd antwoord een betere Nederlandse encoder dan dezelfde decay met alleen webtekst?

- H1 (fine-tuning): geen schade op DUMB (DBRD, SICK-NL). Een winst is mogelijk maar de literatuur
  verwacht hooguit weinig (EuroBERT mat schade bij 1,2% instructiedata in de annealing).
- H2 (zero-shot): de MLM-head kan Nederlandse classificatietaken zero-shot oplossen ("generative
  classifier", zoals ModernBERT-Large-Instruct); zonder FLAN ligt dat dicht bij kans.

## 2. Data

### 2.1 Bron: `Open-Orca/FLAN`, niet `philschmid/flanv2`

| | `philschmid/flanv2` | `Open-Orca/FLAN` |
|---|---|---|
| omvang | 20 bestanden `*.jsonl.gz`, samen 156,7 GB gecomprimeerd [gemeten, HF tree-API] | ~296 GB parquet volgens de card; tree-API telde >= 205 GB |
| kolommen | `inputs`, `targets`, `task`; `task` is alleen de submix (`flan`, `t0`, `niv2`, `cot`, `dialog`) [gemeten] | `inputs`, `targets`, `_template_idx`, `_task_source`, `_task_name`, `_template_type` [gemeten] |
| tekens buiten de T5-vocab | vervangen door `⁇` (U+2047): in steekproeven van 2.000 rijen 1,8% (cot) tot 60% (niv2_fs) van de rijen [gemeten] | intact (Yoruba-diacritieken staan erin); 0,0% rijen met `⁇` in drie shards (niv2/flan/t0, 1,07 M rijen) [gemeten] |
| per taak filteren/cappen | niet mogelijk | wel; niv2_zsopt: 1.556 taken, 5.030.900 rijen, max 6.500 per taak [gemeten] |
| card-licentie | apache-2.0 (tag van de fork) | cc-by-4.0, "subject to all the same licensing of the component datasets" |

Gevolg: gebruik `Open-Orca/FLAN`, alleen de zero-shot-varianten (`*_zsopt_data`, `*_zsnoopt_data`) voor de proef.
Few-shot-varianten zijn lang (flan_fs_noopt: 16% van de voorbeelden > 1024 tokens [gemeten]).
Bij puur streaming husselt `shuffle` alleen de bestandsvolgorde en een kleine rijbuffer, zodat een korte fase vooral één of twee submix-bestanden zou zien; daarom bouwen we de mix offline met een cap per taak.

### 2.2 Filters [voorstel, tenzij anders vermeld]

1. **Lekken DUMB.** Verwijder `task1612_sick_label_classification`, `task1613_sick_given_category_generate_sentence`,
   `task1614_sick_text_modify`, `task1615_sick_tclassify_b_relation_a` (samen 5.548 rijen in niv2_zsopt [gemeten]).
   Van de 1.800 paren van task1612 staan er 18 als paar in de SICK-NL-test (via `sentence_A_original`/`sentence_B_original`
   van `maximedb/sick_nl`), 857 in de eerste 2.000 rijen van de SICK-NL-train, en 1.776 delen een zin met de test
   (SICK hergebruikt zinnen over paren) [gemeten]. Het is dus vooral Engelse SICK-train met labels:
   geen groot testlek, wel een taakvoorsprong op SICK-NL. DBRD/Hebban: geen taak gevonden in de NIv2-takenlijst
   (1.614 taken) [gemeten].
2. **Regel "geen GPT/Claude als generator".** Volgens de metadata van de Data Provenance Initiative is geen component door
   GPT-3/3.5/4 of Claude gegenereerd [gemeten in de DPI-summaries], maar twee randgevallen: MOCHA (NIv2, kandidaten door
   GPT-2 volgens DPI) en HellaSwag (Flan 2021; foute eindes "generated from OpenAI GPT", Zellers et al. 2019, App. B).
   Voorstel: beide weglaten (klein).
3. **Lengte.** Voorbeeld (`<s>` + inputs + scheiding + targets + `</s>`) <= 1024 tokens, anders weglaten, niet afkappen.
4. **Antwoordlengte.** Antwoord <= 16 tokens: volledig maskeren; langer: zie 3.3.
5. **Cap per (taak, template-type)**, zodat ~1.800 taken elk ongeveer evenveel bijdragen; voor de proef ~1.000.
   Zonder cap is een steekproef vooral vertaling: `flan_zsopt_data` heeft 70 taken en 38.970.972 rijen, waarvan
   wmt16 cs-en 9,45 M, wmt14 fr-en 9,45 M, wmt16 de-en 4,30 M, ru-en 2,38 M, fi-en 1,96 M; mediaan per taak 38.004
   [gemeten, `_task_name` van alle 83 shards]; WMT is 72,7% van de rijen. `t0_zsopt_data`: 193 (prompt-)taken,
   41.652.381 rijen, waarvan amazon_polarity 75,6% (78,3% met de andere review-sentimenttaken) [gemeten, 131 shards].
   niv2_zsopt is al gecapt (max 6.500 per taak).
6. **Talen.** De WMT-taken (cs, de, fi, fr, ro, ru, tr) en de niet-Engelse NIv2-taken brengen tekst in andere talen
   dan Nederlands en Engels; voorstel: weglaten, behalve de Nederlandse NIv2-taken (task1543-1546 conll2002 nl,
   task1133 xcsr_nl, task409 mickey_nl: samen 26.132 rijen in niv2_zsopt [gemeten]).
   Let op: Engelse review-sentiment (amazon_polarity, imdb, yelp) is taakverwant aan DBRD. Geen lek, wel een
   taakvoorsprong; na capping klein, maar noteer het bij de uitkomst op DBRD.
7. **Licentie** (optioneel, voor een gepubliceerde eindrun): zie 5.

### 2.3 Omvang en tokens [gemeten op steekproeven van 2.000 rijen uit het begin van elk philschmid-bestand; niet representatief per taak]

| submix (zs) | inputs mediaan | antwoord mediaan | antwoord <= 4 tokens | antwoord-aandeel van de tokens | > 1024 |
|---|---|---|---|---|---|
| flan_zs_opt | 66 | 8 | 42,7% | 20,8% | 3,9% |
| t0_zs_opt | 210 | 3 | 66,8% | 4,6% | 4,3% |
| niv2_zs_opt | 129 | 6 | 42,8% | 7,6% | 1,8% |
| cot_zs_opt | 61 | 28 | 0% | 36,5% | 0% |
| dialog_zs_opt | 108 | 31 | 0,7% | 21,4% | 0% |

Tokens per woord (witruimte-woorden) met `yhavinga/dutch-llama-tokenizer` [gemeten]:
Nederlandse FineWeb-2 (900 docs) 1,531; Engelse FineWeb (1.000 docs) 1,548; FLAN-inputs 1,45-1,75 (niv2 hoger door
niet-Engelse taken). De tokenizer is voor Engels dus even efficiënt als voor Nederlands.

### 2.4 Nederlands aandeel (verkennend data-onderzoek)

Bruikbaar zonder synthetische LLM-outputs, grotendeels machinevertaling (MT):
- `CohereLabs/aya_collection_language_split`, config `dutch`: train 3.736.938, validation 289.696, test 315.422 rijen
  (nagemeten); 19 deelsets vertaald met NLLB-3.3B, plus templated (Xlel_wd-inst 137.108 uit NL-Wikipedia,
  IMDB-Dutch-instruct 24.992 vertaald met `yhavinga/ul2-large-en-nl`). **SODA-inst eruit** (SODA is gedistilleerd uit
  InstructGPT). Zonder SODA ~0,3 G tokens (schatting bij 4 tekens/token).
- `yhavinga/cnn_dailymail_dutch`, `yhavinga/xsum_dutch` met samenvat-/kop-templates: ~0,4-0,5 G tokens;
  dedupliceren tegen de CNN/DM-deelset van Aya.
- Zelf templaten, door mensen geannoteerd: conll2002 nl, DutchCoLA, MASSIVE nl, VaccinChatNL, MultiEURLEX nl,
  EUR-Lex-Sum, Wiki-Lingua nl, Europarl en-nl: ~0,1-0,3 G tokens.
- `CohereLabs/xP3x` `nld_Latn`: vooral cross-lingual (multi_eurlex 72,7%, Wiki-Lingua 23,3%, Flores 3,0%).
  **Flores dev/devtest weglaten als Belebele de zero-shot-eval is**: de Belebele-passages komen uit FLORES.

Uitgesloten: alle sets van GPT/Claude (BramVanroy dolly/alpaca/ultrachat/no_robots-dutch, GEITje-sets,
Openhermes-2.5-dutch, Bactrian-X, Okapi, m_mmlu/m_arc/m_hellaswag, `nl_wanli`); EuroEval-NL (bevat `dbrd-mini` en
`sick-nl` inclusief test); elke kopie van DBRD of SICK-NL; Hebban-scrapes (bevatten vrijwel zeker DBRD-reviews).
Niet gebruiken voor DUMB-eerlijkheid: SQuAD-NL, WiC-NL, DPR, COPA-NL, DALC, SoNaR (zijn DUMB-train-splits).
Synthetische instructiesets uit andere taalmodellen blijven eveneens buiten beschouwing.

Voor de proef [voorstel]: alleen Engels FLAN, zodat de vraag "helpt FLAN met gemaskeerde antwoorden" niet vermengd
raakt met "helpt Nederlandse MT-taakdata".

## 3. De decay-fase

### 3.1 Mix en masking [voorstel]

- **Tokens:** 90% webtekst, 10% FLAN (gemeten in echte tokens, niet in voorbeelden).
- **Webtekst:** uniform 5% single tokens (mmBERT-decay: 5%; Ettin: 15%; EuroBERT: 10%). Lager dan de 15-50% van onze
  lange runs. In de proef staat de web-rate in beide armen gelijk, dus de keuze beïnvloedt de vergelijking niet.
- **FLAN-instructie:** 0% gemaskeerd (zoals ATP in ModernBERT-Large-Instruct en de SFT van LLaDA: verlies alleen op het antwoord).
- **FLAN-antwoord:** <= 16 tokens: alle antwoordtokens gemaskeerd (80/10/10 niet toepassen: altijd `<mask>`, want bij
  inferentie staat er ook `<mask>`); > 16 tokens: spans met gemiddelde lengte 8 en rate 50% (de bestaande denoiser
  `span_mu8_r50` van `MixedDenoiserCollator._draw_masked`), zodat cot/dialog niet wegvallen.

Aandeel van FLAN in het MLM-verlies (verlies = gemiddelde over alle gemaskeerde tokens, `compute_mlm_loss_and_accuracy`)
[gemeten op de steekproeven, gewogen met de Flan-2022-gewichten 40/32/20/5/3 uit `flan/v2/run_example.py`]:

| FLAN-tokens | web-rate | volledig antwoord | alleen antwoorden <= 16 | 25% van antwoordtokens (bestaande code) |
|---|---|---|---|---|
| 5% | 5% | 12,7% | 4,0% | 3,5% |
| 10% | 5% | 23,5% | 8,1% | 7,1% |
| 10% | 15% | 9,3% | 2,9% | 2,5% |

Antwoordtokens zijn dus een klein deel van het signaal. Het voorstel (antwoord <= 16 tokens volledig, langer 50%,
voorbeelden <= 1024 tokens, zonder `⁇`) maskeert 0,067 tokens per FLAN-token; met 10% FLAN en 5% web is dat 13,0%
van de gemaskeerde tokens, met 5% FLAN 6,6%, met 10% FLAN en 15% web 4,7% [gemeten].
Wie FLAN zwaarder wil laten wegen zonder meer FLAN-tokens, kan de antwoordtokens een verliesgewicht geven; dat is een
extra knop en niet nodig voor de proef.

### 3.2 Formaat van één voorbeeld [voorstel]

```
<s> {inputs} <answer> {targets} </s>
```

- `inputs` en `targets` zoals FLAN ze levert (de FLAN-templates bevatten de instructie, de opties en vaak al
  "Answer:"/"A:"). Apart getokeniseerd en op id-niveau aaneengezet, zoals `FLANTokenizeTransform` nu doet; de
  LLaMA-tokenizer zet dan `▁` voor het eerste antwoordwoord, wat overeenkomt met "Antwoord: positief".
- `<answer>`: nieuw special token, toegevoegd na `<mask>`. `len(tokenizer)` wordt 32.002, `vocab_size` blijft
  32.128 (afronding op 128 in `main()`), dus de parametervormen veranderen niet en `--init-from` blijft werken
  [code]. Functie als het `[unused0]`-anker van ModernBERT-Large-Instruct. Nooit gemaskeerd.
- Alternatief zonder tokenizerwijziging: `</s>` als scheiding (bestaande code). Nadeel: in 653.000 stappen betekende
  `</s>` steeds "einde document"; midden in een segment is dat nieuw.
- Zero-shot-inferentie: `<s> {prompt} <answer> <mask> </s>`, verbalizer-ids vergelijken op de `<mask>`-positie.

### 3.3 Packing en segment-ids [code + voorstel]

- Een FLAN-voorbeeld is één stuk (geen `split_into_pieces`); FirstFitPack zet het met webstukken in dezelfde rij, de
  segment-ids houden de attention blokdiagonaal (zoals nu).
- **Rol per token als eigen feature** in plaats van de `</s>`-heuristiek van `HybridMaskingCollator`:
  `token_role` int8 (0 web, 1 instructie, 2 `<answer>`, 3 antwoord). Grain's `FirstFitPackIterDataset` neemt alleen
  features mee die in `length_struct` staan (`map_structure_up_to(self._length_struct, ...)` in
  `grain/_src/python/dataset/transformations/packing.py`), dus `token_role` moet in `length_struct` en
  `padding_struct`, en ook webstukken moeten het (nullen) leveren.

### 3.4 Aanvoer: één gemengde parquet per host [voorstel]

De bestaande FLAN-route (`--datasets-config` met `format: inputs_targets`) gebruikt `_create_multi_dataset_pipeline`:
streamt van de HF Hub (geen `--data-files-list`; op de v4-32 time-outten HF-reads), tokeniseert met 1 thread
(`num_threads=1`), zonder `ThreadPrefetchIterDataset`, en een resume speelt de interleaver opnieuw af vanaf het begin
[code]. Daarom: offline een gemengde, geschudde parquet per host bouwen met kolommen `text` (web) of `inputs`/`targets`
(FLAN) en `source`, met de tokenverhouding vooraf vastgelegd, en de bestaande single-dataset-route met
`--data-files-list` gebruiken. Grain-state, `data_state_identity`, prefetch en accounting blijven zoals ze zijn.

### 3.5 Stappen en tokens

- Eindrun: decay = 10% van 653.000 = 65.300 stappen x 131.072 slots = 8,56 mld slots; 10% FLAN = 0,86 mld tokens,
  ~4,8 M voorbeelden van gemiddeld ~180 tokens (korte-antwoordvoorbeelden, gemeten).
- Proef: 20.000 stappen = 2,62 mld slots; 10% FLAN = 262 M tokens, ~1,5 M voorbeelden.

### 3.6 WSD of cosine

Bij cosine 4,8e-4 -> 1e-6 over 653.000 stappen is de LR aan het begin van de laatste 10% ongeveer 1,3e-5, 2,6% van
de piek (1e-6 + 4,79e-4 x 0,5(1+cos(0,9π)); `optax.warmup_cosine_decay_schedule` in `create_train_state`). Een "laatste-10%-fase" in een cosine-run krijgt dus weinig LR, en een A/B-proef kan
alleen door een eindcheckpoint opnieuw op te warmen (zoals de 2048-fase). WSD past beter: één stabiele run, daarna
decay-takken met elk hun eigen data en masking (branching), en de decay-data krijgen de hele afbouw vanaf de piek.
MiniCPM (decoder) mat dat SFT-achtige data in de decay meer opleveren dan dezelfde data alleen in SFT, en dat 10%
decay genoeg was; mmBERT en Ettin (encoders) gebruiken een trapezium-schema met een aparte decay, zonder ablatie van
het schema. Nodig: `--lr-schedule wsd` en een manier om een tak te starten met de volledige state (params +
optimizer + stap) van een andere run maar met verse data (`--init-from` neemt alleen de params).

## 4. Codewijzigingen in mbert-jax

Bestaande FLAN-code (`FLANTokenizeTransform`, `InstructionResponseMaskingCollator`, `HybridMaskingCollator`,
`--dataset-format`, `--masking-mode`, `configs/datasets_flan.json`, `configs/datasets_mixed*.json`) is niet geschikt
zoals hij is [code]:
- `FLANTokenizeTransform.map` kapt `inputs` af op `(max_length - 2) // 2` = 511 tokens en houdt het begin; de vraag en
  de opties staan aan het eind. In de steekproeven heeft 7-27% van de inputs meer dan 511 tokens [gemeten].
- Antwoord 25% gemaskeerd: een antwoord van één token wordt in 75% van de voorbeelden niet gemaskeerd.
- Web-rate vast op 0,15 (`HybridMaskingCollator(standard_mask_prob=0.15)` in `main()`), niet combineerbaar met
  `--masking` (`parse_args` weigert dat; test `test_masking_flag_refuses_routes_that_would_ignore_it`).
- `_load_stream_dataset` verwijst in multi-dataset-modus naar `load_interleaved_streaming_dataset`, die niet meer
  bestaat (commit f87e7be); die tak wordt niet bereikt.

Voorgestelde wijzigingen (gebouwd onder tag `exp/flan-decay`):

| bestand | functie | wijziging |
|---|---|---|
| `src/mmbjax/training/packing.py` | `TokenizeTransform.map` | rij met `inputs`/`targets` -> één stuk `<s> inputs <answer> targets </s>`; te lang -> overslaan en tellen; `token_role` voor alle stukken |
| idem | `create_packed_dataset_streaming` | `token_role` in `length_struct` en `padding_struct` (0) |
| idem | nieuwe `DecayCollator(PackedMLMDataCollator)` | web: rate r; instructie: 0; antwoord <= K: alles `<mask>`; > K: `span_mu8_r50`; statistiek (FLAN-segmenten, gemaskeerde antwoordtokens, aandeel in het verlies) zoals `denoiser_stats` |
| idem | `EpochTrackingDataLoader.__iter__` | aparte telling van FLAN-voorbeelden (aantal `<answer>`-ids); `documents_completed` telt `</s>` en telt FLAN-voorbeelden nu mee |
| `scripts/train_minimal.py` | `parse_args`, `create_masking_collator` | `--masking decay` met `--web-mask-rate` en `--answer-full-max`; guard aanpassen |
| idem | `main()` (tokenizer) | `<answer>` toevoegen na `<mask>` (volgorde vast: `<mask>` blijft 32000) |
| idem | `data_state_identity` | masking-parameters en de naam van het mengbestand in de identiteit |
| idem | `create_train_state` | `wsd` (warmup, constant, decay lineair of 1-sqrt) voor een toekomstige eindrun |
| idem | `main()` (restore) | `--branch-from`: volledige state van een andere run, verse data (alleen voor WSD-takken) |
| nieuw `scripts/build_decay_mix.py` | | FLAN selecteren/filteren/cappen, mengen met de webbestanden van een host op tokenverhouding, schudden, parquet schrijven |
| nieuw `scripts/eval_zeroshot_mlm.py` | | zero-shot via de MLM-head (zie 6), modellaad-code van `scripts/eval_windows.py` |
| `tests/test_packing_collator.py` | | rollen overleven packing; antwoord volledig gemaskeerd; instructie nooit; web-rate; `<answer>` nooit gemaskeerd; te lange voorbeelden overgeslagen |
| nieuw `experiments/flan-decay/` | | `protocol.md` (vooraf), start-/eval-/DUMB-scripts naar het model van `experiments/phase2048/` |

## 5. Licenties [gemeten in de DPI-summaries, `Data-Provenance-Collection/data_summaries/Flan Collection (*).json`]

| submix | brondatasets | open (CC/MIT/Apache) | niet-commercieel/onderzoek | custom/aanvraag | niet gespecificeerd |
|---|---|---|---|---|---|
| Flan 2021 | 70 | 32 | 9 | 10 | 19 |
| P3 (T0) | 23 | 14 | 5 | 1 | 3 |
| NIv2 | 346 | 88 | 24 | 38 | 196 |
| CoT | 9 | 9 | 0 | 0 | 0 |
| Dialog | 2 | 2 | 0 | 0 | 0 |

SICK zelf: CC BY-NC-SA 3.0. Voor de proef geen beletsel; voor een gepubliceerd model kan per NIv2-taak het veld
`Source` aan een DPI-licentie gekoppeld worden om alleen open bronnen te houden.

## 6. Proef

Naar het model van `experiments/phase2048/protocol.md`; vooraf vastleggen.

- **S**: het gekozen 653.000-stappen-eindcheckpoint (zoals in de 2048-fase).
- **W** (web): S + 20.000 stappen, `--init-from S`, AdamW, LR 0 -> 1e-4 in 1.000 stappen, cosine naar 1e-6 bij 20.000,
  `--max-length 1024`, 8 per chip, CulturaX-nl via `--data-files-list` met verse data-state, web uniform 5%.
- **F** (web + FLAN): als W, maar de gemengde bestanden (90% web, 10% FLAN in tokens; webrijen in dezelfde volgorde
  als W, FLAN ertussen) en de `DecayCollator`. Zelfde stappen en slots; echte tokens en documenten per arm uit de
  `DATA`-regels.
- Gratis extra: **C** van de 2048-fase (S + 20.000 stappen op de masking van S, verder gelijk) is een controle voor
  "alleen lagere masking": W tegen C.
- Optioneel **F-plain**: dezelfde FLAN-tokens als platte tekst met de web-rate, om "data" en "antwoord maskeren" te scheiden.

Metingen:
1. DUMB: dbrd512 en sicknl512, protocol van `scripts/dumb/finetune.py`, seeds 42-46 (5 in plaats van 3: verwachte
   effecten zijn klein; een DBRD-run kost ~3,5 min).
2. Zero-shot via de MLM-head, Nederlands, 3 vaste templates per taak, verbalizers van één token (gemeten:
   `▁positief`, `▁negatief`, `▁ja`, `▁nee`, `▁misschien`, `▁waar`, `▁A`-`▁D` zijn één token; `neutraal`,
   `onwaar`, `tegenspraak` niet): DBRD-test (positief/negatief), SICK-NL-test (A/B/C met opties), Belebele `nld_Latn`
   (A-D). Score = argmax over de verbalizer-ids; gemiddelde over templates.
3. MLM-verlies op `heldout.parquet` (15% single tokens, `scripts/eval_windows.py`, venster 1024): ondersteunend.

Beslisregel (vooraf vastleggen; "meer dan" strikt; schade eerst):
- **FLAN schaadt** als F op dbrd512 of sicknl512 lager ligt dan W met meer dan de seed-range (max-min) van W in die cel.
- **FLAN helpt fine-tuning** als niet schaadt en F op dbrd512 of sicknl512 boven W ligt met meer dan de grootste van de
  twee seed-ranges.
- **FLAN helpt zero-shot** als niet schaadt en de zero-shot-nauwkeurigheid van F (gemiddelde over templates) op ten
  minste 2 van de 3 taken >= 5 punten boven W ligt.
- Anders **geen meetbaar verschil**: FLAN niet in de eindrun.
- Besloten door Yeb op 2026-11-07, vóór arm F: "helpt zero-shot" alleen telt niet als reden om FLAN op te nemen;
  FLAN komt alleen in de eindrun bij "helpt fine-tuning" (amendement 1 van `experiments/flan-decay/protocol.md`).

Kosten (schatting uit de 2048-fase op mbert-mix, v4-32): ~1,5 uur per arm, 2 armen; DUMB 2 modellen x 2 cellen x 5 seeds;
zero-shot en held-out enkele minuten per model.

## 7. Risico's

- Schade aan fine-tuning (EuroBERT: instructiedata in de annealing verslechterde XNLI/MIRACL).
- Engels verdringt Nederlands: 10% Engelse tokens in een decay op Nederlandse tekst; meten via held-out-verlies.
  Tokenizer zelf geen probleem (1,55 vs 1,53 tokens/woord).
- Lekken: SICK-taken (verwijderen); Belebele (2023) is van na Flan 2022, maar de FLORES-passages waaruit het bestaat zijn
  niet tegen FLAN gecontroleerd (xP3x bevat ze wel); DBRD niet gevonden in de NIv2-takenlijst. Voor een eindrun kan een
  URL-blocklist `hebban.nl` uit CulturaX, FineWeb-2 en mC4 halen.
- Positie-bias: het antwoord staat altijd aan het eind van een segment; bij inferentie ook, dus bewust.
- Weinig signaal: antwoordtokens zijn ~13% van de gemaskeerde tokens bij 10% FLAN en 5% web (3.1); ervaring met dat
  gewicht in encoders is beperkt.
- Licenties: gemengd, zie 5.

## Bronnen

- Clavié, Cooper, Warner (2025), It's All in The [MASK], arXiv:2502.03793 (§2.3, §2.4, Tab. 1-4); model card
  https://huggingface.co/answerdotai/ModernBERT-Large-Instruct; `train.py` in https://github.com/AnswerDotAI/ModernBERT-Instruct-mini-cookbook
- Boizard et al. (2025), EuroBERT, arXiv:2503.05500 (§2.3, §4, Fig. 4, Tab. 6)
- Marone et al. (2025), mmBERT, arXiv:2509.06888 (Tab. 1, §3.2-3.3)
- Weller et al. (2025), Ettin, arXiv:2507.11412 (Tab. 2, §3.3)
- Aghajanyan et al. (2021), Muppet, arXiv:2101.1038 (abstract)
- Aribandi et al. (2022), ExT5, arXiv:2111.10952 (§2.3-2.5, Tab. 4-5)
- Longpre et al. (2023), The Flan Collection, arXiv:2301.13688 (§3.2, §3.6, §4, Fig. 5-6); https://github.com/google-research/FLAN/tree/main/flan/v2 (`run_example.py` r. 65-73)
- Hu et al. (2024), MiniCPM, arXiv:2404.06395 (§4.3, §5, Tab. 1)
- Hägele et al. (2024), arXiv:2405.18392 (abstract)
- Nie et al. (2025), LLaDA, arXiv:2502.09992 (§2.3)
- Zellers et al. (2019), HellaSwag, arXiv:1905.07830 (App. B)
- Longpre et al. (2023), Data Provenance Initiative, arXiv:2310.16787; https://github.com/Data-Provenance-Initiative/Data-Provenance-Collection/tree/main/data_summaries
- https://huggingface.co/datasets/philschmid/flanv2, https://huggingface.co/datasets/Open-Orca/FLAN, https://github.com/allenai/natural-instructions
