#!/usr/bin/env python3
"""Render unified Hugging Face model cards for the four Dutch ModernBERT (dmbert) models.

Usage:
    python3 scripts/render_model_cards.py          # writes all four MODEL_CARD.md files
    python3 scripts/render_model_cards.py --check  # verifies rendered files match disk
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTION_URL = "https://huggingface.co/collections/yhavinga/dutch-modernbert-dmbert-6ad88daa5fd4ce2106e7901a"
ARXIV_ID = "2612.48583"
PAPER_URL = f"https://arxiv.org/abs/{ARXIV_ID}"
PAPER_TITLE = "Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering"

# Exact 3-seed (seeds 42, 43, 44) evaluation fractions across all six models (plus 317m-culturax epoch3).
SCORES_3SEED: dict[str, dict[str, list[Fraction] | None]] = {
    "dmbert-317m-culturax": {
        "dbrd1024": [Fraction("2052/2112"), Fraction("2034/2112"), Fraction("2037/2112")],
        "dbrd512": [Fraction("2048/2112"), Fraction("2030/2112"), Fraction("2032/2112")],
        "sicknl": [Fraction("4307/4864"), Fraction("4297/4864"), Fraction("4250/4864")],
        "squadnl": [Fraction("7879104060257747/9007199254740992"), Fraction("7798008235250769/9007199254740992"), Fraction("7831376691740513/9007199254740992")],
        "squadnl-em": [Fraction("128/169"), Fraction("127/169"), Fraction("885/1183")],
        "conll2002": [Fraction("8421577790760231/9007199254740992"), Fraction("8458340842505195/9007199254740992"), Fraction("131437810688469/140737488355328")],
        "pos-lassysmall": [Fraction("28457/28995"), Fraction("28441/28995"), Fraction("28447/28995")],
        "pos-alpino": [Fraction("10831/11046"), Fraction("10801/11046"), Fraction("10780/11046")],
        "blimp-nl": [Fraction("7981/8400")],
    },
    "dmbert-317m-culturax-epoch3": {
        "dbrd1024": [Fraction("2037/2112"), Fraction("2044/2112"), Fraction("2030/2112")],
        "dbrd512": [Fraction("2046/2112"), Fraction("2032/2112"), Fraction("2042/2112")],
        "sicknl": [Fraction("4285/4864"), Fraction("4320/4864"), Fraction("4353/4864")],
        "squadnl": [Fraction("3851153474713969/4503599627370496"), Fraction("120077461274003/140737488355328"), Fraction("3852787596521801/4503599627370496")],
        "squadnl-em": [Fraction("860/1183"), Fraction("869/1183"), Fraction("126/169")],
        "conll2002": [Fraction("8437641407129577/9007199254740992"), Fraction("8473346550270687/9007199254740992"), Fraction("8436720573706425/9007199254740992")],
        "pos-lassysmall": [Fraction("28478/28995"), Fraction("28453/28995"), Fraction("28449/28995")],
        "pos-alpino": [Fraction("10810/11046"), Fraction("10804/11046"), Fraction("10804/11046")],
        "blimp-nl": [Fraction("8022/8400")],
    },
    "dmbert-317m-fineweb2-optout": {
        "dbrd1024": [Fraction("2036/2112"), Fraction("2040/2112"), Fraction("2040/2112")],
        "dbrd512": [Fraction("2034/2112"), Fraction("2043/2112"), Fraction("2037/2112")],
        "sicknl": [Fraction("4251/4864"), Fraction("4279/4864"), Fraction("4307/4864")],
        "squadnl": [Fraction("969907035116629/1125899906842624"), Fraction("3826930075533703/4503599627370496"), Fraction("7613956042818805/9007199254740992")],
        "squadnl-em": [Fraction("879/1183"), Fraction("860/1183"), Fraction("872/1183")],
        "conll2002": [Fraction("8380166179647841/9007199254740992"), Fraction("8353414179852103/9007199254740992"), Fraction("8377572003082317/9007199254740992")],
        "pos-lassysmall": [Fraction("28468/28995"), Fraction("28458/28995"), Fraction("28435/28995")],
        "pos-alpino": [Fraction("10808/11046"), Fraction("10801/11046"), Fraction("10801/11046")],
        "blimp-nl": [Fraction("7968/8400")],
    },
    "dmbert-230m-culturax": {
        "dbrd1024": [Fraction("2032/2112"), Fraction("2032/2112"), Fraction("2026/2112")],
        "dbrd512": [Fraction("2024/2112"), Fraction("2035/2112"), Fraction("2027/2112")],
        "sicknl": [Fraction("4257/4864"), Fraction("4220/4864"), Fraction("4252/4864")],
        "squadnl": [Fraction("7667555458059781/9007199254740992"), Fraction("7613077636210253/9007199254740992"), Fraction("7616633491469261/9007199254740992")],
        "squadnl-em": [Fraction("860/1183"), Fraction("867/1183"), Fraction("853/1183")],
        "conll2002": [Fraction("8302763777718727/9007199254740992"), Fraction("8258873862112259/9007199254740992"), Fraction("8259161091377975/9007199254740992")],
        "pos-lassysmall": [Fraction("28424/28995"), Fraction("28350/28995"), Fraction("28384/28995")],
        "pos-alpino": [Fraction("10804/11046"), Fraction("10759/11046"), Fraction("10816/11046")],
        "blimp-nl": [Fraction("7975/8400")],
    },
    "dmbert-230m-fineweb2-optout": {
        "dbrd1024": [Fraction("2035/2112"), Fraction("2011/2112"), Fraction("2028/2112")],
        "dbrd512": [Fraction("2025/2112"), Fraction("2039/2112"), Fraction("2020/2112")],
        "sicknl": [Fraction("4053/4864"), Fraction("4099/4864"), Fraction("4133/4864")],
        "squadnl": [Fraction("3694312622439391/4503599627370496"), Fraction("1877120330944151/2251799813685248"), Fraction("7475102900027035/9007199254740992")],
        "squadnl-em": [Fraction("118/169"), Fraction("824/1183"), Fraction("829/1183")],
        "conll2002": [Fraction("4065306943715885/4503599627370496"), Fraction("4052099512829049/4503599627370496"), Fraction("2029175468927463/2251799813685248")],
        "pos-lassysmall": [Fraction("28297/28995"), Fraction("28279/28995"), Fraction("28301/28995")],
        "pos-alpino": [Fraction("10755/11046"), Fraction("10766/11046"), Fraction("10748/11046")],
        "blimp-nl": [Fraction("7960/8400")],
    },
    "robbert-2023": {
        "dbrd1024": None,
        "dbrd512": [Fraction("2013/2112"), Fraction("2006/2112"), Fraction("1996/2112")],
        "sicknl": [Fraction("4068/4864"), Fraction("4079/4864"), Fraction("4103/4864")],
        "squadnl": [Fraction("7573217729536251/9007199254740992"), Fraction("3815376404971677/4503599627370496"), Fraction("7610617912512659/9007199254740992")],
        "squadnl-em": [Fraction("871/1183"), Fraction("878/1183"), Fraction("875/1183")],
        "conll2002": [Fraction("8171597099409863/9007199254740992"), Fraction("4083415490202427/4503599627370496"), Fraction("8107503003888597/9007199254740992")],
        "pos-lassysmall": [Fraction("28395/28995"), Fraction("28372/28995"), Fraction("28398/28995")],
        "pos-alpino": [Fraction("10752/11046"), Fraction("10761/11046"), Fraction("10796/11046")],
        "blimp-nl": [Fraction("7034/8400")],
    },
    "robbert-2026": {
        "dbrd1024": None,
        "dbrd512": [Fraction("1929/2112"), Fraction("1980/2112"), Fraction("1993/2112")],
        "sicknl": [Fraction("3829/4864"), Fraction("3783/4864"), Fraction("3816/4864")],
        "squadnl": [Fraction("3484483716816347/4503599627370496"), Fraction("860923146737187/1125899906842624"), Fraction("1737223070497401/2251799813685248")],
        "squadnl-em": [Fraction("770/1183"), Fraction("755/1183"), Fraction("779/1183")],
        "conll2002": [Fraction("7758833042241803/9007199254740992"), Fraction("7758833042241803/9007199254740992"), Fraction("3840558709921513/4503599627370496")],
        "pos-lassysmall": [Fraction("28271/28995"), Fraction("28340/28995"), Fraction("28306/28995")],
        "pos-alpino": [Fraction("10770/11046"), Fraction("10723/11046"), Fraction("10753/11046")],
        "blimp-nl": [Fraction("6907/8400")],
    },
}

TABLE_COLUMNS = [
    ("dmbert-317m-culturax", "dmbert-317m-culturax"),
    ("dmbert-317m-fineweb2-optout", "dmbert-317m-fineweb2-optout"),
    ("dmbert-230m-culturax", "dmbert-230m-culturax"),
    ("dmbert-230m-fineweb2-optout", "dmbert-230m-fineweb2-optout"),
    ("robbert-2023", "RobBERT-2023-base"),
    ("robbert-2026", "RobBERT-2026"),
]

TABLE_ROWS = [
    ("dbrd1024", "DBRD, 1,024 tokens", "accuracy"),
    ("dbrd512", "DBRD, 512 tokens", "accuracy"),
    ("sicknl", "SICK-NL", "accuracy"),
    ("squadnl", "SQuAD-NL v1.1", "F1"),
    ("squadnl-em", "SQuAD-NL v1.1", "exact match"),
    ("conll2002", "CoNLL-2002", "entity F1"),
    ("pos-lassysmall", "POS, UD Dutch LassySmall", "UPOS accuracy"),
    ("pos-alpino", "POS, UD Dutch Alpino", "UPOS accuracy"),
    ("blimp-nl", "BLiMP-NL (zero-shot)", "accuracy"),
]


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    card_path: Path
    params_short: str
    params_exact: str
    hub_params_note: str
    shape_row: str
    global_layers: str
    corpus_kind: str  # "culturax" or "fineweb2-optout"
    gated: bool
    lead_tokens: str
    fill_mask_output: str
    steps_row: str
    lr_row: str
    precision_row: str
    nonfinite_row: str
    heldout_row: str | None
    flops_note: str
    protocol_path: str
    run_commit_short: str
    run_commit_full: str


MODELS: list[ModelSpec] = [
    ModelSpec(
        slug="dmbert-230m-culturax",
        card_path=ROOT / "experiments/final/release/MODEL_CARD.md",
        params_short="230M",
        params_exact="230,110,592",
        hub_params_note="~263M",
        shape_row="22 / 1,024 / 16 (head size 64) / 1,536",
        global_layers="0, 3, …, 21",
        corpus_kind="culturax",
        gated=True,
        lead_tokens="about 161 billion tokens (1,306,000 steps, two passes over the corpus)",
        fill_mask_output="This prints `hoofdstad` (0.996), `stad` (0.004), `grootste`, `hoofdplaats` and `gemeente`.",
        steps_row="1,306,000 (~161 billion tokens: two passes over the corpus, each pass shuffled in a different order)",
        lr_row=(
            "warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 "
            "steps to 4.8e-4, constant, then `1 − sqrt(progress)` cooldown to 1e-6 over the last 266,000 steps "
            "(from step 1,040,000)"
        ),
        precision_row=(
            "`bfloat16` compute with `float32` parameters, optimizer state and logits (steps 1,010,000–1,020,000 were "
            "computed in `float32` after a non-finite `bfloat16` burst at step 1,012,690, then resumed in `bfloat16`)"
        ),
        nonfinite_row=(
            "`optax.apply_if_finite` skipped 1,188 of 1,306,000 steps (0.09%), leaving parameters and optimizer state "
            "unchanged"
        ),
        heldout_row=None,
        flops_note="about 2.2·10^20 FLOP",
        protocol_path="experiments/final/protocol.md",
        run_commit_short="7a277cf",
        run_commit_full="7a277cf62dde998814e18974a348944c1bfd80fb",
    ),
    ModelSpec(
        slug="dmbert-230m-fineweb2-optout",
        card_path=ROOT / "experiments/final-v2/release/MODEL_CARD.md",
        params_short="230M",
        params_exact="230,110,592",
        hub_params_note="~263M",
        shape_row="22 / 1,024 / 16 (head size 64) / 1,536",
        global_layers="0, 3, …, 21",
        corpus_kind="fineweb2-optout",
        gated=False,
        lead_tokens="about 163.3 billion tokens (1,306,000 steps, about 2.2 passes over the corpus)",
        fill_mask_output=(
            "This prints `hoofdstad` (0.998), `stad` (0.001), `grootste`, `bekendste` and `belangrijkste`."
        ),
        steps_row="1,306,000 (~163.3 billion tokens: about 2.2 passes over the corpus, each pass in a different order)",
        lr_row=(
            "warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 "
            "steps to 4.8e-4, constant, then `1 − sqrt(progress)` cooldown to 1e-6 over the last 266,000 steps "
            "(from step 1,040,000)"
        ),
        precision_row=(
            "`float32` parameters, optimizer state and logits throughout; compute in `bfloat16` for 280,000 steps "
            "(1–250k, 270k–280k, 320k–340k) and `float32` for 1,026,000 steps (250k–270k, 280k–320k, 340k–1,306k) "
            "after three `bfloat16` non-finite bursts"
        ),
        nonfinite_row=(
            "`optax.apply_if_finite` skipped 34 of 1,306,000 steps (0.0026%), all in `bfloat16` between steps "
            "196,680 and 275,570"
        ),
        heldout_row=None,
        flops_note="about 2.3·10^20 FLOP",
        protocol_path="experiments/final-v2/protocol.md",
        run_commit_short="1498fed",
        run_commit_full="1498fed3304bbd1fe42472d9f279ff848b828c27",
    ),
    ModelSpec(
        slug="dmbert-317m-culturax",
        card_path=ROOT / "experiments/t3/release/MODEL_CARD.md",
        params_short="317M",
        params_exact="317,106,304",
        hub_params_note="~354M",
        shape_row="18 / 1,152 / 18 (head size 64) / 2,944",
        global_layers="0, 3, …, 15",
        corpus_kind="culturax",
        gated=True,
        lead_tokens="about 162 billion tokens on `main` (1,306,000 steps, two passes) and 243 billion on `epoch3` (1,959,000 steps, three passes)",
        fill_mask_output=(
            "With `main` this prints `hoofdstad` (0.998), `grootste` (0.001), `stad`, `helft` and `hoofdplaats`; "
            "with `epoch3` (`revision=\"epoch3\"`) it prints `hoofdstad` (0.999), `stad` (0.001), `grootste`, "
            "`hoofdplaats` and `Amsterdam`."
        ),
        steps_row="`main` 1,306,000 (~162B tokens, 2 passes); `epoch3` 1,959,000 (~243B tokens, 3 passes); each pass shuffled differently",
        lr_row=(
            "warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 "
            "steps to 4.8e-4, then constant; `main` cooled down via `1 − sqrt(progress)` to 1e-6 from step 1,040,000 "
            "over 266,000 steps, while `epoch3` held 4.8e-4 until step 1,560,000 and cooled down over 399,000 steps"
        ),
        precision_row=(
            "`bfloat16` compute throughout with `float32` parameters, optimizer state and logits; query, key, RoPE, "
            "attention logits and softmax in `float32` (`--attention-float32`) plus a z-loss of `1e-4` on masked-token "
            "MLM logits"
        ),
        nonfinite_row="none: 0 skipped steps across the entire run in either revision",
        heldout_row=None,
        flops_note="about 3.1·10^20 FLOP (`main`) and 4.6·10^20 FLOP (`epoch3`)",
        protocol_path="experiments/t3/protocol.md",
        run_commit_short="cfc7102",
        run_commit_full="cfc7102bc504d360063772dad7fdceaa72b48eff",
    ),
    ModelSpec(
        slug="dmbert-317m-fineweb2-optout",
        card_path=ROOT / "experiments/t3o/release/MODEL_CARD.md",
        params_short="317M",
        params_exact="317,106,304",
        hub_params_note="~354M",
        shape_row="18 / 1,152 / 18 (head size 64) / 2,944",
        global_layers="0, 3, …, 15",
        corpus_kind="fineweb2-optout",
        gated=False,
        lead_tokens="about 163.3 billion tokens (1,306,000 steps, about 2.2 passes over the corpus)",
        fill_mask_output="This prints `hoofdstad` (0.993), `stad` (0.004), `hoofdplaats`, `grootste` and `trots`.",
        steps_row="1,306,000 (~163.3 billion tokens: about 2.2 passes over the corpus, each pass in a different order)",
        lr_row=(
            "warmup-stable-decay ([Hägele et al., 2024](https://arxiv.org/abs/2405.18392)): linear warmup over 1,250 "
            "steps to 4.8e-4, constant, then `1 − sqrt(progress)` cooldown to 1e-6 over the last 266,000 steps "
            "(from step 1,040,000)"
        ),
        precision_row=(
            "`bfloat16` compute throughout with `float32` parameters, optimizer state and logits; query, key, RoPE, "
            "attention logits and softmax in `float32` (`--attention-float32`) plus a z-loss of `1e-4` on masked-token "
            "MLM logits"
        ),
        nonfinite_row="none: 0 skipped updates across the entire run",
        heldout_row=(
            "0.725 (masked-token accuracy 82.2%) on the filtered FineWeb-2 Dutch test split (15% tokens masked, "
            "1,024-token windows, `float32`)"
        ),
        flops_note="about 3.1·10^20 FLOP",
        protocol_path="experiments/t3o/protocol.md",
        run_commit_short="1e0bb47",
        run_commit_full="1e0bb479d3c56322c008464e43b03d52e79fcfc7",
    ),
]


def format_cell(vals: list[Fraction], is_blimp: bool, is_best: bool) -> str:
    mean = sum(vals) / len(vals)
    rng = max(vals) - min(vals)
    txt = f"{float(mean) * 100:.2f}" if is_blimp else f"{float(mean) * 100:.2f} [{float(rng) * 100:.2f}]"
    return f"**{txt}**" if is_best else txt


def render_eval_table(current_slug: str) -> str:
    headers = []
    for col_key, label in TABLE_COLUMNS:
        suffix = " *(this model)*" if col_key == current_slug else ""
        if col_key == "dmbert-317m-culturax":
            label = "dmbert-317m-culturax (`main`)"
        headers.append(f"{label}{suffix}")
    lines = [
        "| Task | Metric | " + " | ".join(headers) + " |",
        "|---|---|" + "|".join(["---:"] * len(TABLE_COLUMNS)) + "|",
    ]
    for task_key, task_label, metric_label in TABLE_ROWS:
        is_blimp = task_key == "blimp-nl"
        means = {
            col_key: (sum(SCORES_3SEED[col_key][task_key]) / len(SCORES_3SEED[col_key][task_key]))
            for col_key, _ in TABLE_COLUMNS
            if SCORES_3SEED[col_key][task_key] is not None
        }
        best_mean = max(means.values())
        cells = []
        for col_key, _ in TABLE_COLUMNS:
            vals = SCORES_3SEED[col_key][task_key]
            if vals is None:
                cells.append("—")
            else:
                cells.append(format_cell(vals, is_blimp=is_blimp, is_best=(means[col_key] == best_mean)))
        lines.append(f"| {task_label} | {metric_label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_epoch3_note() -> str:
    ep3 = SCORES_3SEED["dmbert-317m-culturax-epoch3"]
    parts = []
    labels = [
        ("dbrd1024", "DBRD@1024"),
        ("dbrd512", "DBRD@512"),
        ("sicknl", "SICK-NL"),
        ("squadnl", "SQuAD-NL F1"),
        ("squadnl-em", "EM"),
        ("conll2002", "CoNLL-2002"),
        ("pos-lassysmall", "POS LassySmall"),
        ("pos-alpino", "POS Alpino"),
        ("blimp-nl", "BLiMP-NL"),
    ]
    for k, name in labels:
        vs = ep3[k]
        assert vs is not None
        m = float(sum(vs) / len(vs)) * 100
        if k == "blimp-nl":
            parts.append(f"{name} {m:.2f}")
        else:
            r = float(max(vs) - min(vs)) * 100
            parts.append(f"{name} {m:.2f} [{r:.2f}]")
    return (
        "**`epoch3` revision (`revision=\"epoch3\"`, 3 seeds 42–44):** "
        + ", ".join(parts)
        + ". Compared with `main`, `epoch3` reaches a higher zero-shot BLiMP-NL score (95.50 vs. 95.01) and lower MLM "
        "loss, while `main` scores higher on SQuAD-NL F1 (87.00 vs. 85.46)."
    )


def render_frontmatter(spec: ModelSpec) -> str:
    dataset = "uonlp/CulturaX" if spec.corpus_kind == "culturax" else "HuggingFaceFW/fineweb-2"
    corpus_tag = "culturax" if spec.corpus_kind == "culturax" else "fineweb-2"
    lines = [
        "---",
        "language:",
        "- nl",
        "license: apache-2.0",
        "library_name: transformers",
        "pipeline_tag: fill-mask",
        "datasets:",
        f"- {dataset}",
        "widget:",
        '- text: "Amsterdam is de<mask>van Nederland."',
        "tags:",
        "- modernbert",
        "- dutch",
        "- masked-language-model",
        "- encoder",
        f"- {corpus_tag}",
        "- jax",
    ]
    if spec.gated:
        lines += [
            "extra_gated_prompt: >-",
            "  This model was pretrained on Dutch web text (CulturaX) that was not filtered on the text-and-data-mining",
            "  reservations of site owners. By requesting access you agree to use the model in accordance with applicable law,",
            "  including copyright and data-protection law.",
            'extra_gated_button_content: "Agree and access the model"',
        ]
    lines.append("---")
    return "\n".join(lines)


def render_family_table(current_slug: str) -> str:
    rows = [
        ("dmbert-317m-culturax", "317M (18 × 1,152)", "CulturaX `nl` (`hebban.nl` & held-out filtered)", "Gated (`auto`)"),
        ("dmbert-317m-fineweb2-optout", "317M (18 × 1,152)", "FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered)", "Open"),
        ("dmbert-230m-culturax", "230M (22 × 1,024)", "CulturaX `nl` (`hebban.nl` filtered)", "Gated (`auto`)"),
        ("dmbert-230m-fineweb2-optout", "230M (22 × 1,024)", "FineWeb-2 `nld_Latn` (TDM opt-out & PII filtered)", "Open"),
    ]
    out = [
        f"Part of the [Dutch ModernBERT (`dmbert`) collection]({COLLECTION_URL}):",
        "",
        "| Model | Parameters & shape | Pretraining corpus | Access |",
        "|---|---|---|---|",
    ]
    for slug, shape, corpus, access in rows:
        link = f"[`{slug}`](https://huggingface.co/yhavinga/{slug})"
        if slug == current_slug:
            link += " **(this model)**"
        out.append(f"| {link} | {shape} | {corpus} | {access} |")
    return "\n".join(out)


def render_training_data(spec: ModelSpec) -> str:
    if spec.corpus_kind == "culturax":
        if spec.slug == "dmbert-317m-culturax":
            filter_lines = (
                "- **Benchmark filter:** all 45,781 documents from `hebban.nl` (source of the DBRD benchmark) were "
                "excluded by URL host before shuffling.\n"
                "- **Held-out split:** the first 40,000 documents of `nl_part_00097` were removed prior to training "
                "(verified by exact and whitespace-normalized SHA-256 hashes) for held-out evaluation and the "
                "memorization test, leaving **117,306,885 training documents**.\n"
                "- **Opt-outs & personal data:** not filtered on site owners' text-and-data-mining reservations "
                "(`robots.txt`, `tdmrep.json`, `ai.txt`) or personal data beyond CulturaX's own cleaning."
            )
        else:
            filter_lines = (
                "- **Benchmark filter:** all 45,781 documents from `hebban.nl` (source of the DBRD benchmark, 35.6M "
                "tokens) were excluded by URL host before shuffling, leaving **117,346,885 training documents**.\n"
                "- **Opt-outs & personal data:** not filtered on site owners' text-and-data-mining reservations "
                "(`robots.txt`, `tdmrep.json`, `ai.txt`) or personal data beyond CulturaX's own cleaning."
            )
        return (
            "The Dutch configuration (`nl`) of [`uonlp/CulturaX`](https://huggingface.co/datasets/uonlp/CulturaX) "
            "(revision `6a8734bc69fefcbb7735f4f9250f43e4cd7a442e`, 117,392,666 documents, 80.7B tokens with this "
            "tokenizer), combining mC4 3.1.0 and OSCAR 20.19–23.01 ([Nguyen et al., 2024](https://arxiv.org/abs/2309.09400)).\n\n"
            + filter_lines
        )

    return """The Dutch configuration (`nld_Latn`) of [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (revision `af9c13333eb981300149d5ca60a8e9d659b276b9`, Common Crawl snapshots `CC-MAIN-2013-20` through `CC-MAIN-2023-23`, 126,113,527 train documents before filtering). Applying the TDM opt-out and PII pipeline ([`github.com/yhavinga/fineweb2-nl-optout`](https://github.com/yhavinga/fineweb2-nl-optout), commit [`c4ca0c5`](https://github.com/yhavinga/fineweb2-nl-optout/tree/c4ca0c5fccd6bfcc79f59da7851d4d10f28d7d3c)) retained **100,687,582 train documents (73.4B tokens; 79.8% of documents, 82.3% of tokens)** and 22,591 disjoint filtered `nld_Latn` test documents:

- **Machine-readable TDM opt-outs removed:** documents disallowed in `robots.txt` (RFC 9309) for `*` or any of 198 AI crawler/assistant user agents ([`ai.robots.txt`](https://github.com/ai-robots-txt/ai.robots.txt) @ `795e897`), `Content-Signal: ai-train=no` or `Content-Usage` training reservations, W3C `/.well-known/tdmrep.json` (`tdm-reservation: 1`), `/ai.txt` restrictions, domains in the [Apertus blocklist](https://huggingface.co/datasets/swiss-ai/robots-txt-blocked-domains-multilingual) or [Common Crawl Opt-Out Ledger](https://commoncrawl.org/blog/common-crawl-foundation-opt-out-registry), and 725 infringing domains across 33 public EU/USTR/Dutch/Belgian watchlists and blocking orders.
- **Additional PII placeholders:** on top of FineWeb-2's email/IP anonymization, checksum-validated IBANs, payment card numbers, Dutch/Belgian phone numbers, Dutch citizen service numbers (BSN), and Dutch postcode + house-number pairs were replaced with fixed invalid placeholders across 5.4% of kept documents (names in running text were not removed).
- **Benchmark filter & scope caveats:** `hebban.nl` (source of DBRD) was blocked by URL. Hosts whose `robots.txt` was unreachable or returned HTTP errors after retries (22.7% of kept documents), page-level headers/meta tags, natural-language terms of use, and content copied onto third-party hosts without reservations could not be excluded.

<details>
<summary>Opt-out crawl timestamps, host breakdown, and PII replacement counts</summary>

- **Crawl window:** 3,199,045 unique hosts were checked between 2026-11-14 15:49 and 2026-11-15 12:47 UTC from Google Cloud (with retries >= 30 minutes apart), followed by a third `robots.txt` pass from an external non-cloud IP on 2026-11-15 14:04–17:45 UTC for hosts returning cloud-blocked HTTP errors (45,489 tail hosts / 87,903 documents skipped). External blocklists are snapshots of 2026-11-14.
- **Unreachable / error hosts:** 22,828,343 kept documents (22.7% across splits) come from hosts with no readable `robots.txt` (18,629,857 unreachable, 838,013 of 994,068 due to NXDOMAIN/no DNS; 4,198,486 HTTP errors other than 404/410, which indicate no `robots.txt`).
- **PII replacements across kept documents:** 5,910,083 phone numbers (`000-0000000`), 2,940,230 postcodes with house number (`0000 XX` / `0`), 220,125 IBANs (`NL00 BANK 0000 0000 00`), 52,707 BSNs (`000000000`), and 14,521 card numbers (`0000 0000 0000 0000`) across 5,431,005 documents.

</details>"""


def render_memorization(spec: ModelSpec) -> str:
    if spec.slug == "dmbert-230m-culturax":
        return (
            "`dmbert-230m-culturax` was trained on all non-`hebban.nl` Dutch documents of CulturaX, leaving no unseen "
            "CulturaX split for a matched train-vs-held-out test on its own corpus. On the 1,000-pair FineWeb-2 "
            "memorization benchmark used for `dmbert-230m-fineweb2-optout` and `dmbert-317m-fineweb2-optout`, this "
            "model served as the unseen-corpus control (train − held-out MLM loss −0.0208, p = 0.18; 16-token exact "
            "spans 1 vs. 0 of 3,000). On CulturaX itself, `dmbert-317m-culturax`—trained with a 40,000-document "
            "held-out split for up to three passes—showed no measurable memorization either."
        )

    if spec.slug == "dmbert-317m-culturax":
        summary = (
            "Across 1,000 training documents and 1,000 length-matched unseen held-out documents from `nl_part_00097` "
            "(64–1,022 tokens), neither `main` (2 passes) nor `epoch3` (3 passes) reconstructs training documents "
            "better than unseen text on 15% MLM or 16-token span reconstruction: every 95% bootstrap confidence "
            "interval includes 0 and all permutation p-values exceed 0.18."
        )
        table = """| Model | Documents | MLM loss | MLM accuracy | 16-token span accuracy | 16-token spans all right |
|---|---|---:|---:|---:|---:|
| `main` (2 passes) | training / held-out | 0.6607 / 0.6751 | 0.8349 / 0.8311 | 0.1916 / 0.1916 | 0 / 2 of 3,000 |
| | difference [95% CI] | −0.0143 [−0.0422, +0.0139], p 0.31 | +0.0038 [−0.0019, +0.0092], p 0.18 | −0.0001 [−0.0075, +0.0070], p 0.99 | −0.0007 [−0.0017, 0], p 0.50 |
| `epoch3` (3 passes) | training / held-out | 0.6427 / 0.6545 | 0.8381 / 0.8349 | 0.1931 / 0.1936 | 0 / 3 of 3,000 |
| | difference [95% CI] | −0.0118 [−0.0388, +0.0153], p 0.39 | +0.0032 [−0.0024, +0.0087], p 0.25 | −0.0005 [−0.0078, +0.0067], p 0.89 | −0.0010 [−0.0023, 0], p 0.25 |
| `dmbert-230m-culturax` (control: trained on both) | group A / group B | 0.6974 / 0.7065 | 0.8278 / 0.8262 | 0.1866 / 0.1865 | 0 / 2 of 3,000 |
| | difference [95% CI] | −0.0092 [−0.0373, +0.0194], p 0.53 | +0.0016 [−0.0041, +0.0072], p 0.57 | +0.0000 [−0.0073, +0.0073], p 1.00 | −0.0007 [−0.0017, 0], p 0.49 |"""
    elif spec.slug == "dmbert-230m-fineweb2-optout":
        summary = (
            "Across 1,000 length-matched pairs of training documents and unseen filtered FineWeb-2 Dutch test "
            "documents (64–1,022 tokens, mean 383), reconstruction accuracy on training documents is indistinguishable "
            "from unseen documents on both 15% MLM and 16-token span reconstruction (all 95% bootstrap CIs include 0; "
            "all p >= 0.09; sensitivity ~0.03 MLM loss or ~0.6 percentage points MLM accuracy)."
        )
        table = """| Model | Documents | MLM loss | MLM accuracy | 16-token span accuracy | 16-token spans all right |
|---|---|---:|---:|---:|---:|
| `dmbert-230m-fineweb2-optout` *(this model)* | training / held-out | 0.7331 / 0.7319 | 0.8198 / 0.8193 | 0.1769 / 0.1831 | 2 / 0 of 3,000 |
| | difference [95% CI] | +0.0012 [−0.0266, +0.0291], p 0.93 | +0.0004 [−0.0054, +0.0064], p 0.88 | −0.0062 [−0.0130, +0.0009], p 0.09 | +0.0007 [0, +0.0017], p 0.50 |
| `dmbert-230m-culturax` (unseen-corpus control) | FW2 train / FW2 held-out | 0.7497 / 0.7706 | 0.8153 / 0.8122 | 0.1749 / 0.1787 | 1 / 0 of 3,000 |
| | difference [95% CI] | −0.0208 [−0.0509, +0.0087], p 0.18 | +0.0032 [−0.0029, +0.0091], p 0.31 | −0.0039 [−0.0105, +0.0030], p 0.28 | +0.0003 [0, +0.0010], p 1.00 |"""
    else:
        summary = (
            "Across 1,000 length-matched pairs of training documents and unseen filtered FineWeb-2 Dutch test "
            "documents (64–1,022 tokens, mean 383), reconstruction accuracy on training documents is indistinguishable "
            "from unseen documents on both 15% MLM and 16-token span reconstruction (all 95% bootstrap CIs include 0; "
            "all p >= 0.15)."
        )
        table = """| Model | Documents | MLM loss | MLM accuracy | 16-token span accuracy | 16-token spans all right |
|---|---|---:|---:|---:|---:|
| `dmbert-317m-fineweb2-optout` *(this model)* | training / held-out | 0.6951 / 0.6940 | 0.8270 / 0.8274 | 0.1812 / 0.1865 | 1 / 0 of 3,000 |
| | difference [95% CI] | +0.0011 [−0.0263, +0.0287], p 0.94 | −0.0004 [−0.0063, +0.0055], p 0.90 | −0.0053 [−0.0121, +0.0017], p 0.15 | +0.0003 [0, +0.0010], p 1.00 |
| `dmbert-230m-fineweb2-optout` | training / held-out | 0.7331 / 0.7319 | 0.8198 / 0.8193 | 0.1769 / 0.1831 | 2 / 0 of 3,000 |
| | difference [95% CI] | +0.0012 [−0.0266, +0.0291], p 0.93 | +0.0004 [−0.0054, +0.0064], p 0.88 | −0.0062 [−0.0130, +0.0009], p 0.09 | +0.0007 [0, +0.0017], p 0.50 |
| `dmbert-230m-culturax` (unseen-corpus control) | FW2 train / FW2 held-out | 0.7497 / 0.7706 | 0.8153 / 0.8122 | 0.1749 / 0.1787 | 1 / 0 of 3,000 |
| | difference [95% CI] | −0.0208 [−0.0509, +0.0087], p 0.18 | +0.0032 [−0.0029, +0.0091], p 0.31 | −0.0039 [−0.0105, +0.0030], p 0.28 | +0.0003 [0, +0.0010], p 1.00 |"""

    return f"""{summary}

<details>
<summary>Memorization test protocol and full results table</summary>

Each document is scored standalone in `float32` using deterministic per-document masks (three 15% MLM mask seeds and three random 16-token contiguous `<mask>` spans per document). Differences report the mean over the 1,000 matched pairs with 95% bootstrap intervals (10,000 resamples) and two-sided sign-flip permutation p-values (10,000 permutations). This test evaluates 1,000 pairs under masked reconstruction and does not guarantee that no training text could ever be extracted.

{table}

</details>"""


def render_card(spec: ModelSpec) -> str:
    corpus_intro = (
        "the Dutch part of [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX)"
        if spec.corpus_kind == "culturax"
        else (
            "the Dutch part of [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) filtered for "
            "machine-readable text-and-data-mining opt-outs and additional personal-data patterns"
        )
    )

    revisions_block = ""
    if spec.slug == "dmbert-317m-culturax":
        revisions_block = """
This repository provides two checkpoints from the same WSD pretraining run:

| Revision | Steps | Tokens | Corpus passes | Recommended use |
|---|---:|---:|---:|---|
| `main` *(default)* | 1,306,000 | ~162B | 2 | Default for fine-tuning (stronger SQuAD-NL F1, equal or better elsewhere) |
| `epoch3` | 1,959,000 | ~243B | 3 | Lower MLM loss and higher zero-shot BLiMP-NL grammaticality (load via `revision="epoch3"`) |
"""

    fill_comment = (
        f'\n# Or load the 3-epoch checkpoint: pipeline("fill-mask", model="yhavinga/{spec.slug}", revision="epoch3")'
        if spec.slug == "dmbert-317m-culturax"
        else ""
    )

    heldout_tr_row = f"\n| Held-out MLM loss | {spec.heldout_row} |" if spec.heldout_row else ""
    ep3_eval_line = f"\n{render_epoch3_note()}\n" if spec.slug == "dmbert-317m-culturax" else ""

    if spec.corpus_kind == "culturax":
        lim_data = (
            "Trained on Dutch web text (CulturaX: mC4 and OSCAR, derived from Common Crawl). It reflects the biases "
            "of web text and was not filtered for TDM opt-outs or personal data beyond CulturaX's cleaning."
        )
        lic_data = (
            "CulturaX follows the licenses of mC4 ([ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) and "
            "[Common Crawl terms of use](https://commoncrawl.org/terms-of-use)) and OSCAR (CC0 packaging; underlying "
            "texts remain with their authors)."
        )
    else:
        lim_data = (
            "Trained on Dutch web text (FineWeb-2 Common Crawl snapshots 2013–2023). The November 2026 opt-out filter "
            "could not inspect unreachable/error hosts (22.7% of kept documents), page-level headers/meta tags, terms "
            "of use, or third-party reposts, and personal names in running text were not removed."
        )
        lic_data = (
            "FineWeb-2 is released under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) subject to the "
            "[Common Crawl terms of use](https://commoncrawl.org/terms-of-use); underlying texts remain with their "
            "authors."
        )

    return f"""{render_frontmatter(spec)}

# {spec.slug}

A Dutch [ModernBERT](https://arxiv.org/abs/2412.13663) encoder with **{spec.params_short} parameters**, pretrained from scratch with masked language modelling on {corpus_intro} for {spec.lead_tokens} at sequence length 1,024 using JAX/Flax on a Cloud TPU v4-32. This is a base encoder intended to be fine-tuned for sequence classification, token classification (NER, POS), extractive question answering, or retrieval.

**Paper:** [{PAPER_TITLE}]({PAPER_URL})
{revisions_block}
## Model family

{render_family_table(spec.slug)}

## Usage

### Fill-mask

```python
from transformers import pipeline

fill = pipeline("fill-mask", model="yhavinga/{spec.slug}"){fill_comment}
for r in fill("Amsterdam is de<mask>van Nederland.", top_k=5):
    print(r["token_str"], round(r["score"], 3))
```

{spec.fill_mask_output}

> **`<mask>` spacing:** Because this SentencePiece tokenizer attaches leading spaces to words (`▁hoofdstad`) and treats text after a special token as a fresh span (prepending `▁`), write `de<mask>van` **without spaces** in fill-mask strings so the token IDs match pretraining.

<details>
<summary>Token-ID level masking (before punctuation) and character-offset details</summary>

When punctuation immediately follows `<mask>` (`kopje<mask>.`), string tokenization inserts a `▁` before the punctuation. To match pretraining token IDs anywhere, replace the target token ID directly:

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("yhavinga/{spec.slug}")
model = AutoModelForMaskedLM.from_pretrained("yhavinga/{spec.slug}")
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

tok = AutoTokenizer.from_pretrained("yhavinga/{spec.slug}")
model = AutoModelForSequenceClassification.from_pretrained("yhavinga/{spec.slug}", num_labels=2)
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

{render_eval_table(spec.slug)}
{ep3_eval_line}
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
| Layers / hidden / heads / GeGLU | {spec.shape_row} |
| Attention & RoPE | Global every 3rd layer (layers {spec.global_layers}, RoPE base 160,000); 128-token sliding window elsewhere (RoPE base 10,000) |
| Parameters | {spec.params_exact} (`float32` `safetensors`; Hub header displays {spec.hub_params_note} because tied decoder weights are materialized in the file) |
| Pretrained context length | 1,024 tokens (`max_position_embeddings` is 8,192, untrained beyond 1,024) |
| Tokenizer | [`yhavinga/dutch-llama-tokenizer`](https://huggingface.co/yhavinga/dutch-llama-tokenizer) (`LlamaTokenizerFast`, SentencePiece BPE with byte fallback, 32,128 embedding rows; byte-identical across all four `dmbert` models) |
| Special tokens & templates | `<unk>=0`, `<s>=1` (BOS/CLS), `</s>=2` (EOS/SEP), `<pad>=20,277`, `<mask>=32,000`; single input `<s> A`, pair `<s> A <s> B` |

## Training data & recipe

### Data

{render_training_data(spec)}

### Training recipe

| Parameter | Setting |
|---|---|
| Hardware | Cloud TPU v4-32 (16 chips across 4 hosts), data parallel |
| Objective | Masked LM: 15% of non-special tokens selected (80% `<mask>`, 10% random token, 10% unchanged) |
| Batch & packing | 128 × 1,024 positions (131,072 positions/step; ~95% real tokens), packed with block-diagonal document masks and per-document RoPE resets; long documents split into 1,024-token chunks |
| Steps | {spec.steps_row} |
| Optimizer | AdamW (`β1=0.9, β2=0.999, ε=1e-8`), weight decay `0.01` (excluded on norms/biases), global grad clip `1.0` |
| Schedule | {spec.lr_row} |
| Precision | {spec.precision_row} |
| Non-finite updates | {spec.nonfinite_row} |{heldout_tr_row}
| Compute | {spec.flops_note} (`6 × N × D`, well below the `10^23` FLOP EU GPAI threshold) |
| Code & protocol | [`github.com/yhavinga/mbert-jax`](https://github.com/yhavinga/mbert-jax) ([`{spec.protocol_path}`](https://github.com/yhavinga/mbert-jax/blob/main/{spec.protocol_path}), run commit [`{spec.run_commit_short}`](https://github.com/yhavinga/mbert-jax/commit/{spec.run_commit_full})) |

## Memorization test

{render_memorization(spec)}

## Limitations

- Pretrained at sequence length 1,024; longer inputs are accepted by RoPE but were not trained or evaluated.
- {lim_data}
- Monolingual Dutch only; non-`hebban.nl` evaluation benchmarks were not checked for corpus overlap; social bias and safety were not evaluated.

## License

Model weights, configuration, and tokenizer files are released under **Apache 2.0** (as is `yhavinga/dutch-llama-tokenizer`). {lic_data} This encoder does not generate text or redistribute the corpus.

## Acknowledgements

Research supported with Cloud TPUs from Google's [TPU Research Cloud (TRC)](https://sites.research.google/trc/about/).

## Citation

```bibtex
@misc{{havinga2026dutchmodernbert,
  title         = {{{{{PAPER_TITLE}}}}},
  author        = {{Havinga, Yeb}},
  year          = {{2026}},
  eprint        = {{{ARXIV_ID}}},
  archivePrefix = {{arXiv}},
  primaryClass  = {{cs.CL}},
  url           = {{{PAPER_URL}}}
}}
```
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Check that rendered cards match disk without writing")
    args = ap.parse_args(argv)

    mismatched = []
    for spec in MODELS:
        rendered = render_card(spec)
        if args.check:
            if not spec.card_path.exists() or spec.card_path.read_text() != rendered:
                mismatched.append(str(spec.card_path.relative_to(ROOT)))
        else:
            spec.card_path.parent.mkdir(parents=True, exist_ok=True)
            spec.card_path.write_text(rendered)
            lines = len(rendered.splitlines())
            print(f"Wrote {spec.card_path.relative_to(ROOT)} ({lines} lines)")

    if args.check and mismatched:
        print("Out-of-date model cards:", ", ".join(mismatched), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
