#!/usr/bin/env python3
"""The decision rule of T3o (317M, 18 x 1152 on v2's FineWeb-2 opt-out data, 1,306,000 steps), exactly on counts.

    python3 -I experiments/t3o/decide_t3o.py [--bucket gs://.../mbert] [--output decision.json] [--markdown decision.md]

Reuses the loaders, thresholds, comparisons and rule of experiments/t3/decide_t3.py. Arms:
    T3o  t3o-1306000: results of eval_t3.sh in <bucket>/t3o/{dumb,dumb-extra,blimp-nl}/,
         checkpoint <bucket>/t3o/t3-fw2optout-317m/ckpt_keep/1306000
    V2   v2-1306000 (dmbert v2, 230M on the same opt-out data): seeds 42-44 (incl. DBRD@512 and BLiMP-NL) in
         <bucket>/final-v2/ as decide_v2.py reads them; seeds 45 and 46 of the five tasks in <bucket>/t3o/
    T3b  t3-epoch2-1306000 (T3's branch, 317M on CulturaX): decide_t3.load_t3(..., decide_t3.BRANCH)
    A, A2  pretraining noise |mean A - mean A2| from decide_t3.load_noise
Questions (neither decides publication; publishing as yhavinga/dmbert-317m-fineweb2-optout is only on Yeb's word):
    question 1  T3o - V2   size and shape at the same opt-out data and tokens
    question 2  T3o - T3b  corpus at 317M and the same tokens (opt-out against CulturaX)
A missing or inexact result, or one at other settings, is FOUT (exit code 1).
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
for _folder in ("final", "final-v2", "v3", "t3"):
    sys.path.insert(0, str(HERE.parents[1] / _folder))

import decide  # noqa: E402
import decide_t3  # noqa: E402
import decide_v2  # noqa: E402

BUCKET = decide_t3.BUCKET
T3O = {"name": "t3o-1306000", "run": "t3-fw2optout-317m", "step": 1306000}
ARM_ORDER = (("T3o", "T3o"), ("V2", "v2"), ("T3b", "T3-tak"))
QUESTIONS = (("question1", "Vraag 1: T3o − v2"), ("question2", "Vraag 2: T3o − T3-tak"))
PUBLISH_NOTE = "Publiceren als yhavinga/dmbert-317m-fineweb2-optout alleen op Yebs woord."

MEANING_Q1 = {
    "helpt": "317M is op de opt-out data beter dan 230M",
    "geen verschil": "geen meetbaar verschil tussen 317M en 230M op de opt-out data",
    "schaadt": "317M is op de opt-out data slechter dan 230M",
}
MEANING_Q2 = {
    "helpt": "op de opt-out data beter dan op CulturaX",
    "geen verschil": "geen meetbaar verschil tussen de opt-out data en CulturaX",
    "schaadt": "op de opt-out data slechter dan op CulturaX",
}


def checkpoint_of(arm, bucket):
    return f"{bucket}/t3o/{arm['run']}/ckpt_keep/{arm['step']}"


def load_t3o(read, bucket, arm=T3O):
    """T3o's cells: every result in <bucket>/t3o."""
    root = f"{bucket}/t3o"
    cells = {task: decide_t3.load_task(read, arm["name"], task, [(root, decide_t3.seeds_of(task))])
             for task in decide_t3.TASKS if task != "blimp-nl"}
    cells["blimp-nl"] = decide_t3.blimp_cell(decide.load_blimp(read, root, arm["name"], checkpoint_of(arm, bucket)))
    return cells


def load_v2(read, bucket):
    """v2's cells: seeds 42-44 (incl. DBRD@512 and BLiMP-NL) in <bucket>/final-v2, 45 and 46 in <bucket>/t3o."""
    v2_root = f"{bucket}/final-v2"
    cells = {}
    for task in decide_t3.TASKS:
        if task == "blimp-nl":
            continue
        parts = [(v2_root, decide_t3.SEEDS)]
        if task in decide_t3.FIVE_SEEDS:
            parts.append((f"{bucket}/t3o", decide_t3.MORE_SEEDS))
        cells[task] = decide_t3.load_task(read, decide_v2.V_NAME, task, parts)
    cells["blimp-nl"] = decide_t3.blimp_cell(
        decide.load_blimp(read, v2_root, decide_v2.V_NAME, decide_v2.V_CHECKPOINT))
    return cells


def decision(t3o, v2, t3b, noise):
    q1 = decide_t3.question(t3o, v2, noise)
    q2 = decide_t3.question(t3o, t3b, noise)
    return {
        "question1": {**q1, "meaning": MEANING_Q1[q1["verdict"]]},
        "question2": {**q2, "meaning": MEANING_Q2[q2["verdict"]]},
    }


def markdown(arms, noise, d, arm_order=ARM_ORDER, questions=QUESTIONS):
    lines = ["| taak | " + " | ".join(label for _, label in arm_order) + " | ruis |A − A2| |",
             "|---|" + "---:|" * (len(arm_order) + 1)]
    for task in decide_t3.TASKS:
        cells = []
        for key, _ in arm_order:
            cell = arms[key][task]
            spread = decide_t3.range_of(cell)
            cells.append(decide_t3.nl(decide_t3.mean_of(cell)) + ("" if spread is None else f" [{decide_t3.nl(spread)}]"))
        lines.append(f"| {decide_t3.TITLES[task]} | " + " | ".join(cells) + f" | {decide_t3.nl(noise[task])} |")
    lines += ["", "Gemiddelde over de seeds 42–46 (DBRD@1024, DBRD@512, SICK-NL, SQuAD-NL, CoNLL-2002) of 42–44 (POS); "
              "tussen haken de seed-range over 42–44, die in de drempel telt."]
    for key, title in questions:
        q = d[key]
        lines += ["", f"**{title}**", "", "| taak | verschil | drempel | oordeel |", "|---|---:|---:|---|"]
        for task in decide_t3.TASKS:
            c = q["cells"][task]
            lines.append(f"| {decide_t3.TITLES[task]} | {decide_t3.signed(c['difference'])} | "
                         f"{decide_t3.nl(c['threshold'])} | {c['outcome']} |")
        lines += ["", f"Oordeel: **{q['verdict']}** — {q['meaning']}."]
    lines += ["", PUBLISH_NOTE]
    return "\n".join(lines) + "\n"


def main(argv=None, read=decide.read_json):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", default=BUCKET, help="gs://.../mbert or a local directory with the same layout")
    parser.add_argument("--output", default=None)
    parser.add_argument("--markdown", default=None)
    args = parser.parse_args(argv)
    try:
        noise = decide_t3.load_noise(read, args.bucket)
        t3o = load_t3o(read, args.bucket)
        v2 = load_v2(read, args.bucket)
        t3b = decide_t3.load_t3(read, args.bucket, decide_t3.BRANCH)
        d = decision(t3o, v2, t3b, noise)
    except decide.Fout as error:
        print(f"FOUT: {error}")
        return 1
    arms = {"T3o": t3o, "V2": v2, "T3b": t3b}
    text = markdown(arms, noise, d)
    print(text)
    for key in ("question1", "question2"):
        print(f"{key.upper()}: {d[key]['verdict']}; " + "  ".join(
            f"{task} {decide_t3.pct(c['difference']):+.3f} (drempel {decide_t3.pct(c['threshold']):.3f}) {c['outcome']}"
            for task, c in d[key]["cells"].items()))
    print(f"VRAAG 1 (T3o tegen v2): {decide_t3.summary(d['question1'])}")
    print(f"VRAAG 2 (T3o tegen T3-tak): {decide_t3.summary(d['question2'])}")
    if args.output:
        out = {
            "arms": {key: {task: {"values": c["values"], "mean": str(decide_t3.mean_of(c)),
                                  "range": None if decide_t3.range_of(c) is None else str(decide_t3.range_of(c)),
                                  "range_all": str(c["range_all"]) if "range_all" in c else None}
                           for task, c in arm.items()} for key, arm in arms.items()},
            "noise": {task: str(v) for task, v in noise.items()},
            **decide_t3.serializable(d),
        }
        Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    if args.markdown:
        Path(args.markdown).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
