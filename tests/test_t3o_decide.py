"""The decision rule of T3o (experiments/t3o/decide_t3o.py) on made-up results: T3o against v2 (size and shape on the
same opt-out data) and against T3-tak (corpus at 317M), with the pretraining noise of the shape ablation."""
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments" / "t3o"))
sys.path.insert(0, str(HERE))

import decide_t3o  # noqa: E402
from test_final_decide import arm_files  # noqa: E402
from test_final_v2_decide import dbrd512_files  # noqa: E402
from test_t3_decide import FIVE_DEFAULTS, five, seeds_45_46, t3_files, three  # noqa: E402
from test_v3_decide import arm as ablation_arm  # noqa: E402

decide_t3 = decide_t3o.decide_t3
decide_v2 = decide_t3o.decide_v2


def t3o_files(root, **numbers):
    arm = decide_t3o.T3O
    dbrd512 = numbers.pop("dbrd512", FIVE_DEFAULTS["dbrd512"])
    return {
        **arm_files(arm["name"], decide_t3o.checkpoint_of(arm, root), **three(numbers)),
        **dbrd512_files(arm["name"], tuple(dbrd512)[:3]),
        **seeds_45_46(arm["name"], {**numbers, "dbrd512": five(dbrd512)}),
    }


def bucket(tmp_path, t3o=None, v2=None, t3b=None, a2=None):
    root = str(tmp_path)
    v2 = dict(v2 or {})
    v2_dbrd512 = v2.pop("dbrd512", FIVE_DEFAULTS["dbrd512"])
    layout = {
        "t3o": {
            **t3o_files(root, **(t3o or {})),
            **seeds_45_46(decide_v2.V_NAME, {**v2, "dbrd512": five(v2_dbrd512)}),
        },
        "final-v2": {
            **arm_files(decide_v2.V_NAME, decide_v2.V_CHECKPOINT, **three(v2)),
            **dbrd512_files(decide_v2.V_NAME, tuple(v2_dbrd512)[:3]),
        },
        "t3": t3_files(decide_t3.BRANCH, root, **(t3b or {})),
        "v3-ablation": {**ablation_arm("A"), **ablation_arm("A2", **(a2 or {}))},
    }
    for where, files in layout.items():
        for relative, result in files.items():
            if where == "v3-ablation" and relative.startswith("blimp-nl/"):
                arm = "A2" if "-a2-" in relative else "A"
                result = {**result, "checkpoint": decide_t3.decide_v3.checkpoint_of(arm, root)}
            path = tmp_path / where / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result))
    return root


def run(tmp_path, root, capsys):
    out, md = tmp_path / "d.json", tmp_path / "d.md"
    code = decide_t3o.main(["--bucket", root, "--output", str(out), "--markdown", str(md)])
    printed = capsys.readouterr().out
    return code, printed, (json.loads(out.read_text()) if out.exists() else None), (md.read_text() if md.exists() else None)


def test_t3o_better_than_v2_and_equal_to_t3b(tmp_path, capsys):
    stronger = {"sicknl": (4300, 4310, 4290), "blimp": 8100}
    code, printed, d, md = run(tmp_path, bucket(tmp_path, t3o=stronger, t3b=stronger), capsys)
    assert code == 0, printed
    assert d["question1"]["verdict"] == "helpt"
    assert d["question1"]["better"] == ["blimp-nl", "sicknl"] and d["question1"]["worse"] == []
    assert d["question1"]["meaning"] == "317M is op de opt-out data beter dan 230M"
    assert d["question2"]["verdict"] == "geen verschil"
    assert d["question2"]["better"] == d["question2"]["worse"] == []
    lines = printed.splitlines()
    assert any(line.startswith("VRAAG 1 ") and "helpt; beter op BLiMP-NL, SICK-NL; slechter op geen" in line for line in lines)
    assert any(line.startswith("VRAAG 2 ") and "geen verschil; beter op geen; slechter op geen" in line for line in lines)
    assert "| taak | T3o | v2 | T3-tak | ruis |A − A2| |" in md
    assert "Publiceren als yhavinga/dmbert-317m-fineweb2-optout alleen op Yebs woord." in md
    for label in ("vervangt T2", "naast T2", "niet publiceren", "UITKOMST", "Uitkomst"):
        assert label not in md and label not in printed, label


@pytest.mark.parametrize("missing", [
    "t3o/dumb/v2-1306000--sicknl--seed46.json",
    "t3o/dumb-extra/squadnl/v2-1306000--squadnl--seed46.json",
    "t3o/dumb/t3o-1306000--dbrd512--seed46.json",
    "final-v2/blimp-nl/v2-1306000.json",
])
def test_a_missing_result_is_fout(tmp_path, capsys, missing):
    root = bucket(tmp_path)
    (tmp_path / missing).unlink()
    code, printed, d, _ = run(tmp_path, root, capsys)
    assert code == 1 and printed.startswith("FOUT") and missing.rsplit("/", 1)[1] in printed and d is None


def test_t3o_worse_than_t3b_reports_corpus_schaadt(tmp_path, capsys):
    root = bucket(tmp_path, t3o={"dbrd": (1990, 1992, 1988)})
    code, printed, d, md = run(tmp_path, root, capsys)
    assert code == 0, printed
    assert d["question1"]["verdict"] == "schaadt"
    assert d["question2"]["verdict"] == "schaadt"
    assert d["question2"]["meaning"] == "op de opt-out data slechter dan op CulturaX"
    assert "op de opt-out data slechter dan op CulturaX" in md


def test_v2_seeds_45_46_from_t3o_and_noise_from_ablation(tmp_path, capsys):
    root = bucket(tmp_path, v2={"sicknl": (4200, 4210, 4190, 4400, 4400)}, a2={"squadnl": (0.82, 0.822, 0.818)})
    code, printed, d, _ = run(tmp_path, root, capsys)
    assert code == 0, printed
    assert Fraction(d["question1"]["cells"]["sicknl"]["difference"]) == Fraction(-80, 4864)
    assert d["question1"]["verdict"] == "schaadt" and d["question2"]["verdict"] == "geen verschil"
    assert d["arms"]["V2"]["sicknl"]["values"][3:] == ["4400/4864", "4400/4864"]
    assert Fraction(d["question1"]["cells"]["squadnl"]["threshold"]) == Fraction(d["noise"]["squadnl"]) > Fraction(1, 200)
    assert [len(d["arms"][a][t]["values"]) for a in ("T3o", "V2", "T3b") for t in decide_t3.FIVE_SEEDS] == [5] * 15
    assert [len(d["arms"][a][t]["values"]) for a in ("T3o", "V2", "T3b") for t in ("pos-lassysmall", "pos-alpino")] == [3] * 6


def test_wrong_v2_blimp_checkpoint_is_fout(tmp_path, capsys):
    root = bucket(tmp_path)
    blimp = tmp_path / "final-v2" / "blimp-nl" / f"{decide_v2.V_NAME}.json"
    data = json.loads(blimp.read_text())
    data["checkpoint"] = "gs://wrong/checkpoint"
    blimp.write_text(json.dumps(data))
    code, printed, d, _ = run(tmp_path, root, capsys)
    assert code == 1 and printed.startswith("FOUT") and d is None
