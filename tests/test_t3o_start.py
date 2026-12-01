"""T3o's trainer command (experiments/t3o/start_t3o.sh, protocol.md): T3's branch command with v2's data and T3o's
names, and v2's main command with T3's shape, tokenizer and fix."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def command(script, leg, **env):
    done = subprocess.run(["bash", str(ROOT / "experiments" / script), leg], capture_output=True, text=True,
                          env={**os.environ, "PRINT_RUN_SCRIPT": "1", "COMMIT": "c0ffee", **env})
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()[1].split()


def changed(a, b):
    """The words of a and b that differ, position by position (the commands have the same length)."""
    assert len(a) == len(b), (len(a), len(b))
    return [(x, y) for x, y in zip(a, b) if x != y]


def test_t3o_is_t3s_branch_with_v2s_data_and_its_own_names():
    run = "gs://t5-dutch-english-usc2/mbert/t3o/t3-fw2optout-317m"
    old = "gs://t5-dutch-english-usc2/mbert/t3/t3-culturax-317m-epoch2"
    assert changed(command("t3/start_t3.sh", "branch"), command("t3o/start_t3o.sh", "main")) == [
        ("uonlp/CulturaX", "fineweb2-nl-optout"), ("nl", "kept-train"),
        (f"{old}/ckpt", f"{run}/ckpt"), ("t3-culturax-317m-epoch2", "t3-fw2optout-317m"),
        ("t3-culturax-317m-epoch2", "t3-fw2optout-317m"), (f"{old}/tracking", f"{run}/tracking"),
        ("$HOME/heldout.parquet", "$HOME/fw2optout_heldout.parquet"), ("$HOME/t3_files.txt", "$HOME/fw2optout_files.txt"),
        ("~/logs/t3-culturax-317m-epoch2.log", "~/logs/t3-fw2optout-317m.log")]


def test_t3o_is_v2s_main_command_with_t3s_shape_tokenizer_and_fix():
    v2, t3o = command("final-v2/start_v2.sh", "main"), command("t3o/start_t3o.sh", "main")
    for flag, value in (("--max-steps", "1306000"), ("--decay-steps", "266000"), ("--hidden-size", "1152"),
                        ("--num-layers", "18"), ("--num-heads", "18"), ("--intermediate-size", "2944"),
                        ("--global-attn-every-n-layers", "3"), ("--z-loss", "1e-4"), ("--tokenizer", "$HOME/mbert-t3-tokenizer"),
                        ("--data-files-list", "$HOME/fw2optout_files.txt"), ("--eval-file", "$HOME/fw2optout_heldout.parquet")):
        assert t3o[t3o.index(flag) + 1] == value, flag
    assert "--attention-float32" in t3o and "--nonfinite-diagnostics" in t3o and "--stop-at-step" not in t3o
    shared = [w for w in v2 if w.startswith("--")]
    assert all(flag in t3o for flag in shared)


@pytest.mark.parametrize("leg,stop", [("smoke", "300"), ("main", None)])
def test_t3o_legs(leg, stop):
    words = command("t3o/start_t3o.sh", leg, LEG_TAG="x", STOP_AT=stop or "")
    if stop:
        assert words[words.index("--stop-at-step") + 1] == stop and "t3-fw2optout-317m-smoke-x" in words
    else:
        assert "--stop-at-step" not in words


def test_t3o_refuses_the_branch_leg():
    done = subprocess.run(["bash", str(ROOT / "experiments" / "t3o" / "start_t3o.sh"), "branch"], capture_output=True,
                          text=True, env={**os.environ, "PRINT_RUN_SCRIPT": "1", "COMMIT": "c0ffee"})
    assert done.returncode != 0 and "main or smoke" in done.stdout + done.stderr
