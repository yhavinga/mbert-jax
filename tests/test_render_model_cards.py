"""Tests for scripts/render_model_cards.py and the four rendered MODEL_CARD.md files."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("render_model_cards", ROOT / "scripts" / "render_model_cards.py")
rmc = importlib.util.module_from_spec(_SPEC)
sys.modules["render_model_cards"] = rmc
_SPEC.loader.exec_module(rmc)


def test_rendered_cards_match_disk():
    assert rmc.main(["--check"]) == 0


def test_all_four_cards_share_unified_sections_and_cross_links():
    slugs = [m.slug for m in rmc.MODELS]
    assert slugs == [
        "dmbert-230m-culturax",
        "dmbert-230m-fineweb2-optout",
        "dmbert-317m-culturax",
        "dmbert-317m-fineweb2-optout",
    ]
    required_headings = [
        "## Model family",
        "## Usage",
        "## Evaluation",
        "## Model & tokenizer details",
        "## Training data & recipe",
        "## Memorization test",
        "## Limitations",
        "## License",
        "## Acknowledgements",
        "## Citation",
    ]
    for spec in rmc.MODELS:
        text = spec.card_path.read_text()
        assert "TODO" not in text
        # Every card links to all 4 models, the HF collection, and both RobBERT baselines
        for s in slugs:
            assert f"https://huggingface.co/yhavinga/{s}" in text
        assert rmc.COLLECTION_URL in text
        assert "RobBERT-2023-base" in text and "RobBERT-2026" in text
        for h in required_headings:
            assert h in text, f"{spec.slug} missing {h}"
        # Gating frontmatter matches spec
        assert ("extra_gated_prompt:" in text) == spec.gated
        # Protocol path and pinned commit SHA exist in the repo
        assert (ROOT / spec.protocol_path).is_file()
        assert spec.run_commit_full.startswith(spec.run_commit_short)
        assert subprocess.call(["git", "-C", str(ROOT), "cat-file", "-e", f"{spec.run_commit_full}^{{commit}}"]) == 0
        # No stale deleted branch names
        assert "branch `final-run`" not in text
        assert "branch `t3`" not in text
