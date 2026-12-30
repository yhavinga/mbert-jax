"""Draw the paper's two figures from verified project numbers.

    uv run --with matplotlib python3 paper/figures.py

Benchmark scores come directly from exact Fraction values in scripts/render_model_cards.py.
Each figure is drawn at the exact ACL print width (column 3.03 in or text width 6.30 in)
so all labels print at their native point sizes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"

# Load exact 3-seed Fraction scores from scripts/render_model_cards.py
_SPEC = importlib.util.spec_from_file_location("render_model_cards", ROOT / "scripts" / "render_model_cards.py")
assert _SPEC and _SPEC.loader
rmc = importlib.util.module_from_spec(_SPEC)
sys.modules["render_model_cards"] = rmc
_SPEC.loader.exec_module(rmc)

COL, TEXT = 3.03, 6.30  # ACL single-column and full text width (inches)

# Reference ink & palette (matching ../decision-model-gender-bias/paper/figures.py)
INK, INK2, MUTED, AXIS, PALE = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e1e0d9"
OPTOUT_BLUE = "#184f95"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.labelcolor": INK2,
    "axes.labelsize": 8,
    "axes.titlesize": 8.2,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlepad": 5,
    "xtick.color": AXIS,
    "xtick.labelcolor": INK2,
    "xtick.labelsize": 7.5,
    "xtick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.labelcolor": INK,
    "ytick.labelsize": 8,
    "ytick.major.size": 0,
    "legend.fontsize": 7.8,
    "legend.frameon": False,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.3,
    "legend.borderaxespad": 0,
    "legend.borderpad": 0,
    "pdf.fonttype": 42,
    "savefig.dpi": 220,
})


def place(fig, left: float, right: float, top: float, bottom: float, **space) -> None:
    """Margins in inches, independent of figure dimensions."""
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=left / w, right=1 - right / w, top=1 - top / h, bottom=bottom / h, **space)


def clean(ax, left: bool = False) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, labelleft=left)


def dot_range(ax, mean: float, lo: float | None, hi: float | None, y: float,
              colour: str = INK, marker: str = "o", open_: bool = False, ms: float = 4.6) -> None:
    if lo is not None and hi is not None and hi > lo:
        ax.plot([lo, hi], [y, y], color=colour, lw=1.25, solid_capstyle="butt", zorder=3)
    style = {"mfc": "white", "mec": colour, "mew": 1.15} if open_ else {"color": colour, "mec": "white", "mew": 0.55}
    ax.plot(mean, y, marker, ms=ms, zorder=4, **style)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def draw_masking() -> None:
    """653k-step CulturaX 230M masking trade-off: UL2 span mix & mix-heads minus 15% single-token baseline S."""
    # Exact 653k 3-seed (42..44) means and [min, max] from docs/LEARNINGS.md (§Bevindingen & §Extra evals)
    tasks = [
        ("SQuAD-NL F1", (83.18, 82.80, 83.66), (84.58, 84.13, 85.39), (85.13, 84.66, 85.84)),
        ("DBRD@512",    (95.33, 95.08, 95.50), (95.86, 95.41, 96.12), (96.16, 95.88, 96.35)),
        ("CoNLL-2002",  (91.86, 91.72, 92.09), (92.50, 92.28, 92.69), (92.19, 91.75, 92.47)),
        ("BLiMP-NL",    (94.60, None, None),   (93.74, None, None),   (93.52, None, None)),
        ("SICK-NL",     (84.90, 84.40, 85.38), (80.76, 79.15, 82.09), (81.15, 78.60, 82.96)),
    ]

    fig, ax = plt.subplots(figsize=(COL, 2.15))
    place(fig, left=0.82, right=0.10, top=0.47, bottom=0.40)

    ax.axvline(0.0, color=INK2, lw=0.7, ls="--", zorder=1)
    ys = list(range(len(tasks)))

    for y, (_label, base, mix, mixh) in zip(ys, tasks):
        b_mean, b_lo, b_hi = base
        if b_lo is not None and b_hi is not None:
            ax.fill_betweenx([y - 0.30, y + 0.30], b_lo - b_mean, b_hi - b_mean, color=PALE, zorder=0)

        m_mean, m_lo, m_hi = mix
        dot_range(
            ax,
            m_mean - b_mean,
            None if m_lo is None else m_lo - b_mean,
            None if m_hi is None else m_hi - b_mean,
            y - 0.14,
            colour=INK,
            marker="o",
            open_=False,
        )

        mh_mean, mh_lo, mh_hi = mixh
        dot_range(
            ax,
            mh_mean - b_mean,
            None if mh_lo is None else mh_lo - b_mean,
            None if mh_hi is None else mh_hi - b_mean,
            y + 0.14,
            colour=OPTOUT_BLUE,
            marker="D",
            open_=True,
            ms=4.1,
        )

    ax.set_yticks(ys, [t[0] for t in tasks])
    ax.set_ylim(len(tasks) - 0.45, -0.55)
    ax.set_xlim(-6.6, 3.0)
    ax.set_xticks([-6, -4, -2, 0, 2])
    clean(ax, left=True)
    ax.set_xlabel("Difference vs. 15% single-token (points)")

    handles = [
        Line2D([], [], color=INK, lw=1.2, marker="o", ms=4.5, mec="white", mew=0.55, label="UL2 mix (1 head)"),
        Line2D([], [], color=OPTOUT_BLUE, lw=1.2, marker="D", ms=4.1, mfc="white", mec=OPTOUT_BLUE, mew=1.15, label="UL2 mix (2 heads)"),
        Patch(facecolor=PALE, edgecolor="none", label="15% seed range"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.985), ncol=2, columnspacing=1.0, labelspacing=0.3)
    save(fig, "fig-masking")


def draw_benchmarks() -> None:
    """Unified 3-seed benchmark comparison across all 6 models (4 dmbert + 2 RobBERT baselines)."""
    models = [
        ("dmbert-317m-culturax",        "dmbert-317m-culturax",   INK,         "o", False),
        ("dmbert-317m-fineweb2-optout", "dmbert-317m-fw2-optout", OPTOUT_BLUE, "o", False),
        ("dmbert-230m-culturax",        "dmbert-230m-culturax",   INK,         "o", False),
        ("dmbert-230m-fineweb2-optout", "dmbert-230m-fw2-optout", OPTOUT_BLUE, "o", False),
        ("robbert-2023",                "RobBERT-2023-base",      INK2,        "o", True),
        ("robbert-2026",                "RobBERT-2026",           INK2,        "o", True),
    ]
    # Subtle gap separating dmbert family (0..3) from RobBERT baselines (4..5)
    ys = [0.0, 1.0, 2.0, 3.0, 4.45, 5.45]

    panels = [
        ("dbrd512",   "DBRD@512",    (89.5, 97.6), [90, 93, 96]),
        ("sicknl",    "SICK-NL",     (76.5, 90.0), [78, 83, 88]),
        ("squadnl",   "SQuAD-NL F1", (75.5, 88.8), [77, 82, 87]),
        ("conll2002", "CoNLL-2002",  (84.5, 94.8), [86, 90, 94]),
        ("blimp-nl",  "BLiMP-NL",    (80.5, 96.8), [82, 88, 94]),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT, 2.12), sharey=True)
    place(fig, left=1.32, right=0.06, top=0.44, bottom=0.38, wspace=0.14)

    for ax, (task_key, title, xlim, xticks) in zip(axes, panels):
        ax.axhline(3.725, color=PALE, lw=0.7, zorder=0)
        for x in xticks:
            ax.axvline(x, color=PALE, lw=0.45, zorder=0)

        for y, (m_key, _m_label, col, marker, open_) in zip(ys, models):
            vals = rmc.SCORES_3SEED[m_key][task_key]
            assert vals is not None
            pts = [float(v) * 100.0 for v in vals]
            mean = sum(pts) / len(pts)
            lo = min(pts) if len(pts) > 1 else None
            hi = max(pts) if len(pts) > 1 else None
            dot_range(ax, mean, lo, hi, y, colour=col, marker=marker, open_=open_, ms=4.6)

        ax.set_title(title)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        clean(ax, left=(ax is axes[0]))

    axes[0].set_yticks(ys, [m[1] for m in models])
    for idx in (4, 5):
        axes[0].get_yticklabels()[idx].set_color(INK2)
    axes[0].set_ylim(ys[-1] + 0.6, -0.6)

    x_mid = 0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1)
    fig.text(x_mid, 0.05 / 2.25, "Test score (%; 3-seed mean and min–max range; BLiMP-NL is deterministic zero-shot)",
             ha="center", va="bottom", color=INK2, fontsize=7.8)

    handles = [
        Line2D([], [], color=INK, lw=1.2, marker="o", ms=4.6, mec="white", mew=0.55, label="CulturaX (gated)"),
        Line2D([], [], color=OPTOUT_BLUE, lw=1.2, marker="o", ms=4.6, mec="white", mew=0.55, label="FineWeb-2 TDM opt-out (open)"),
        Line2D([], [], color=INK2, lw=1.2, marker="o", ms=4.6, mfc="white", mec=INK2, mew=1.15, label="Prior Dutch encoders"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(axes[0].get_position().x0, 0.985), ncol=3)
    save(fig, "fig-benchmarks")


if __name__ == "__main__":
    draw_masking()
    draw_benchmarks()
