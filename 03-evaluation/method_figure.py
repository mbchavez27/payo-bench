"""
Methodology overview figure for the paper: four blocks, dataset -> models -> tasks -> evaluation.

A drawn diagram, not a data plot, so it reads no result tables; the counts in the boxes are the
fixed study numbers. Writes figures/paper/fig0_method.{pdf,png}.

    uv run python method_figure.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from payo_eval import figures as F
from payo_eval.paths import get_paths

OUT = get_paths().figures / "paper"

FILL = {"data": "#f2f2f2", "model": "#e8f1fc", "task": "#e8f1fc", "eval": "#e6f7f2"}
EDGE = "#9a9a9a"
LINE = 2.0                     # height of one detail line, in axis units (axis is 100 x 22.5)
WIDTH, GAP, TOP, HEIGHT = 22.0, 3.33, 24.5, 19.5


def box(ax, left, title, lines, stage):
    """A rounded block: bold title, then detail lines. A line is text, or (text, colour) for a bold coloured one."""
    ax.add_patch(FancyBboxPatch((left, TOP - HEIGHT), WIDTH, HEIGHT, boxstyle="round,pad=0,rounding_size=1.4",
                                fc=FILL[stage], ec=EDGE, lw=0.7, zorder=2))
    x = left + WIDTH / 2
    ax.text(x, TOP - 2.0, title, ha="center", va="top", fontsize=7.8, fontweight="bold", color=F.INK, zorder=3)
    ax.plot([left + 3, left + WIDTH - 3], [TOP - 6.0] * 2, color=EDGE, lw=0.5, zorder=3)
    for i, line in enumerate(lines):
        text, colour, weight = (line, F.INK_2, "normal") if isinstance(line, str) else (*line, "bold")
        ax.text(x, TOP - 8.0 - i * LINE * 1.25, text, ha="center", va="top", fontsize=6.6, color=colour,
                fontweight=weight, zorder=3)


def method_overview() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.0, 1.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(3.5, 26)
    ax.axis("off")

    blocks = [
        ("1  Dataset", "data", ["r/AdvicePH help-seeking posts", "filtered and PII-masked",
                                "sampled and annotated", "214 gold posts"]),
        ("2  Models", "model", [("Gemma 3 4B", F.SOURCE_COLOR["gemma"]),
                                ("SEA-LION v4 4B", F.SOURCE_COLOR["sealion"]),
                                "same base, same prompts", "greedy decoding"]),
        ("3  Tasks", "task", [("A: Emotion recognition", F.INK), ("B: Advice generation", F.INK),
                              "P0: post only", "P-Oracle: + gold emotion"]),
        ("4  Evaluation", "eval", ["accuracy vs. gold labels", "blind ratings of 60 posts",
                                   "vs. top community reply", "statistical tests"]),
    ]
    left = 1.0
    for i, (title, stage, lines) in enumerate(blocks):
        box(ax, left, title, lines, stage)
        if i < len(blocks) - 1:
            y = TOP - HEIGHT / 2
            ax.add_patch(FancyArrowPatch((left + WIDTH + 0.4, y), (left + WIDTH + GAP - 0.4, y), arrowstyle="-|>",
                                         mutation_scale=8, lw=0.9, color=F.NEUTRAL, shrinkA=0, shrinkB=0, zorder=1))
        left += WIDTH + GAP
    return fig


def main() -> None:
    F.style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = method_overview()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig0_method.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT / 'fig0_method.pdf'}")


if __name__ == "__main__":
    main()
