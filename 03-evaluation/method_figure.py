"""
Methodology figures for the paper.

- fig0_method: four-block overview, dataset -> models -> tasks -> evaluation. A drawn diagram; the counts in
  the boxes are the fixed study numbers.
- fig0b_label_counts: gold emotion labels after merging, from results/01-label-finalization/emotion_counts.csv.

Writes both to figures/paper/ as PDF and PNG.

    uv run python method_figure.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from payo_eval import figures as F
from payo_eval.paths import get_paths

PATHS = get_paths()
OUT = PATHS.figures / "paper"
COUNTS = PATHS.results / "01-label-finalization" / "emotion_counts.csv"

TYPE_COLOR = {"culture_bound": "#7048c8", "shared": "#b07a00", "none": "#c2367a"}  # validated: CVD, chroma, 3:1
TYPE_LABEL = {"culture_bound": "Culture-bound", "shared": "Shared", "none": "None"}
EMOTION_LABEL = {"hiya": "hiya [shame]", "sama_ng_loob": "sama ng loob [resentment]", "konsensya": "konsensya [guilt]",
                 "worry": "worry", "sadness": "sadness", "anger": "anger", "none_practical": "none / practical"}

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


def label_counts(counts: pd.DataFrame) -> plt.Figure:
    """Gold emotion labels after merging, grouped by type; merged-in posts are noted next to each bar."""
    kept = counts[counts["n_after"] > 0].copy()
    order = {"culture_bound": 0, "shared": 1, "none": 2}
    kept = kept.sort_values(["type", "n_after"], key=lambda c: c.map(order) if c.name == "type" else -c)
    merged = counts[counts["merged_into"].notna()].groupby("merged_into")["emotion"].apply(list)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    y = range(len(kept))
    ax.barh(list(y), kept["n_after"], height=0.62, color=[TYPE_COLOR[t] for t in kept["type"]], zorder=2)
    for i, row in enumerate(kept.itertuples()):
        note = f"{row.n_after}"
        if row.emotion in merged:
            note += f"  (incl. {', '.join(m.replace('_', ' ') for m in merged[row.emotion])})"
        ax.text(row.n_after + 1, i, note, va="center", fontsize=6.3, color=F.INK_2)
    ax.set_yticks(list(y), [EMOTION_LABEL.get(e, e) for e in kept["emotion"]], fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 85)
    ax.set_xlabel("Posts (n = 214)", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.grid(axis="x", color=F.GRID, lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TYPE_COLOR[t]) for t in TYPE_COLOR]
    labels = [f"{TYPE_LABEL[t]} ({int(counts.loc[counts['type'] == t, 'n_after'].sum())})" for t in TYPE_COLOR]
    ax.legend(handles, labels, fontsize=6.0, frameon=False, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=3, handlelength=1.2, columnspacing=0.9)
    return fig


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {OUT / stem}.pdf")


def main() -> None:
    F.style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig = method_overview()
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    save(fig, "fig0_method")
    fig = label_counts(pd.read_csv(COUNTS))
    fig.tight_layout()
    save(fig, "fig0b_label_counts")


if __name__ == "__main__":
    main()
