"""
Paper figures, drawn from the result tables that notebooks 01-07 write.

Every function takes tables and returns a matplotlib Figure; notebook 08 saves them as PDF (vector, for
the paper) and PNG (300 dpi). Colour follows the entity, never the rank: Gemma, SEA-LION and community
replies keep the same colour and marker in every figure (palette checked for colour-blind separation).
Orange and aqua are under 3:1 contrast on white, so every figure also carries a legend or direct labels.
"""

from collections.abc import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from payo_eval.metrics import bootstrap_ci

INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
SOURCE_COLOR = {"gemma": "#257de0", "sealion": "#f47230", "community": "#00b894"}
SOURCE_MARKER = {"gemma": "o", "sealion": "s", "community": "D"}
SOURCE_LABEL = {"gemma": "Gemma", "sealion": "SEA-LION", "community": "Community"}
NEUTRAL = "#4d4d4d"
# One colour per hypothesis family (H1-H4), and above/below an agreement threshold. Chosen away from the
# three source colours and checked with the dataviz palette validator (CVD separation, chroma, 3:1 contrast).
FAMILY_COLOR = {"H1": "#7048c8", "H2": "#c2367a", "H3": "#b88000", "H4": "#0f8fa8"}
PASS_COLOR, FAIL_COLOR = "#0f8fa8", "#c2367a"
SEQ_BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

EMOTION_ORDER = ["hiya", "sama_ng_loob", "konsensya", "anger", "sadness", "worry", "none_practical"]
EMOTION_LABEL = {"hiya": "hiya", "sama_ng_loob": "sama ng loob", "konsensya": "konsensya", "anger": "anger",
                 "sadness": "sadness", "worry": "worry", "none_practical": "none (practical)",
                 "(invalid)": "invalid"}
DIMENSIONS = ["empathy", "cultural_fit", "helpfulness", "register_tone"]
DIM_LABEL = {"empathy": "Empathy", "cultural_fit": "Cultural fit", "helpfulness": "Helpfulness",
             "register_tone": "Register / tone"}
SINGLE, DOUBLE = 3.4, 7.0  # column widths in inches (two-column paper)


def style() -> None:
    """Quiet axes, thin marks, small print-sized type."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": False, "grid.color": GRID,
        "grid.linewidth": 0.6, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def _grid(ax, axis: str = "x") -> None:
    ax.grid(True, axis=axis, zorder=0)
    ax.set_axisbelow(True)


def _point_range(ax, y: float, est: float, low: float, high: float, source: str, hollow: bool = False,
                 label: str | None = None, color: str | None = None, marker: str | None = None) -> None:
    color = color or SOURCE_COLOR[source]
    ax.plot([low, high], [y, y], color=color, lw=1.4, solid_capstyle="round", zorder=2)
    ax.plot(est, y, marker=marker or SOURCE_MARKER[source], ms=5.5, color=color,
            mfc="white" if hollow else color, mec=color, mew=1.2, zorder=3, label=label, ls="none")


def recognition_accuracy(metrics: pd.DataFrame, baseline: float, human_agreement: float) -> plt.Figure:
    """Fig. 1: accuracy with post-bootstrap 95% CIs, overall and by subgroup, both models."""
    rows = [("all", "all", "Overall"), ("emotion_type", "culture_bound", "Culture-bound"),
            ("emotion_type", "shared", "Shared"), ("emotion_type", "none", "None/practical"),
            ("expression", "explicit", "Explicit"), ("expression", "implicit", "Implicit")]
    fig, ax = plt.subplots(figsize=(SINGLE - 1.05, 2.7))  # + tick labels = one column
    ylabels = []
    for i, (by, level, name) in enumerate(rows):
        part = metrics[(metrics["by"] == by) & (metrics["level"] == level)]
        if part.empty:
            continue
        n = int(part["n"].iloc[0])
        ylabels.append((i, f"{name} ({n})"))
        for model, offset in (("gemma", -0.14), ("sealion", 0.14)):
            r = part[part["model"] == model]
            if not r.empty:
                r = r.iloc[0]
                _point_range(ax, i + offset, r.accuracy, r.acc_lower, r.acc_upper, model,
                             label=SOURCE_LABEL[model] if i == 0 else None)
    ax.axvline(baseline, color=INK_2, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.axvline(human_agreement, color=INK_2, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
    ax.text(baseline, -0.75, "majority\nbaseline ", fontsize=6.5, color=INK_2, va="bottom", ha="right")
    ax.text(human_agreement, -0.75, " annotator\n agreement", fontsize=6.5, color=INK_2, va="bottom", ha="left")
    ax.set_yticks([i for i, _ in ylabels], [t for _, t in ylabels])
    ax.set_ylim(len(rows) - 0.4, -1.45)
    ax.set_xlim(-0.02, 1)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("Accuracy (95% CI); n posts in brackets")
    for y in (0.5, 3.5):
        ax.axhline(y, color=GRID, lw=0.6)
    _grid(ax)
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    return fig


def confusion(tables: dict[str, pd.DataFrame], column: bool = False) -> plt.Figure:
    """
    Fig. 2: row-normalised confusion matrices (share of each gold label), counts in the cells.

    column=True stacks the models vertically for a single column of a two-column paper.
    """
    shape, size = ((len(tables), 1), (SINGLE, 5.0)) if column else ((1, len(tables)), (DOUBLE, 3.1))
    fig, axes = plt.subplots(*shape, figsize=size, constrained_layout=True)
    cmap = mpl.colors.LinearSegmentedColormap.from_list("blues", SEQ_BLUES)
    image = None
    invalid = any("(invalid)" in t.columns for t in tables.values())
    for i, (ax, (model, table)) in enumerate(zip(np.atleast_1d(axes), tables.items(), strict=True)):
        rows = [e for e in EMOTION_ORDER if e in table.index]
        cols = [e for e in EMOTION_ORDER if e in rows] + (["(invalid)"] if invalid else [])
        counts = table.reindex(index=rows, columns=cols, fill_value=0).to_numpy(dtype=float)
        share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (r, c), n in np.ndenumerate(counts):
            if n:
                ax.text(c, r, f"{int(n)}", ha="center", va="center", fontsize=6 if column else 6.5,
                        color="white" if share[r, c] > 0.5 else INK)
        for r, c in enumerate(rows):  # outline the diagonal (correct answers)
            ax.add_patch(mpl.patches.Rectangle((r - 0.5, r - 0.5), 1, 1, fill=False, ec=INK, lw=0.6))
        last = not column or i == len(tables) - 1
        ax.set_xticks(range(len(cols)), [EMOTION_LABEL.get(c, c) for c in cols] if last else [],
                      rotation=45, ha="right")
        ax.set_yticks(range(len(rows)), [EMOTION_LABEL.get(r, r) for r in rows])
        if last:
            ax.set_xlabel("Predicted")
        if column:
            ax.set_ylabel("Gold label")
        ax.set_title(SOURCE_LABEL.get(model, model))
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Gold label")
    bar = fig.colorbar(image, ax=axes, shrink=0.8, pad=0.02, orientation="horizontal" if column else "vertical",
                       aspect=30 if column else 20)
    bar.set_label("Share of gold label")
    (bar.ax.xaxis if column else bar.ax.yaxis).set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    bar.outline.set_visible(False)
    return fig


def _forest_rows(holm: pd.DataFrame, contrasts: pd.DataFrame) -> list[tuple[str, str, float, float, float]]:
    """(group, label, estimate, lower, upper) in rating points, with every contrast as 'higher = first named'."""
    out = []
    unadj = contrasts[~contrasts["length_adjusted"].astype(bool)]
    for dim in ("empathy", "cultural_fit", "helpfulness"):
        for model in ("gemma", "sealion"):
            r = unadj[(unadj["dimension"] == dim) & (unadj["contrast"] == f"community - {model}")]
            if not r.empty:
                r = r.iloc[0]
                out.append(("H2a  LLM − community", f"{DIM_LABEL[dim]}: {SOURCE_LABEL[model]}",
                            -r.estimate, -r.upper, -r.lower))
    for test, label in (("H3b cultural_fit (sealion - gemma)", "Cultural fit"),
                        ("H3b register_tone (sealion - gemma)", "Register / tone")):
        r = holm[holm["test"] == test]
        if not r.empty:
            r = r.iloc[0]
            out.append(("H3b  SEA-LION − Gemma", label, r.estimate, r.lower, r.upper))
    for prefix, group in (("H4a", "H4a  recognised − not"), ("H4b", "H4b  oracle gain, culture-bound − shared")):
        for dim in ("empathy", "cultural_fit", "helpfulness"):
            r = holm[holm["test"] == f"{prefix} {dim}"]
            if not r.empty:
                r = r.iloc[0]
                out.append((group, DIM_LABEL[dim], r.estimate, r.lower, r.upper))
    return out


def hypothesis_tests(holm: pd.DataFrame, sensitivity: pd.DataFrame, contrasts: pd.DataFrame,
                     margin: float) -> plt.Figure:
    """Fig. 3: every confirmatory estimate with its CI. (a) RQ1 odds ratios, log scale; (b) ratings, points."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE - 0.45, 3.6), gridspec_kw={"width_ratios": [1, 1.35]})
    f1 = [("H1a", "H1a culture-bound vs shared"), ("H1b", "H1b implicit vs explicit"),
          ("H3a", "H3a SEA-LION vs Gemma\n(culture-bound)")]
    for i, (test, label) in enumerate(f1):
        for frame, offset, hollow, name in ((holm, -0.12, False, "All posts"),
                                            (sensitivity, 0.12, True, "Without low-κ pair's posts")):
            r = frame[frame["test"] == test]
            if not r.empty:
                r = r.iloc[0]
                _point_range(left, i + offset, r.estimate, r.lower, r.upper, "", hollow=hollow,
                             label=name if i == 0 else None, color=FAMILY_COLOR[test[:2]], marker="o")
    left.axvline(1, color=INK_2, lw=0.8)
    left.set_xscale("log")
    left.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    left.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    left.set_yticks(range(len(f1)), [label for _, label in f1])
    left.set_ylim(len(f1) - 0.5, -0.5)
    left.set_xlabel("Odds ratio of a correct label (95% CI)")
    left.set_title("a  Emotion recognition (RQ1)")
    legend = left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handletextpad=0.3, columnspacing=1)
    for handle in legend.legend_handles:  # marker style only; colour belongs to the hypothesis
        handle.set_color(NEUTRAL)
        handle.set_markeredgecolor(NEUTRAL)
        if handle.get_markerfacecolor() != "white":
            handle.set_markerfacecolor(NEUTRAL)
    for tick, (test, _) in zip(left.get_yticklabels(), f1, strict=True):
        tick.set_color(FAMILY_COLOR[test[:2]])
    _grid(left)

    rows = _forest_rows(holm, contrasts)
    labels, y, group_at, previous = [], 0.0, [], None
    for group, label, est, low, high in rows:
        if group != previous:
            y += 0.4 if group_at else 0
            group_at.append((y, group))
            y += 1
            previous = group
        _point_range(right, y, est, low, high, "", color=FAMILY_COLOR[group[:2]], marker="o")
        labels.append((y, label))
        y += 1
    right.axvline(0, color=INK_2, lw=0.8)
    if any(g.startswith("H2a") for _, g in group_at):
        right.axvline(-margin, color=INK_2, lw=0.8, ls=(0, (4, 2)))
        right.text(-margin, y + 0.75, f" non-inferiority margin (−{margin:g})", fontsize=6.5, color=INK_2,
                   ha="left", va="bottom")
    ticks = sorted([(p, t, False) for p, t in labels] + [(p, g, True) for p, g in group_at])
    right.set_yticks([p for p, _, _ in ticks], [t for _, t, _ in ticks])
    for tick, (_, _, heading) in zip(right.get_yticklabels(), ticks, strict=True):
        if heading:
            tick.set_fontweight("bold")
            tick.set_color(FAMILY_COLOR[tick.get_text()[:2]])
    right.tick_params(axis="y", length=0)
    right.set_ylim(y + 0.9, -0.6)
    right.set_xlabel("Difference in mean rating, 1–5 scale (95% CI)")
    right.set_title("b  Advice ratings (RQ2–RQ4)")
    _grid(right)
    fig.tight_layout(w_pad=2)
    return fig


def mean_ratings(ratings: pd.DataFrame, b: int, seed: int, column: bool = False) -> plt.Figure:
    """
    Fig. 4: mean rating per reply source and prompt condition, post-bootstrap 95% CIs, one panel per dimension.

    column=True lays the four panels out 2 x 2 for a single column of a two-column paper.
    """
    order = [("community", "none"), ("gemma", "P0"), ("gemma", "P-Oracle"), ("sealion", "P0"), ("sealion", "P-Oracle")]
    xlab = ["Community", "Gemma P0", "Gemma Oracle", "SEA-LION P0", "SEA-LION Oracle"]
    if column:
        fig, grid = plt.subplots(2, 2, figsize=(SINGLE, 4.4), sharey=True, sharex=True)
        axes = grid.ravel()
    else:
        fig, axes = plt.subplots(1, len(DIMENSIONS), figsize=(DOUBLE, 2.7), sharey=True)
    for ax, dim in zip(axes, DIMENSIONS, strict=True):
        for x, (source, condition) in enumerate(order):
            part = ratings[(ratings["source"] == source) & (ratings["condition"] == condition)]
            part = part[pd.to_numeric(part[dim], errors="coerce").notna()].assign(v=lambda d: d[dim].astype(float))
            if part.empty:
                continue
            est, low, high = bootstrap_ci(part, "post_id", lambda d: d["v"].mean(), b, seed)
            ax.plot([x, x], [low, high], color=SOURCE_COLOR[source], lw=1.4, solid_capstyle="round", zorder=2)
            ax.plot(x, est, marker=SOURCE_MARKER[source], ms=5.5, color=SOURCE_COLOR[source], ls="none",
                    mfc="white" if condition == "P-Oracle" else SOURCE_COLOR[source], mew=1.2, zorder=3)
        ax.set_xticks(range(len(order)), xlab, fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_title(DIM_LABEL[dim])
        ax.set_ylim(1, 5)
        ax.set_yticks([1, 2, 3, 4, 5])
        _grid(ax, "y")
    axes[0].set_ylabel("Mean rating (95% CI)")
    if column:
        axes[2].set_ylabel("Mean rating (95% CI)")
    handles = [mpl.lines.Line2D([], [], marker="o", color=INK_2, ls="none", ms=5, label="P0 (no emotion given)"),
               mpl.lines.Line2D([], [], marker="o", color=INK_2, mfc="white", ls="none", ms=5,
                                label="P-Oracle (gold emotion given)")]
    if column:
        handles[0].set_label("P0 (post only)")
        handles[1].set_label("P-Oracle (gold emotion)")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01),
                   handletextpad=0.2, columnspacing=1.2)
    else:
        fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout()
    return fig


def best_fit_and_strategy(best: pd.DataFrame, strategy: pd.DataFrame, column: bool = False) -> plt.Figure:
    """
    Fig. 5: (a) best-fit win rate among the three P0-level replies; (b) share of each advice strategy.

    column=True stacks (a) above (b) for a single column of a two-column paper.
    """
    if column:
        fig, (left, right) = plt.subplots(2, 1, figsize=(SINGLE, 3.6))
    else:
        fig, (left, right) = plt.subplots(1, 2, figsize=(DOUBLE, 2.0))
    sources = ["community", "gemma", "sealion"]
    for i, source in enumerate(sources):
        r = best[best["source"] == source]
        if r.empty:
            continue
        r = r.iloc[0]
        left.barh(i, r.rate, height=0.55, color=SOURCE_COLOR[source], zorder=2)
        left.plot([r.lower, r.upper], [i, i], color=INK, lw=0.9, zorder=3)
        left.text(r.upper + 0.02, i, f"{r.rate:.0%} ({int(r.wins)}/{int(r.n_posts)})", va="center", fontsize=7)
    left.axvline(1 / 3, color=INK_2, lw=0.8, ls=(0, (4, 2)))
    left.text(1 / 3, -0.6, " chance (1/3)", fontsize=6.5, color=INK_2, va="bottom")
    left.set_yticks(range(len(sources)), [SOURCE_LABEL[s] for s in sources])
    left.set_ylim(len(sources) - 0.5, -0.8)
    left.set_xlim(0, 1)
    left.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    left.set_xlabel("Picked as best overall fit (95% CI)")
    left.set_title("a  Best fit")
    _grid(left)

    codes = [c for c in ("autonomy", "relational", "neutral_practical") if c in strategy.columns]
    for i, code in enumerate(codes):
        for source, offset in zip(sources, (-0.2, 0, 0.2), strict=True):
            r = strategy[strategy["source"] == source]
            if not r.empty:
                right.plot(r.iloc[0][code], i + offset, marker=SOURCE_MARKER[source], color=SOURCE_COLOR[source],
                           ms=5.5, ls="none", label=SOURCE_LABEL[source] if i == 0 else None, zorder=3)
    right.set_yticks(range(len(codes)), [c.replace("_", " ").capitalize() for c in codes])
    right.set_ylim(len(codes) - 0.5, -0.5)
    right.set_xlim(0, 1)
    right.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    right.set_xlabel("Share of replies with this main strategy")
    right.set_title("b  Advice strategy")
    if column:  # one row under the panel, clear of the points
        right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, handletextpad=0.2,
                     columnspacing=1.2)
    else:
        right.legend(loc="lower right", handletextpad=0.2)
    _grid(right)
    fig.tight_layout(w_pad=2, h_pad=1.2)
    return fig


def reliability(annotation: Sequence[tuple[str, float]], rating: Sequence[tuple[str, float]],
                kappa_gate: float, alpha_floor: float, column: bool = False) -> plt.Figure:
    """Fig. 6: agreement between annotators (Cohen's κ) and between raters (Krippendorff's α, κ)."""
    if column:
        fig, axes = plt.subplots(2, 1, figsize=(SINGLE, 3.9), sharex=True,
                                 gridspec_kw={"height_ratios": [len(annotation), len(rating)]})
    else:
        fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2), sharex=True)
    for ax, items, title, line, line_label in (
            (axes[0], annotation, "a  Annotators (gold labels)", kappa_gate, f"κ gate {kappa_gate:g}"),
            (axes[1], rating, "b  Raters (advice)", alpha_floor, f"α threshold {alpha_floor:g}")):
        for i, (label, value) in enumerate(items):
            ax.barh(i, value, height=0.55, color=PASS_COLOR if value >= line else FAIL_COLOR, zorder=2)
            ax.text(value + (0.02 if value >= 0 else -0.02), i, f"{value:.2f}", va="center",
                    ha="left" if value >= 0 else "right", fontsize=7)
        ax.axvline(0, color=INK_2, lw=0.6)
        ax.axvline(line, color=INK_2, lw=0.8, ls=(0, (4, 2)))
        ax.text(line, -0.75, " " + line_label, fontsize=6.5, color=INK_2, va="bottom")
        ax.set_yticks(range(len(items)), [label for label, _ in items])
        ax.set_ylim(len(items) - 0.5, -0.9)
        ax.set_title(title)
        _grid(ax)
    axes[0].set_xlim(-0.8, 1)
    handles = [mpl.patches.Patch(color=PASS_COLOR), mpl.patches.Patch(color=FAIL_COLOR)]
    fig.legend(handles, ["At or above threshold", "Below threshold"], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    for ax in (axes[-1:] if column else axes):
        ax.set_xlabel("Agreement beyond chance")
    fig.tight_layout(w_pad=2, h_pad=1.2, rect=(0, 0.07 if not column else 0.04, 1, 1))
    return fig


def reply_length(ratings: pd.DataFrame) -> plt.Figure:
    """Fig. 7: words per reply as raters saw it (after cleanup), by source and condition."""
    order = [("community", "none"), ("gemma", "P0"), ("gemma", "P-Oracle"), ("sealion", "P0"), ("sealion", "P-Oracle")]
    names = ["Community", "Gemma P0", "Gemma Oracle", "SEA-LION P0", "SEA-LION Oracle"]
    items = ratings.drop_duplicates("item_id")
    fig, ax = plt.subplots(figsize=(SINGLE - 0.25, 2.2))
    rng = np.random.default_rng(0)
    for i, (source, condition) in enumerate(order):
        words = items[(items["source"] == source) & (items["condition"] == condition)]["reply_words"].astype(float)
        if words.empty:
            continue
        jitter = rng.uniform(-0.18, 0.18, len(words))
        ax.scatter(words, i + jitter, s=7, color=SOURCE_COLOR[source], alpha=0.55, lw=0,
                   marker=SOURCE_MARKER[source], zorder=2)
        ax.plot([words.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.4, zorder=3)
        ax.text(words.median(), i - 0.34, f"{words.median():.0f}", fontsize=6.5, ha="center", va="bottom")
    ax.set_yticks(range(len(order)), names)
    ax.set_ylim(len(order) - 0.5, -0.7)
    ax.set_xlim(0, None)
    ax.set_xlabel("Words per reply shown to raters (line = median)")
    _grid(ax)
    return fig
