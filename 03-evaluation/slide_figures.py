"""
Presentation versions of the paper figures: landscape, full slide width, larger type.

Draws the same figures as notebook 08 from the same result tables, then enlarges each one for a 16:9 slide
(about 11 x 5 in, text and marks scaled up together) and writes PNGs (200 dpi) to figures/slides/.

    uv run python slide_figures.py
"""

import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

from payo_eval import figures as F
from payo_eval import load
from payo_eval.paths import get_paths, load_config

WIDTH = 11.0       # inches; fills a 16:9 slide edge to edge once placed full width
FONT_SCALE = 1.7   # paper text is 6.5-8.5 pt; slides need about 11-14 pt at this width
MARK_SCALE = 1.5   # lines and markers, so they stay in proportion with the text

warnings.filterwarnings("ignore", category=FutureWarning)
PATHS = get_paths()
CFG = load_config(PATHS)
RESULTS = PATHS.results
OUT = PATHS.figures / "slides"


def table(notebook: str, stem: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(RESULTS / notebook / f"{stem}.csv", **kwargs)


def enlarge(fig: plt.Figure, height: float, font_scale: float = FONT_SCALE,
            margins: dict | None = None, width: float = WIDTH) -> plt.Figure:
    """
    Resize a paper figure to slide width and scale its text, lines and markers to match.

    margins: fixed subplots_adjust values, for figures whose long tick labels tight_layout cannot share out.
    """
    fig.set_size_inches(width, height)
    for text in fig.findobj(mpl.text.Text):
        text.set_fontsize(text.get_fontsize() * font_scale)
    for line in fig.findobj(mpl.lines.Line2D):
        line.set_linewidth(line.get_linewidth() * MARK_SCALE)
        line.set_markersize(line.get_markersize() * MARK_SCALE)
        line.set_markeredgewidth(line.get_markeredgewidth() * MARK_SCALE)
    for collection in fig.findobj(mpl.collections.PathCollection):  # scatter points (reply length)
        collection.set_sizes(collection.get_sizes() * MARK_SCALE ** 2)
    if margins:
        fig.subplots_adjust(**margins)
    elif not fig.get_constrained_layout():
        fig.tight_layout(w_pad=3, h_pad=1.5)
    return fig


def save(fig: plt.Figure, stem: str, height: float, **kwargs) -> None:
    enlarge(fig, height, **kwargs).savefig(OUT / f"{stem}.png", dpi=200)
    plt.close(fig)
    print(f"  {stem}.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    F.style()
    b, seed = CFG["analysis"]["bootstrap_b"], CFG["seed"]
    print(f"writing to {OUT}")

    metrics = table("02-emotion-recognition", "metrics")
    baseline = float(table("02-emotion-recognition", "baseline")["accuracy"].iloc[0])
    pairs = table("01-label-finalization", "r1_pair_kappa")
    human = float((pairs["agreement"] * pairs["n_posts"]).sum() / pairs["n_posts"].sum())
    save(F.recognition_accuracy(metrics, baseline, human), "fig1_recognition_accuracy", 5.0)

    matrices = {m: table("02-emotion-recognition", f"confusion_{m}", index_col=0) for m in ("gemma", "sealion")}
    save(F.confusion(matrices), "fig2_confusion", 5.2)

    holm = table("07-multiple-comparisons", "holm")
    sensitivity = table("02-emotion-recognition", "sensitivity_tests")
    contrasts = table("03-advice-quality", "h2a_contrasts")
    margin = CFG["analysis"]["margin_points"]
    save(F.hypothesis_tests(holm, sensitivity, contrasts, margin), "fig3_hypothesis_tests", 7.5, font_scale=1.35,
         margins={"left": 0.16, "right": 0.99, "top": 0.95, "bottom": 0.15, "wspace": 0.8}, width=16.0)
    # each panel alone, full slide width: (a) recognition odds ratios, (b) advice rating differences
    # wider than the other figures (16 in) so the plot area runs the full slide width, labels included
    for keep, stem, height, box in ((0, "fig3a_recognition_tests", 4.6, (0.17, 0.27, 0.81, 0.64)),
                                    (1, "fig3b_advice_tests", 6.2, (0.24, 0.1, 0.74, 0.84))):
        fig = F.hypothesis_tests(holm, sensitivity, contrasts, margin)
        fig.delaxes(fig.axes[1 - keep])
        enlarge(fig, height, font_scale=1.35, margins={"left": 0}, width=16.0)  # skip tight_layout; placed by hand below
        fig.axes[0].set_position(box)
        fig.savefig(OUT / f"{stem}.png", dpi=200)
        plt.close(fig)
        print(f"  {stem}.png")

    ratings = load.ratings(PATHS)
    save(F.mean_ratings(ratings, b, seed), "fig4_mean_ratings", 4.8)
    save(F.best_fit_and_strategy(table("03-advice-quality", "best_fit"), table("04-strategy-drift", "strategy_mix")),
         "fig5_bestfit_strategy", 3.8)

    field = table("01-label-finalization", "r1_field_kappa").set_index("field")["kappa"]
    pairs = pairs.sort_values("kappa", ascending=False).reset_index(drop=True)
    annotation = [("Emotion (all pairs)", field["emotion_final"])]
    annotation += [(f"Emotion, pair {i + 1} (n={int(r.n_posts)})", r.kappa) for i, r in pairs.iterrows()]
    annotation += [("Cultural concept", field["cultural_concept"]), ("Expression", field["expression"]),
                   ("Exclude post", field["exclude_flag"])]
    r23 = table("06-reliability", "r2_r3").set_index("measure")["value"]
    rating = [(F.DIM_LABEL[d] + " (α)", r23[f"{d} α (ordinal)"]) for d in F.DIMENSIONS if f"{d} α (ordinal)" in r23]
    rating += [("Strategy (κ)", r23["strategy Cohen κ"])]
    fig = F.reliability(annotation, rating, CFG["labels"]["kappa_gate"], CFG["analysis"]["alpha_tentative"])
    for ax in fig.axes:  # paper ticks every 0.2 collide at slide type size
        ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8])
    save(fig, "fig6_reliability", 4.4)

    save(F.reply_length(ratings), "fig7_reply_length", 4.6)


if __name__ == "__main__":
    main()
