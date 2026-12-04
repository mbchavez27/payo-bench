"""Build web/data.json and web/figures/ from the committed, text-free result files.

Run from anywhere:  uv run python web/build_data.py

Only whitelisted numeric/label columns are copied. Free-text `notes` columns and
Reddit post ids are never read into the output, so the site holds no post text.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
RESULTS = ROOT / "03-evaluation" / "results"
SILVER = ROOT / "01-preprocessing" / "silver"
GOLD = ROOT / "02-llm" / "gold"
FIGURES_SRC = ROOT / "03-evaluation" / "figures" / "paper"
FIGURES = (
    "fig1_recognition_accuracy.png",
    "fig2_confusion.png",
    "fig4_mean_ratings.png",
    "fig5_bestfit_strategy.png",
)
PROMPTS = {
    "taskA": "emotion-recognition_v4.md",
    "P0": "advice-p0_v5.md",
    "P-Oracle": "advice-oracle_v5.md",
}
RATING_DIMENSIONS = ("empathy", "cultural_fit", "helpfulness", "register_tone")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pick(rows: list[dict[str, str]], columns: dict[str, type]) -> list[dict]:
    """Keep only the named columns, converted to the given type."""
    return [{name: cast(row[name]) for name, cast in columns.items()} for row in rows]


def number(value: str) -> float | None:
    return float(value) if value not in ("", "nan") else None


def confusion(model: str) -> dict:
    rows = read_csv(RESULTS / "02-emotion-recognition" / f"confusion_{model}.csv")
    predicted = [column for column in rows[0] if column != "gold"]
    return {
        "predicted": predicted,
        "rows": [
            {"gold": row["gold"], "counts": [int(row[label]) for label in predicted]}
            for row in rows
        ],
    }


def mean_ratings() -> list[dict]:
    """Descriptive mean per source x condition (the paper's LMM estimates are in the notebooks)."""
    key = {
        row["item_id"]: (row["source"], row["condition"])
        for row in read_csv(GOLD / "author-ratings" / "items_key.csv")
    }
    scores: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row in read_csv(GOLD / "author-ratings" / "ratings.csv"):
        group = key[row["item_id"]]
        for dimension in RATING_DIMENSIONS:
            if row[dimension].strip().isdigit():
                scores[group][dimension].append(int(row[dimension]))
    return [
        {
            "source": source,
            "condition": condition,
            **{d: sum(v) / len(v) for d, v in scores[(source, condition)].items()},
        }
        for source, condition in sorted(scores)
    ]


def schema() -> dict:
    data = json.loads((GOLD / "emotion-recognition" / "label-schema.json").read_text("utf-8"))
    fields = ("id", "name", "type", "native_term", "definition")
    return {
        "emotions": [{f: e.get(f) for f in fields} for e in data["emotions"]],
        "concepts": [{f: c.get(f) for f in fields} for c in data["cultural_concepts"]],
        "merges": json.loads((GOLD / "emotion-recognition" / "merges.json").read_text("utf-8")),
    }


def prompt_body(name: str) -> str:
    """Template text without its YAML front-matter; placeholders like {{post}} stay unfilled."""
    text = (ROOT / "02-llm" / "prompts" / name).read_text("utf-8")
    return text.split("---", 2)[2].strip() if text.startswith("---") else text.strip()


def build() -> dict:
    er = RESULTS / "02-emotion-recognition"
    return {
        "attrition": pick(read_csv(SILVER / "attrition.csv"), {"step": str, "posts": int, "reason": str}),
        "pii": pick(read_csv(SILVER / "pii_counts.csv"), {"placeholder": str, "replacements": int}),
        "exclusions": pick(
            read_csv(RESULTS / "01-label-finalization" / "exclusions.csv"),
            {"exclude_reason": str, "n": int},
        ),
        "emotion_counts": pick(
            read_csv(RESULTS / "01-label-finalization" / "emotion_counts.csv"),
            {"emotion": str, "type": str, "n_before": int, "merged_into": str, "n_after": int},
        ),
        "kappa": pick(
            read_csv(RESULTS / "01-label-finalization" / "r1_field_kappa.csv"),
            {"field": str, "n_posts": int, "kappa": float},
        ),
        "schema": schema(),
        "prompts": {key: prompt_body(name) for key, name in PROMPTS.items()},
        "metrics": pick(
            read_csv(er / "metrics.csv"),
            {"by": str, "level": str, "model": str, "n": int, "accuracy": float,
             "acc_lower": float, "acc_upper": float, "macro_f1": float},
        ),
        "confusion": {model: confusion(model) for model in ("gemma", "sealion")},
        "reply_length": pick(
            read_csv(RESULTS / "03-advice-quality" / "reply_length_by_source.csv"),
            {"source_condition": str, "50%": float},
        ),
        "mean_ratings": mean_ratings(),
        "best_fit": pick(
            read_csv(RESULTS / "03-advice-quality" / "best_fit.csv"),
            {"source": str, "wins": int, "n_posts": int, "rate": float},
        ),
        "strategy_mix": pick(
            read_csv(RESULTS / "04-strategy-drift" / "strategy_mix.csv"),
            {"source": str, "autonomy": float, "neutral_practical": float, "relational": float},
        ),
        "oracle_effect": pick(
            read_csv(RESULTS / "05-linking" / "h4b_interpretation.csv"),
            {"dimension": str, "mean_delta": float, "lower": number, "upper": number},
        ),
        "reliability": pick(
            read_csv(RESULTS / "06-reliability" / "r2_r3.csv"),
            {"measure": str, "value": float, "n_items": int},
        ),
    }


def main() -> None:
    (WEB / "data.json").write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", "utf-8")
    (WEB / "figures").mkdir(exist_ok=True)
    for name in FIGURES:
        shutil.copy2(FIGURES_SRC / name, WEB / "figures" / name)
    print(f"wrote {WEB / 'data.json'} and {len(FIGURES)} figures")


if __name__ == "__main__":
    main()
