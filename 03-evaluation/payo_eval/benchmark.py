"""
Score a new model on Task A (emotion recognition) against the gold labels, next to Gemma and SEA-LION.

Task B (advice) has no automatic score: its quality is author-rated (rating rubric), so a new model's replies
need human ratings with `02-llm/codebook/rating-rubric.md`.

Predictions are scored exactly like the paper's models: the same 214 kept posts, the same scoring-time merges
(`merges.json`) applied to predictions as to gold, labels outside the schema counted as wrong (invalid), and
missing posts counted as invalid.
"""

from pathlib import Path

import pandas as pd

from payo_llm.schema import load_schema
from payo_eval import load
from payo_eval.analyses import recognition_metrics
from payo_eval.metrics import accuracy, macro_f1
from payo_eval.paths import Paths

REQUIRED = ("post_id", "emotion")


def read_predictions(path: Path) -> pd.DataFrame:
    """Read a JSONL or CSV file with post_id, emotion and optionally cultural_concept."""
    frame = pd.read_json(path, lines=True, dtype=False) if path.suffix == ".jsonl" else pd.read_csv(path, dtype=str)
    missing = [c for c in REQUIRED if c not in frame]
    if missing:
        raise SystemExit(f"{path}: missing column(s) {missing}; need post_id, emotion (and optionally cultural_concept).")
    frame["post_id"] = frame["post_id"].astype(str)
    if frame["post_id"].duplicated().any():
        raise SystemExit(f"{path}: duplicate post_id rows; give one prediction per post.")
    return frame


def score_frame(preds: pd.DataFrame, name: str, paths: Paths) -> pd.DataFrame:
    """
    Join one model's predictions with gold, in the same shape as `load.predictions`.

    Args:
        preds: post_id, emotion, optional cultural_concept.
        name: The model name to report.
        paths: Where the gold layer is.

    Returns:
        One row per kept gold post: gold columns plus model, pred, valid, correct, concept_pred, concept_correct.
    """
    schema = load_schema()
    mapping = load.merges(paths)
    gold = load.labels(paths)
    df = gold.merge(preds, on="post_id", how="left", suffixes=("", "_pred"))
    raw = df["emotion_pred"].fillna("").astype(str).str.strip().str.lower()
    df["valid"] = raw.isin(schema.emotion_ids)
    df["pred"] = raw.map(lambda e: mapping.get(e, e)).where(df["valid"], "(invalid)")
    df["correct"] = (df["pred"] == df["emotion"]).astype(int)
    concept = df["cultural_concept"] if "cultural_concept" in df else pd.Series("", index=df.index)
    concept = concept.fillna("").astype(str).str.strip().str.lower()
    df["concept_pred"] = concept.where(concept.isin(schema.concept_ids), "(invalid)")
    df["concept_correct"] = (df["concept_pred"] == df["concept"]).astype(int)
    df["model"] = name
    keep = [*gold.columns, "model", "pred", "valid", "correct", "concept_pred", "concept_correct"]
    return df[keep]


def leaderboard(preds: pd.DataFrame, name: str, paths: Paths, b: int, seed: int) -> pd.DataFrame:
    """
    The new model's Task A metrics next to the paper's models, with post-bootstrap 95% CIs.

    Returns:
        recognition_metrics rows (overall, by emotion_type, by expression) plus concept accuracy and coverage.
    """
    scored = score_frame(preds, name, paths)
    reference = load.predictions(paths)  # concepts with the paper's alias rule; new models are scored strictly
    both = pd.concat([reference[scored.columns], scored], ignore_index=True)
    table = recognition_metrics(both, b, seed)
    concept = both.groupby("model").apply(
        lambda d: pd.Series({"concept_accuracy": accuracy(d["concept"], d["concept_pred"]),
                             "concept_macro_f1": macro_f1(d["concept"].tolist(), d["concept_pred"].tolist())}),
        include_groups=False)
    table = table.merge(concept.reset_index().assign(by="all", level="all"), on=["by", "level", "model"], how="left")
    gold_ids = set(load.labels(paths)["post_id"])
    covered = both[both["model"] != name].groupby("model")["post_id"].nunique().to_dict()
    covered[name] = int(preds["post_id"].isin(gold_ids).sum())
    table["coverage"] = table["model"].map(lambda m: f"{covered[m]}/{len(gold_ids)}")
    return table
