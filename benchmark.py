"""
Score your own model on the Payo Benchmark, Task A (emotion recognition), next to Gemma and SEA-LION.

    uv run python benchmark.py my_predictions.jsonl --name my-model                 # gold from the release
    uv run python benchmark.py my_predictions.jsonl --name my-model --gold 02-llm/gold

Input: one prediction per benchmark post (the `test` split, `data/test.parquet` in the release, 214 posts), as JSONL or CSV with
`post_id`, `emotion` (an id from `gold/emotion-recognition/label-schema.json`) and optionally `cultural_concept`.
The paper's prompt is `prompts/emotion-recognition_v4.md`; report it if you change it.

Scoring is the paper's: the scoring-time merges, out-of-schema or missing answers count as wrong, and 95% CIs
from a post-level bootstrap (seed and B from 03-evaluation/config.toml). Task B (advice) is rated by people with
the rating rubric, so it has no automatic score.
"""

import argparse
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "03-evaluation" / "config.toml"
COLUMNS = ["by", "level", "model", "n", "coverage", "accuracy", "acc_lower", "acc_upper", "macro_f1", "f1_lower",
           "f1_upper", "invalid_rate", "concept_accuracy", "concept_macro_f1"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, help="JSONL or CSV: post_id, emotion[, cultural_concept]")
    parser.add_argument("--name", required=True, help="model name for the table")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="a release folder (default: reproduction/data/payo-bench-<version>)")
    source.add_argument("--gold", type=Path, help="a gold layer folder")
    parser.add_argument("--out", type=Path, help="also write the table to this CSV")
    args = parser.parse_args()

    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    gold = args.gold or (args.data or ROOT / "reproduction" / "data" / f"payo-bench-{cfg['release']['version']}") / "gold"
    if not (gold / "emotion-recognition" / "annotations_adjudicated.csv").exists():
        sys.exit(f"No gold labels in {gold}. Run `uv run python reproduce.py` once (it downloads the release), "
                 "or pass --data / --gold.")
    os.environ["PAYO_GOLD_DIR"] = str(gold.resolve())

    from payo_eval.benchmark import leaderboard, read_predictions  # noqa: PLC0415
    from payo_eval.paths import get_paths  # noqa: PLC0415

    if args.name in ("gemma", "sealion"):
        sys.exit("--name must differ from the reference models (gemma, sealion).")
    table = leaderboard(read_predictions(args.predictions), args.name, get_paths(),
                        b=cfg["analysis"]["bootstrap_b"], seed=cfg["seed"])[COLUMNS]
    import pandas as pd  # noqa: PLC0415

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
