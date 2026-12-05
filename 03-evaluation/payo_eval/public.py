"""
Text-free copies of the model outputs, committed so every analysis reruns from a fresh clone.

The raw JSONL records keep `raw_output`, the model's reply text, which can quote or paraphrase a post, so they stay
out of git. Every other field is a label, a count or run metadata. `export` writes those fields to gold/public/,
and `load.py` reads them whenever the JSONL files are absent (as in a fresh clone).

    uv run python 03-evaluation/workflow.py export-public
"""

import json
from pathlib import Path

import pandas as pd

from payo_llm.pilot import load_outputs
from payo_eval.paths import Paths, get_paths

FOLDER = "public"
MAIN_FILE = "model_outputs.csv.gz"
VARIANCE_FILE = "variance_outputs.csv.gz"
TEXT_FIELDS = ("raw_output",)  # the only free-text field in a run record
READ_TYPES = {"post_id": str, "model": str, "task": str, "condition": str, "emotion": str, "cultural_concept": str,
              "error": str, "invalid_reason": str, "oracle_emotion": str, "oracle_concept": str}


def folder(paths: Paths | None = None) -> Path:
    return (paths or get_paths()).gold / FOLDER


def _text_free(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the free-text field and store the decoding settings as a JSON string."""
    out = frame.drop(columns=[c for c in TEXT_FIELDS if c in frame])
    if "decoding" in out:
        out["decoding"] = out["decoding"].map(lambda d: json.dumps(d, sort_keys=True) if isinstance(d, dict) else d)
    return out


def _variance_records(gold: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((gold / "variance").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle if line.strip()]
    return pd.DataFrame(rows)


def has_raw_outputs(paths: Paths | None = None) -> bool:
    """True when the JSONL run records are present (authors' machine), False in a fresh clone."""
    gold = (paths or get_paths()).gold
    return any((gold / "emotion-recognition").glob("predictions_*.jsonl"))


def export(paths: Paths | None = None) -> list[Path]:
    """Write the text-free main-run and variance-run records to gold/public/."""
    paths = paths or get_paths()
    if not has_raw_outputs(paths):
        raise SystemExit(f"No JSONL run records under {paths.gold}: nothing to export.")
    out = folder(paths)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, frame in ((MAIN_FILE, load_outputs(paths.gold)), (VARIANCE_FILE, _variance_records(paths.gold))):
        target = out / name
        _text_free(frame).to_csv(target, index=False)
        written.append(target)
    return written


def read(name: str, paths: Paths | None = None) -> pd.DataFrame:
    """One exported file, with the types the analyses expect."""
    path = folder(paths) / name
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `workflow.py export-public` on a machine with the run records.")
    frame = pd.read_csv(path, dtype=READ_TYPES, keep_default_na=False, na_values=[""])
    for column in ("valid", "truncated", "concept_alias"):
        if column in frame:
            frame[column] = frame[column].map({"True": True, "False": False, True: True, False: False})
    if "decoding" in frame:
        frame["decoding"] = frame["decoding"].map(lambda s: json.loads(s) if isinstance(s, str) and s else s)
    return frame
