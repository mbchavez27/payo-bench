"""
The public data release, and the checks that let anyone reproduce the paper's tables from it.

`build_release` packs the gold layer, the text of the benchmark posts, the codebook and the prompts into one folder that can be uploaded
as a dataset (`workflow.py release`). `verify_release` and `compare_results` are used by `reproduce.py`.

What the release leaves out, on purpose:
- Posts excluded at annotation (minors or abuse, self-harm, sexual content, doxxing risk): no post text, and the
  model replies to them are blanked (`raw_output` = null, `redacted` = "excluded_post"). Their ids, labels and
  every other field stay, so the analysis reproduces unchanged (it never reads reply text).
- Silver posts outside the 236-post sample, the bronze dump (usernames) and the private name list.
"""

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from payo_llm import ROOT
from payo_eval import load
from payo_eval.instruments import post_text
from payo_eval.paths import Paths

MANIFEST = "MANIFEST.json"
CARD = ROOT / "02-llm" / "gold" / "DATASET_CARD.md"
# Instruments released with the data: the annotation codebook, rubric and strategy codebook, and every prompt
INSTRUMENTS = {"codebook": ROOT / "02-llm" / "codebook", "prompts": ROOT / "02-llm" / "prompts"}
# Folders of the working gold layer that never go into the release
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}
SKIP_NAMES = {".gitkeep", ".DS_Store", "DATASET_CARD.md"}
REDACTED = "excluded_post"


def sha256(path: Path) -> str:
    """sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> int | None:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    if path.suffix == ".csv":
        return len(pd.read_csv(path))
    if path.suffix == ".parquet":
        return len(pd.read_parquet(path))
    return None


def file_manifest(root: Path) -> dict[str, dict]:
    """sha256, rows and bytes for every file under root except the manifest itself, keyed by relative path."""
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p != root / MANIFEST):
        rel = path.relative_to(root).as_posix()
        files[rel] = {"sha256": sha256(path), "rows": _rows(path), "bytes": path.stat().st_size}
    return files


def excluded_ids(gold: Path) -> set[str]:
    """Post ids that annotation excluded (exclude_flag = yes in the adjudicated labels)."""
    labels = pd.read_csv(gold / "emotion-recognition" / "annotations_adjudicated.csv", dtype={"post_id": str})
    return set(labels.loc[labels["exclude_flag"].astype(str).str.lower() == "yes", "post_id"])


def _redact_jsonl(src: Path, dst: Path, excluded: set[str]) -> int:
    """Copy a JSONL file, blanking advice text for excluded posts. Returns the number of records redacted."""
    n = 0
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("post_id")) in excluded and str(record.get("task", "")).startswith("advice"):
                record["raw_output"] = None
                record["redacted"] = REDACTED
                n += 1
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
    return n


def _git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


TEST_FILE = "data/test.parquet"
# Column order of the test split: ids, the text as models saw it, the raw fields, gold labels, community reply, design
TEST_COLUMNS = ["post_id", "text", "problem_goal", "context", "previous_attempts", "created_at",
                "emotion", "emotion_original", "emotion_type", "cultural_concept", "expression", "domain",
                "need_type", "label_source", "reply_comment_id", "reply_body", "reply_score", "arm", "domain_guess",
                "stratum", "post_length_words"]


def test_split(silver: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """
    The benchmark as one table: every kept post with its text, gold labels and top community reply, in sample order.

    Args:
        silver: The silver table (PII-masked).
        paths: Where the gold layer is.

    Returns:
        One row per kept post, TEST_COLUMNS. `emotion` is the scoring label (merges applied), `emotion_original`
        the adjudicated label before merging; `text` is the post block exactly as every prompt shows it.
    """
    gold = load.labels(paths).rename(columns={"concept": "cultural_concept"}).drop(columns=["arm", "post_length_words"])
    source = pd.read_csv(paths.adjudicated, dtype=str)[["post_id", "label_source"]]
    sample = pd.read_csv(paths.sample, dtype={"post_id": str})
    silver = silver.assign(post_id=silver["post_id"].astype(str))
    kept = sample[sample["post_id"].isin(gold["post_id"])]
    missing = set(kept["post_id"]) - set(silver["post_id"])
    if missing:
        raise SystemExit(f"{len(missing)} sample posts are not in silver (e.g. {sorted(missing)[:3]}): "
                         "is this the committed silver file?")
    table = (kept.merge(silver, on="post_id", how="left", validate="one_to_one")
             .merge(gold, on="post_id", how="left", validate="one_to_one")
             .merge(source, on="post_id", how="left", validate="one_to_one"))
    if table["post_id"].isin(excluded_ids(paths.gold)).any():
        raise SystemExit("an excluded post reached the test split")
    table["text"] = post_text(table)
    return table[[c for c in TEST_COLUMNS if c in table]].reset_index(drop=True)


def build_release(paths: Paths, out: Path, version: str, force: bool = False) -> Path:
    """
    Write the release folder: data/test.parquet and data/test.csv (posts + gold labels), gold/ (redacted), codebook/, prompts/, README.md (the dataset card),
    MANIFEST.json.

    Args:
        paths: Where the working gold layer and silver are.
        out: Parent folder; the release goes to out/payo-bench-<version>.
        version: Release version, e.g. "v1.0".
        force: Replace an existing release folder of the same version.

    Returns:
        The release folder.
    """
    target = out / f"payo-bench-{version}"
    if target.exists():
        if not force:
            raise SystemExit(f"{target} exists. Bump [release] version in config.toml, or pass --force.")
        shutil.rmtree(target)
    excluded = excluded_ids(paths.gold)
    gold_out = target / "gold"
    redacted = 0
    for src in sorted(p for p in paths.gold.rglob("*") if p.is_file()):
        rel = src.relative_to(paths.gold)
        if src.name in SKIP_NAMES or SKIP_PARTS & set(rel.parts):
            continue
        dst = gold_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".jsonl":
            redacted += _redact_jsonl(src, dst, excluded)
        else:
            shutil.copy2(src, dst)

    sample = pd.read_csv(paths.sample, dtype={"post_id": str})
    posts = test_split(pd.read_parquet(paths.silver), paths)
    (target / TEST_FILE).parent.mkdir(parents=True, exist_ok=True)
    posts.to_parquet(target / TEST_FILE, index=False)
    posts.to_csv((target / TEST_FILE).with_suffix(".csv"), index=False)  # the same table, readable without code
    for name, folder in INSTRUMENTS.items():
        shutil.copytree(folder, target / name, ignore=shutil.ignore_patterns(*SKIP_NAMES))
    shutil.copy2(CARD, target / "README.md")

    manifest = {
        "name": "payo-bench",
        "version": version,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "built_from_commit": _git_commit(),
        "silver_sha256": sha256(paths.silver),
        "n_sample_posts": len(sample),
        "n_posts_with_text": len(posts),
        "n_excluded_posts": len(excluded),
        "n_redacted_records": redacted,
        "files": file_manifest(target),
    }
    (target / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


def verify_release(root: Path) -> list[str]:
    """
    Check a release folder against its MANIFEST.json.

    Returns:
        One message per problem (missing, changed or unlisted file); empty when the copy is exact.
    """
    manifest_path = root / MANIFEST
    if not manifest_path.exists():
        return [f"no {MANIFEST} in {root}"]
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    problems = []
    for rel, meta in expected.items():
        path = root / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif sha256(path) != meta["sha256"]:
            problems.append(f"changed: {rel}")
    listed = set(expected) | {MANIFEST}
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        # Download tools leave their own cache folders (e.g. .cache/huggingface); those are not data
        if path.is_file() and rel not in listed and not rel.startswith("."):
            problems.append(f"not in manifest: {rel}")
    return problems


def _compare_table(ref: pd.DataFrame, new: pd.DataFrame, rtol: float, atol: float) -> str | None:
    if list(ref.columns) != list(new.columns):
        return f"columns differ: {list(ref.columns)} vs {list(new.columns)}"
    if ref.shape != new.shape:
        return f"shape {ref.shape} vs {new.shape}"
    for col in ref.columns:
        a, b = ref[col], new[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            if not np.allclose(av, bv, rtol=rtol, atol=atol, equal_nan=True):
                worst = np.nanmax(np.abs(av - bv))
                return f"column {col!r}: max abs difference {worst:.3g}"
        elif not a.astype(str).equals(b.astype(str)):
            return f"column {col!r}: values differ"
    return None


def compare_results(reference: Path, regenerated: Path, rtol: float = 1e-6, atol: float = 1e-9) -> tuple[int, list[str]]:
    """
    Compare every committed results table with the regenerated one, numbers within a tolerance.

    Args:
        reference: The committed 03-evaluation/results folder.
        regenerated: The folder the rerun wrote.
        rtol, atol: Tolerance for numeric columns (floating-point differences across machines).

    Returns:
        (tables compared, one message per mismatch).
    """
    problems = []
    tables = sorted(reference.rglob("*.csv"))
    for ref_path in tables:
        rel = ref_path.relative_to(reference)
        new_path = regenerated / rel
        if not new_path.exists():
            problems.append(f"{rel}: not regenerated")
            continue
        issue = _compare_table(pd.read_csv(ref_path), pd.read_csv(new_path), rtol, atol)
        if issue:
            problems.append(f"{rel}: {issue}")
    for new_path in sorted(regenerated.rglob("*.csv")):
        rel = new_path.relative_to(regenerated)
        if not (reference / rel).exists():
            problems.append(f"{rel}: regenerated but has no committed reference")
    return len(tables), problems
