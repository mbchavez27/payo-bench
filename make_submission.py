"""
Build the private course submission: the repository at HEAD plus the silver dataset, as one ZIP.

The silver layer (1,881 PII-masked posts with their top replies) is gitignored and must never be pushed: most of its
posts were never screened for minors, abuse or self-harm. This ZIP is for the instructor only. The raw bronze dump
(usernames) is never included.

    uv run python make_submission.py                      # writes ~/Downloads/payo-bench-submission.zip
    uv run python make_submission.py --out path/to.zip

Put the final paper and slides in docs/ (paper.pdf, slides.pdf) before building; they are added if present.
"""

import argparse
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SILVER = ROOT / "01-preprocessing" / "silver" / "advice_pairs.parquet"
DOCS = ROOT / "docs"
PREFIX = "payo-bench"
NOTE = """# Submission copy (private)

This ZIP is the payo-bench repository plus the silver dataset, for course grading only. Do not redistribute it.

- `01-preprocessing/silver/advice_pairs.parquet` and `.csv`: 1,881 PII-masked r/AdvicePH posts with their top-voted
  reply. Only the 236 sampled posts were screened for minors, abuse, self-harm and sexual content; the rest were not.
- `dataset/payo-bench-v1.0/`: the 214-post benchmark (gold labels, model outputs, ratings).
- To rerun every result: install uv, then `uv sync --frozen` and `uv run python reproduce.py` (all 42 tables should match).

The raw Reddit dump (usernames) is not included.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path.home() / "Downloads" / "payo-bench-submission.zip")
    args = parser.parse_args()
    if not SILVER.exists():
        sys.exit(f"Missing {SILVER}: the silver layer is only on the authors' machine.")
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                      text=True, check=True).stdout.strip():
        print("Note: uncommitted changes to tracked files are NOT in the ZIP (it packs HEAD). Commit them first.")

    archive = subprocess.run(["git", "archive", "--format=zip", f"--prefix={PREFIX}/", "HEAD"], cwd=ROOT,
                             capture_output=True, check=True).stdout
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as source, \
            zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            target.writestr(item, source.read(item))
        silver_dir = f"{PREFIX}/01-preprocessing/silver"
        target.write(SILVER, f"{silver_dir}/advice_pairs.parquet")
        target.writestr(f"{silver_dir}/advice_pairs.csv", pd.read_parquet(SILVER).to_csv(index=False))
        target.writestr(f"{PREFIX}/SUBMISSION.md", NOTE)
        for pdf in sorted(DOCS.glob("*.pdf")) if DOCS.exists() else []:
            target.write(pdf, f"{PREFIX}/docs/{pdf.name}")
            print(f"  added docs/{pdf.name}")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
