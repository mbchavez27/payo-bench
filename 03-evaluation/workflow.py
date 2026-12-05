"""
The human-in-the-loop workflow, one command per gate. See RUNBOOK.md for the full order.

    uv run python 03-evaluation/workflow.py status
    uv run python 03-evaluation/workflow.py sample              # B. keyword pre-screen, stratified sample, sheets
    uv run python 03-evaluation/workflow.py annotation-sheets   # B1. rebuild the sheets (same posts), e.g. after a schema change
    uv run python 03-evaluation/workflow.py rating-candidates   # B2. rated-set candidates (for the P-Oracle grid)
        (GPU, pipeline.py: recognition + P0 + P-Oracle grid; outputs stay unopened until D)
    uv run python 03-evaluation/workflow.py adjudication-sheet  # C. collect blind annotations, disagreements
    uv run python 03-evaluation/workflow.py finalize-labels     # D. gold labels, merges, κ gate, P-Oracle selected
    uv run python 03-evaluation/workflow.py rating-sheets       # E. blinded rating sheets
    uv run python 03-evaluation/workflow.py collect-ratings     # F. ratings.csv, bestfit.csv
    uv run python 03-evaluation/workflow.py analyze             # run notebooks 01-08 headless
    uv run python 03-evaluation/workflow.py smoke               # whole chain on synthetic data
    uv run python 03-evaluation/workflow.py release             # the public dataset folder (release/), for upload
    uv run python 03-evaluation/workflow.py export-public       # text-free model outputs for git (gold/public/)

Optional (not used in v1.3): pilot-sheets, pilot-merge, pilot-adjudicate (a shared pilot), and
prescreen-sheet (a manual pre-screen, with [prescreen] method = "manual").

Sheets go to 02-llm/work/ (gitignored: they contain post text). Ids and labels go to 02-llm/gold/.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from payo_eval import steps

EVAL_DIR = Path(__file__).resolve().parent
NOTEBOOKS = ["01-label-finalization", "02-emotion-recognition", "03-advice-quality", "04-strategy-drift",
             "05-linking", "06-reliability", "07-multiple-comparisons", "08-figures"]


def run_notebooks(out_dir: Path | None = None) -> None:
    """Execute every analysis notebook top to bottom (in place, or into out_dir)."""
    for name in NOTEBOOKS:
        path = EVAL_DIR / f"{name}.ipynb"
        argv = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(path),
                "--ExecutePreprocessor.timeout=1800"]
        argv += ["--output-dir", str(out_dir)] if out_dir else ["--inplace"]
        print(f"Running {name} ...", flush=True)
        subprocess.run(argv, check=True, cwd=EVAL_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["status", "pilot-sheets", "pilot-merge", "pilot-adjudicate",
                                            "prescreen-sheet", "sample", "annotation-sheets", "rating-candidates", "adjudication-sheet", "finalize-labels",
                                            "rating-sheets", "collect-ratings", "analyze", "smoke", "release", "export-public"])
    parser.add_argument("--force", action="store_true", help="overwrite existing sheets/outputs of this step")
    parser.add_argument("--accept-kappa", action="store_true", help="finalize-labels: continue past the κ gate")
    parser.add_argument("--dir", type=Path, help="smoke: folder for the synthetic run (default: a temp folder); "
                                                  "release: parent folder (default: release/)")
    args = parser.parse_args()

    match args.command:
        case "status":
            steps.status()
        case "pilot-sheets":
            steps.pilot_sheets(args.force)
        case "pilot-merge":
            steps.pilot_merge(args.force)
        case "pilot-adjudicate":
            steps.pilot_adjudicate()
        case "prescreen-sheet":
            steps.prescreen_sheet(args.force)
        case "sample":
            steps.sample(args.force)
        case "annotation-sheets":
            steps.annotation_sheets(args.force)
        case "rating-candidates":
            steps.rating_candidates_step(args.force)
        case "adjudication-sheet":
            steps.adjudication_sheet(args.force)
        case "finalize-labels":
            steps.finalize_labels(args.accept_kappa)
        case "rating-sheets":
            steps.rating_sheets(args.force)
        case "collect-ratings":
            steps.collect_rating_sheets()
        case "analyze":
            run_notebooks()
        case "smoke":
            from payo_eval.synthetic import smoke  # noqa: PLC0415

            smoke(args.dir, lambda out: run_notebooks(out))
        case "release":
            from payo_eval.paths import get_paths, load_config  # noqa: PLC0415
            from payo_eval.release import build_release  # noqa: PLC0415

            paths = get_paths()
            cfg = load_config(paths)["release"]
            folder = build_release(paths, args.dir or EVAL_DIR.parent / "release", cfg["version"], args.force)
            print(f"Release written to {folder}\nUpload it (gated dataset, see 02-llm/gold/DATASET_CARD.md):\n"
                  f"  uv run hf upload {cfg['hf_repo']} {folder} . --repo-type dataset")
        case "export-public":
            from payo_eval.public import export  # noqa: PLC0415

            for path in export():
                print(f"wrote {path}")


if __name__ == "__main__":
    main()
