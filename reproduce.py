"""
Reproduce every table and figure in the paper from the released dataset, and check them against the committed
results.

    uv run python reproduce.py                         # the dataset bundled in dataset/, rerun, compare
    uv run python reproduce.py --data path/to/payo-bench-v1.0   # another copy of the release
    uv run python reproduce.py --gold 02-llm/gold      # the committed gold layer (text-free), no dataset needed

Steps:
  1. get the data: the copy bundled in dataset/payo-bench-<version>/; if it is missing, download the release from
     Hugging Face, or use --data
  2. verify it: every file against the release's MANIFEST.json (sha256)
  3. rerun the eight analysis notebooks on it, writing to reproduction/ (nothing in the repo is overwritten)
  4. compare every regenerated table with the committed one in 03-evaluation/results/

The exit code is 0 only if the data verifies and every table matches.
"""

import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLED = ROOT / "dataset"
EVAL_DIR = ROOT / "03-evaluation"
REFERENCE = EVAL_DIR / "results"
CONFIG = EVAL_DIR / "config.toml"


def say(text: str) -> None:
    print(f"\n== {text}", flush=True)


def download(repo: str, version: str, out: Path) -> Path:
    """Download the release from the Hugging Face Hub into out/payo-bench-<version>."""
    from dotenv import load_dotenv  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError  # noqa: PLC0415

    load_dotenv(ROOT / ".env")
    target = out / f"payo-bench-{version}"
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=target, token=os.environ.get("HF_TOKEN") or None)
    except GatedRepoError:
        sys.exit(f"Stopped: {repo} is gated. Accept its terms at https://huggingface.co/datasets/{repo}, put a token "
                 "in .env as HF_TOKEN, and rerun.")
    except RepositoryNotFoundError:
        sys.exit(f"Stopped: dataset {repo} not found (or no access). Check [release] hf_repo in {CONFIG}.")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="a release folder you already have (has MANIFEST.json)")
    source.add_argument("--gold", type=Path, help="a gold layer folder to use directly (no manifest check)")
    parser.add_argument("--out", type=Path, default=ROOT / "reproduction", help="where outputs go (default: reproduction/)")
    parser.add_argument("--rtol", type=float, default=1e-6, help="relative tolerance for numeric columns")
    args = parser.parse_args()

    from payo_eval.release import compare_results, verify_release  # noqa: PLC0415

    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["release"]
    args.out.mkdir(parents=True, exist_ok=True)

    if args.gold:
        gold = args.gold.resolve()
        say(f"1-2. data: using the gold layer at {gold} as is")
    else:
        data = args.data.resolve() if args.data else None
        bundled = BUNDLED / f"payo-bench-{cfg['version']}"
        if data is None and bundled.exists():
            data = bundled
        if data is None:
            say(f"1. data: downloading {cfg['hf_repo']} ({cfg['version']})")
            data = download(cfg["hf_repo"], cfg["version"], args.out / "data")
        else:
            say(f"1. data: {data}")
        problems = verify_release(data)
        if problems:
            sys.exit("Stopped: the data does not match its MANIFEST.json:\n  " + "\n  ".join(problems[:20]))
        say("2. data: every file matches MANIFEST.json")
        gold = data / "gold"

    results, figures, notebooks = args.out / "results", args.out / "figures", args.out / "notebooks"
    say(f"3. analysis: running the notebooks (outputs in {args.out})")
    env = os.environ | {"PAYO_GOLD_DIR": str(gold), "PAYO_RESULTS_DIR": str(results),
                        "PAYO_FIGURES_DIR": str(figures)}
    code = ("import sys; from pathlib import Path; sys.path.insert(0, '.'); import workflow; "
            f"workflow.run_notebooks(Path({str(notebooks)!r}))")
    if subprocess.run([sys.executable, "-c", code], cwd=EVAL_DIR, env=env, check=False).returncode != 0:
        sys.exit("Stopped: a notebook failed (message above).")

    say("4. compare: regenerated tables vs the committed 03-evaluation/results/")
    n, problems = compare_results(REFERENCE, results, rtol=args.rtol)
    if problems:
        print("\n".join(f"  MISMATCH {p}" for p in problems))
        sys.exit(f"\n{len(problems)} of {n} tables differ.")
    print(f"  all {n} tables match (rtol {args.rtol:g}). Figures: {figures}/paper/")


if __name__ == "__main__":
    main()
