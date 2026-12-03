# payo-bench
Payo Benchmark: Gemma vs. SEA-LION on Filipino emotion recognition and empathic advice generation, rated blind by the authors.

## Reproduce the paper

The dataset is on Hugging Face as a gated dataset (PII-masked post text, gold labels, every model output, the
author ratings; card: [`02-llm/gold/DATASET_CARD.md`](02-llm/gold/DATASET_CARD.md)). With [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen                 # exact environment from uv.lock (Python 3.12)
cp .env.example .env             # HF_TOKEN=..., after accepting the dataset's terms on its page
uv run python reproduce.py       # download, check sha256, rerun all 8 analysis notebooks, compare with the paper's tables
```

`reproduce.py` writes to `reproduction/` and never touches the repo. It exits 0 only if every file matches the
release's `MANIFEST.json` and every regenerated table in `reproduction/results/` matches the committed one in
[`03-evaluation/results/`](03-evaluation/results/). The paper's figures are written to `reproduction/figures/paper/`.
A CPU laptop is enough, and it takes a few minutes.

What can be rerun from the release, and what needs more:

| Step | From the release? |
| --- | --- |
| Every statistic, table and figure | Yes: `reproduce.py` |
| Rerunning the models on the benchmark posts | Yes, for the 214 kept posts: an NVIDIA GPU, `uv sync --extra full`, and `02-llm/scripts/run.py` with the model revisions, prompts and decoding in `gold/run_record.json` |
| Sampling, PII masking, preprocessing | No: they need the raw Reddit dump (usernames) and the private name list, which are not released. Their outputs are pinned by sha256 in the committed `MANIFEST.json` files |

## Run the study (authors)

**What to do next:** run `uv run python pipeline.py` (below), then follow [`RUNBOOK.md`](RUNBOOK.md). Every remaining step is either filling in a sheet or running one command.

## Usage

### One command

```bash
uv sync                        # once (on the GPU PC: uv sync --extra full, and put HF_TOKEN in .env)
uv run python pipeline.py
```

`pipeline.py` runs every automatic step that can run on this machine, skips what is already done, and stops at the next human step with instructions. Rerun it any time; it resumes.

| # | Stage | What it runs | Where |
| --- | --- | --- | --- |
| 1 | Silver | `01-preprocessing/01-preprocessing.ipynb` (bronze → `silver/advice_pairs.parquet`), only if silver is missing; then checks it against `silver/MANIFEST.json` | Main machine (needs the bronze dump and the private `pii/name_review.csv`). Other machines copy the parquet file instead |
| 2 | Sample | `03-evaluation/workflow.py sample` (keyword pre-screen, 236 stratified posts, one annotation sheet per person) and `rating-candidates` (71 rated-set candidates) | Any machine; done once, then committed |
| 3 | All GPU work | `02-llm/scripts/run.py --profile full`: GPU check, a 3-post trial, emotion recognition + P0 advice (both models) with variance runs, and the **P-Oracle grid** (each candidate × every emotion × concept; `finalize-labels` later picks the reply matching the gold label) | GPU PC: Linux or WSL2, NVIDIA RTX 30-series or newer, 8 GB+ (FP8 is picked automatically under 11 GB). Free alternative: Kaggle 2× T4 with `--precision fp32 --tp 2` and the speed flags in `02-llm/scripts/README.md` (`02-llm/scripts/kaggle_full_run.ipynb`) |

On a small or busy GPU, pass vLLM options through: `uv run python pipeline.py --gpu-mem 0.8`. Use the same flags for every run.

### Typical flow

All GPU work happens first, in one session. People are only needed after it.

```bash
# Main machine (Mac)
uv run python pipeline.py                       # silver ok, sample + candidates ok, "no GPU here"
# GPU PC: copy 01-preprocessing/silver/advice_pairs.parquet over first (it is gitignored)
git pull && uv sync --extra full && cp .env.example .env
uv run python pipeline.py                       # all GPU work; copy 02-llm/gold/ back, unopened
# People: annotate blind; then on the main machine:
uv run python 03-evaluation/workflow.py adjudication-sheet   # Ethan fills it
uv run python 03-evaluation/workflow.py finalize-labels      # labels frozen + P-Oracle selected
uv run python 03-evaluation/workflow.py rating-sheets        # rate, then collect-ratings
uv run python 03-evaluation/workflow.py analyze              # every statistical test
```

`uv run python 03-evaluation/workflow.py status` shows where the study is. [`RUNBOOK.md`](RUNBOOK.md) has every step, including the human ones; each stage's README has the details ([`01-preprocessing`](01-preprocessing/README.md), [`02-llm/scripts`](02-llm/scripts/README.md), [`03-evaluation`](03-evaluation/README.md)).

## Repository layout

The repo reads top to bottom in pipeline order. Each medallion layer sits inside the stage that produces it.

```
00-data/bronze/            Raw r/adviceph dump (immutable)
01-preprocessing/silver/   Template posts paired with their top-voted reply
02-llm/gold/               Frozen benchmark artifacts + Gemma / SEA-LION outputs
02-llm/work/               Sheets for annotators and raters (gitignored; contain post text)
03-evaluation/             Workflow commands, statistics, notebooks
```

| Layer  | Location                   | Rule                                        |
| ------ | -------------------------- | ------------------------------------------- |
| Bronze | `00-data/bronze/`          | Never edited                                |
| Silver | `01-preprocessing/silver/` | Regenerable from bronze by code             |
| Gold   | `02-llm/gold/`             | Versioned and frozen; what the paper reports on |

Data files are not in git. Each layer has a committed `MANIFEST.json` (sha256 + row counts) for checking your copy. See [`00-data/README.md`](00-data/README.md) for the full data contract. The public copy of the gold layer is built by `uv run python 03-evaluation/workflow.py release` (RUNBOOK §7).

## License and citation

Code: MIT ([`LICENSE`](LICENSE)). Dataset: CC BY-NC 4.0, non-commercial research, gated (see the dataset card). Cite with [`CITATION.cff`](CITATION.cff).
