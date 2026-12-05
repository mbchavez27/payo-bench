# Payo Benchmark: Evaluating LLM Recognition of Filipino Cultural Emotions and Advice Generation on Help-Seeking Posts

![Status](https://img.shields.io/badge/status-coursework-lightgrey)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
[![Website](https://img.shields.io/badge/website-mbchavez27.github.io%2Fpayo--bench-000000?logo=github)](https://mbchavez27.github.io/payo-bench/)

This repository holds a benchmark that tests two things about small open LLMs on Tagalog and Taglish help-seeking posts from r/AdvicePH:

- **Recognition:** whether the model can name the emotion in a post, including culture-bound emotions such as *hiya* and *tampo*.
- **Advice:** whether the model's advice (*payo*) fits the culture.

Two 4B models built on the same base are compared:

- **Gemma 3 4B** ([`google/gemma-3-4b-it`](https://huggingface.co/google/gemma-3-4b-it)), the general model.
- **SEA-LION v4 4B** ([`aisingapore/Gemma-SEA-LION-v4-4B-VL`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v4-4B-VL)), the regionally adapted model.

The LLMs only perform the two study tasks. People produced every label and rating, and code computed every statistic.

You can step through the pipeline and results interactively at
**[mbchavez27.github.io/payo-bench](https://mbchavez27.github.io/payo-bench/)**.

Max Benedict Chavez, Airon Matthew Bantillo, Jerome Andrei Aglugub, Jayhan Charlizze Esparas and Ethan Jude R. Reyes
(De La Salle University)

> [!NOTE]
> This is a coursework project. The repository is self-contained: downloading it as a ZIP gives the code, the full
> dataset ([`dataset/`](dataset/)), every result table and figure, and a script that reruns the analysis.

## The benchmark

| | |
| --- | --- |
| **Posts** | 236 posts from r/AdvicePH, sampled to balance posts that keywords mark as likely cultural against controls, and spread across relationship domains. After annotation, 214 posts remain and 22 were excluded for safety reasons. Personal details are masked, and each post is paired with its top-voted community reply. |
| **Task A: emotion recognition** | The model picks the post's primary emotion and its cultural concept. The emotion set covers culture-bound, shared and `none_practical` labels ([codebook](02-llm/codebook/codebook.md), [schema](02-llm/gold/emotion-recognition/label-schema.json)). |
| **Task B: advice generation** | The model writes a Taglish reply in two conditions: from the post alone (P0), and with the gold emotion and concept added to the prompt (P-Oracle). |
| **Ratings** | Each of 60 posts has 5 replies: the community reply plus each model under P0 and P-Oracle. Two authors rated all 300 blind to source, on empathy, cultural fit, helpfulness and register: each post by one author, and 15 posts (25%) by both to measure agreement. They also coded the advice strategy and picked the best-fit reply ([rubric](02-llm/codebook/rating-rubric.md)). |
| **Analysis** | Hypotheses H1a–H4b were written in an analysis plan before testing, with Holm correction applied within each family ([`analysis-plan.md`](03-evaluation/analysis-plan.md)). |

The model run is fully recorded in [`02-llm/gold/run_record.json`](02-llm/gold/run_record.json): model revisions, prompts and their sha256 hashes, decoding settings and engine versions.

## Project structure

```text
├── 00-data/bronze           # Raw r/adviceph dump (not in git, never edited)
├── 01-preprocessing         # PII masking; template posts paired with their top reply (silver)
├── 02-llm                   # Codebook, prompts, Gemma / SEA-LION runs, frozen gold artifacts
├── 03-evaluation            # Label finalization, statistics, notebooks, results and figures
├── dataset                  # The dataset: masked posts, gold labels, model outputs, ratings (CC BY-NC 4.0)
├── web                      # Project website (plain HTML/CSS/JS), deployed on GitHub Pages
├── pipeline.py              # Runs the study end to end, stopping at each human step
├── reproduce.py             # Reruns every analysis from the dataset and checks it against the paper
└── benchmark.py             # Scores your own model on Task A
```

The raw Reddit dump (`00-data/bronze`) and the full preprocessed pool (`01-preprocessing/silver`) are not in git, since
they hold usernames and posts outside the benchmark. Everything the paper uses is in [`dataset/`](dataset/), and each
layer has a `MANIFEST.json` with sha256 hashes and row counts for checking your copy.

## Setting up

This project uses [uv](https://docs.astral.sh/uv/) to manage packages.

1. Run `uv sync --frozen` to create the environment (Python 3.12, versions pinned in `uv.lock`).
   On the GPU machine, use `uv sync --extra full` to add vLLM.
2. Run `uv run jupyter lab` to open the notebooks.

## Reproduction

From a fresh clone or the downloaded ZIP, with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
uv sync --frozen               # Python 3.12 and the pinned packages
uv run python reproduce.py     # rerun every statistic, table and figure, and check them
```

The script:

1. checks every file in [`dataset/payo-bench-v1.0/`](dataset/payo-bench-v1.0/) against its `MANIFEST.json`;
2. reruns the eight analysis notebooks on that data;
3. compares each of the 42 regenerated tables with the committed one in
   [`03-evaluation/results/`](03-evaluation/results/).

It writes only to `reproduction/` and exits with code 0 only if every table matches. It needs no GPU, no account and
no download, and takes a few minutes on a laptop. `uv run python reproduce.py --gold 02-llm/gold` does the same from
the text-free gold layer alone.

The model outputs were generated once on a GPU (vLLM, FP32, greedy decoding) and are included, so reproduction does
not rerun the models. To regenerate them, see [`02-llm/scripts/README.md`](02-llm/scripts/README.md);
[`02-llm/gold/run_record.json`](02-llm/gold/run_record.json) pins the model revisions, prompts and engine versions.

To run the whole study end to end, use `uv run python pipeline.py`. It needs the raw data, so only the authors can run it.
It skips steps that are already done, and when it reaches a human step it stops and explains what to do.
[`RUNBOOK.md`](RUNBOOK.md) lists every step.

## Benchmark your own model

Task A is scored automatically:

1. Run your model on the posts in [`dataset/payo-bench-v1.0/data/test.csv`](dataset/payo-bench-v1.0/data/test.csv) using
   [`emotion-recognition_v4.md`](02-llm/prompts/emotion-recognition_v4.md).
2. Score its predictions:

```bash
uv run python benchmark.py my_predictions.jsonl --name my-model   # JSONL/CSV: post_id, emotion[, cultural_concept]
```

The output gives accuracy and macro-F1 with 95% bootstrap confidence intervals, alongside Gemma's and SEA-LION's scores. It includes the overall score, culture-bound vs shared emotions, and explicit vs implicit expression.

## Website

The source for [mbchavez27.github.io/payo-bench](https://mbchavez27.github.io/payo-bench/) is in `web/`. It is a
static site with no build step, generated from the committed results.

```bash
uv run python web/build_data.py     # regenerate web/data.json from the results
python3 -m http.server -d web 8000  # open http://localhost:8000
```

The site deploys on every push to `web/`. The example post on the site is invented, and no real Reddit text is shown.
See [`web/README.md`](web/README.md).

## Dataset

[`dataset/payo-bench-v1.0/`](dataset/payo-bench-v1.0/) holds the full benchmark. Its dataset card is
[`dataset/payo-bench-v1.0/README.md`](dataset/payo-bench-v1.0/README.md).

| Path | Contents |
| --- | --- |
| `data/test.csv` (and `.parquet`) | the 214 kept posts: PII-masked text, gold labels, top community reply |
| `gold/emotion-recognition/` | every annotator's labels, the adjudication, gold labels, Task A model outputs |
| `gold/advice-generation/` | every Task B reply (P0, P-Oracle, and the P-Oracle grid) |
| `gold/author-ratings/` | the 375 ratings, best-fit choices and the blinding keys |
| `gold/variance/` | the sampled-decoding reruns used for the stability check |
| `codebook/`, `prompts/` | the annotation codebook, rating rubric and every prompt |

Personal details in the posts are masked (`[NAME]`, `[EMAIL]`, `[URL]`, `[PHONE]`, `[HANDLE]`). The 22 posts excluded at
annotation (minors or abuse, self-harm or crisis, sexual content, identifying details) have no text, and model replies to
them are blanked. The raw Reddit dump, usernames and the name list used for masking are not included.

**Terms of use:** the gold labels, model outputs and ratings are CC BY-NC 4.0. The masked post and reply text
remains its Reddit authors' and is not covered by that license. It is included for non-commercial research only, and
a post is removed if its author asks. Do not try to re-identify any author or person mentioned.

To rebuild the folder from the authors' private data: `uv run python 03-evaluation/workflow.py release --dir dataset --force`.

## Citation

See [`CITATION.cff`](CITATION.cff), or use "Cite this repository" on GitHub.

## License

Code: [MIT](LICENSE). Gold labels, model outputs and ratings: CC BY-NC 4.0. Post and reply text: its Reddit authors', included for non-commercial research only (see [Dataset](#dataset)).
