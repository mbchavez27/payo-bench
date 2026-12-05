---
license: cc-by-nc-4.0
language:
  - tl
  - en
pretty_name: Payo Benchmark
size_categories:
  - n<1K
task_categories:
  - text-classification
  - text-generation
tags:
  - filipino
  - taglish
  - emotion-recognition
  - empathy
  - advice
  - culture
  - reddit
extra_gated_prompt: >-
  The posts come from public r/adviceph threads. They are PII-masked, but they describe real people's personal
  problems. By requesting access you agree to use the data for non-commercial research only, not to try to
  re-identify any author or person mentioned, not to use the post text commercially, and to delete your copy if
  a post's author asks for removal.
extra_gated_fields:
  Name: text
  Affiliation: text
  Intended use: text
  I agree to the terms above: checkbox
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test.parquet
---

# Payo Benchmark

A resource for **Filipino empathic computing and NLP**: how well do language models recognize what Filipinos feel,
including culture-bound emotions such as *hiya*, *tampo* and *sama ng loob*, and do they give advice that fits?
It is built from real Tagalog / Taglish advice-seeking posts on r/adviceph and has three parts:

1. **A codebook** (`codebook/`) for annotating Filipino emotions in text: culture-bound and shared emotions,
   cultural concepts (*utang na loob*, *hiya*, *pakikisama*, *amor propio*, family obligation, …), explicit vs
   implicit expression, relationship domain and need type, each with definitions, cues, sources checked against
   the literature (`source-verification.md`) and decision rules. It comes with a rating rubric for empathic advice
   (empathy, cultural fit, helpfulness, register, safe escalation, harm) and an advice-strategy codebook
   (autonomy vs relational obligation).
2. **A dataset**: 214 PII-masked posts with their top community reply, gold emotion and concept labels from five
   annotators with adjudication (every annotator's raw labels included), and blind author ratings of 300 replies.
3. **A benchmark** with two tasks and two baselines, Gemma 3 4B and SEA-LION v4 4B:
   - **Task A, emotion recognition:** scored automatically with `benchmark.py` in the code repository.
   - **Task B, empathic advice:** generated with and without the gold emotion, then rated by people with the rubric.

   Every prompt and every model output is included.

Code, analysis plan and the paper's analyses: <https://github.com/mbchavez27/payo-bench>. Every table and figure in
the paper is regenerated from this dataset with one command (see "Reproducing the paper").

## Loading

```python
from datasets import load_dataset

test = load_dataset("mbchavez27/payo-bench", split="test")   # gated: accept the terms, then `hf auth login`
test[0]["text"], test[0]["emotion"], test[0]["cultural_concept"]
```

Or with pandas, from a downloaded copy: `pd.read_parquet("data/test.parquet")`. It is a **test set only** (no
train or dev split): 214 posts are too few to train on, and training on them would spoil the benchmark.

## Contents

| Path | What |
| --- | --- |
| `data/test.parquet` | **the benchmark, one row per post** (214, the `test` split): `text` (the post exactly as the models saw it), its fields (`problem_goal`, `context`, `previous_attempts`, `created_at`), the gold labels (`emotion` for scoring, `emotion_original` before merges, `emotion_type`, `cultural_concept`, `expression`, `domain`, `need_type`, `label_source`), the top-voted community reply (`reply_comment_id`, `reply_body`, `reply_score`) and the sample design (`arm`, `domain_guess`, `stratum`, `post_length_words`) |
| `gold/sample_posts.csv` | the 236-post stratified sample (ids and strata) |
| `gold/emotion-recognition/` | label schema, keyword pre-screen, annotation assignment, every annotator's labels, adjudication decisions, gold labels (`annotations_adjudicated.csv`), scoring-time merge map, and both models' predictions (`predictions_<model>.jsonl`) |
| `gold/advice-generation/` | replies without the emotion (`replies_<model>_p0.jsonl`), with the gold emotion (`replies_<model>_oracle.jsonl`), and the full P-Oracle grid (`oracle_grid/`: every candidate post × every emotion × concept) |
| `gold/variance/` | sampled-decoding reruns (30 posts × 3 seeds) |
| `gold/author-ratings/` | rated posts, rating assignment, blinding keys, rubric ratings and best-fit choices |
| `gold/chat_templates/`, `gold/run_record.json`, `gold/MANIFEST.json` | exact chat templates, model revisions, decoding settings and engine versions of the model run |
| `codebook/` | annotation codebook, advice-strategy codebook, rating rubric, source verification, sheet templates |
| `prompts/` | every prompt version; the paper used `emotion-recognition_v4`, `advice-p0_v5`, `advice-oracle_v5` |
| `MANIFEST.json` | sha256, rows and bytes for every file in this release |

Every model record carries the model revision, prompt version and sha256, the rendered-prompt sha256, decoding
settings, token counts and the raw output. Field definitions: `gold/README.md` in the code repository.

## Collection and processing

- **Source:** r/adviceph posts that follow the subreddit's template (problem / context / previous attempts), each
  paired with its top-voted reply. Dump dated 2026-11-06.
- **PII:** no usernames. Emails, URLs, phone numbers, handles and person names (NER, then reviewed by hand) are
  replaced by `[EMAIL]`, `[URL]`, `[PHONE]`, `[HANDLE]`, `u/[USER]`, `[NAME]`.
- **Sample:** 236 posts stratified by culture-likely keyword pre-screen × relationship domain; 25% double-annotated.
- **Labels:** five author-annotators, one adjudicator, codebook in the repository. Labels with fewer than 15 posts
  are merged at scoring time only (`merges.json`).
- **Exclusions:** 22 posts were excluded at annotation (minor or abuse, self-harm crisis, sexual content, doxxing
  risk). Their text is not released, and the model advice replies to them are blanked (`raw_output: null`,
  `redacted: "excluded_post"`). Their ids and labels stay, so every count in the paper reproduces.

## Reproducing the paper

```bash
git clone https://github.com/mbchavez27/payo-bench && cd payo-bench   # or download the repository ZIP
uv sync --frozen
uv run python reproduce.py      # verify sha256, rerun all analyses, compare with the committed tables
```

The code repository bundles this dataset in `dataset/`, so no download or token is needed.

## Evaluating your model (Task A)

Run your model on the `test` split's `text` (the paper's prompt is `prompts/emotion-recognition_v4.md`), write one line per
post with `post_id`, `emotion` and optionally `cultural_concept`, then:

```bash
uv run python benchmark.py my_predictions.jsonl --name my-model
```

It prints accuracy and macro-F1 with 95% bootstrap CIs, overall and by emotion type (culture-bound, shared,
none) and expression (explicit, implicit), plus concept accuracy, next to Gemma and SEA-LION. It applies the
paper's scoring: the scoring-time merges, and answers outside the label schema or missing count as wrong.
For Task B, rate your model's replies with `codebook/rating-rubric.md`, blind, alongside the community reply.

## Intended use and limits

For research on emotion recognition, culturally grounded empathy and advice quality in Filipino. Not for
training systems that give mental-health advice to real users, and not for profiling individuals. The labels are
the authors' judgments from a codebook, not self-reports. Ratings come from the authors (two raters), not
from the posters or a clinical panel. One subreddit and one time window; Reddit users are not representative of
Filipinos in general.

## License

Gold labels, annotations, model outputs and ratings: CC BY-NC 4.0. The PII-masked post and reply text remains its
Reddit authors' and is not covered by that license. It is included for non-commercial research only, and a post is
removed if its author asks. The code repository is MIT.

## Citation

See `CITATION.cff` in the code repository.
