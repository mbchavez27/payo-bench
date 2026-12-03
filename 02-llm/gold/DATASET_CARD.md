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
  re-identify any author or person mentioned, not to redistribute the post text outside this gated repository,
  and to delete your copy if a post's author asks for removal.
extra_gated_fields:
  Name: text
  Affiliation: text
  Intended use: text
  I agree to the terms above: checkbox
configs:
  - config_name: posts
    data_files: posts.parquet
---

# Payo Benchmark

Filipino (Tagalog / Taglish) advice-seeking posts from r/adviceph, with author-annotated gold emotion labels and
culture-bound concepts, outputs from Gemma 3 4B and SEA-LION v4 4B on two tasks (emotion recognition; empathic
advice generation without and with the gold emotion), and blind author ratings of those replies against the top
community reply.

Code, codebooks, prompts and the analysis plan: <https://github.com/mbchavez27/payo-bench>. Every table and figure in
the paper is regenerated from this dataset with one command (see "Reproducing the paper").

## Contents

| Path | What |
| --- | --- |
| `posts.parquet` | the 214 kept benchmark posts: sample design columns (`arm`, `domain_guess`, `stratum`, `post_length_words`), the PII-masked post (`problem_goal`, `context`, `previous_attempts`, `flair`, `created_at`) and its top-voted community reply (`reply_comment_id`, `reply_body`, `reply_score`) |
| `gold/sample_posts.csv` | the 236-post stratified sample (ids and strata) |
| `gold/emotion-recognition/` | label schema, keyword pre-screen, annotation assignment, every annotator's labels, adjudication decisions, gold labels (`annotations_adjudicated.csv`), scoring-time merge map, and both models' predictions (`predictions_<model>.jsonl`) |
| `gold/advice-generation/` | replies without the emotion (`replies_<model>_p0.jsonl`), with the gold emotion (`replies_<model>_oracle.jsonl`), and the full P-Oracle grid (`oracle_grid/`: every candidate post × every emotion × concept) |
| `gold/variance/` | sampled-decoding reruns (30 posts × 3 seeds) |
| `gold/author-ratings/` | rated posts, rating assignment, blinding keys, rubric ratings and best-fit choices |
| `gold/chat_templates/`, `gold/run_record.json`, `gold/MANIFEST.json` | exact chat templates, model revisions, decoding settings and engine versions of the model run |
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
git clone https://github.com/mbchavez27/payo-bench && cd payo-bench
uv sync --frozen
cp .env.example .env            # HF_TOKEN=... (after accepting the terms above)
uv run python reproduce.py      # download, verify sha256, rerun all analyses, compare with the committed tables
```

## Intended use and limits

For research on emotion recognition, culturally grounded empathy and advice quality in Filipino. Not for
training systems that give mental-health advice to real users, and not for profiling individuals. The labels are
the authors' judgments from a codebook, not self-reports. Ratings come from the authors (two raters), not
from the posters or a clinical panel. One subreddit and one time window; Reddit users are not representative of
Filipinos in general.

## License

Annotations, ratings and model outputs: CC BY-NC 4.0. Post and reply text remain the work of their Reddit authors
and are shared under Reddit's terms for non-commercial research. The code repository is MIT.

## Citation

See `CITATION.cff` in the code repository.
