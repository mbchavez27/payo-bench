# Gold layer — datasheet

Frozen, task-ready benchmark artifacts. Results in the paper are computed from these files. Any change bumps the version and updates `MANIFEST.json`.

| Path | Contents | Written by |
| --- | --- | --- |
| `sample_posts.csv` | the stratified sample: post id, arm, domain guess, stratum, post length | `workflow.py sample` |
| `emotion-recognition/label-schema.json` | label ids and definitions (the single source) | hand-edited, versioned |
| `emotion-recognition/prescreen.csv` | the screener's labels for the pre-screen pool | `sample` |
| `emotion-recognition/annotation_assignment.csv` | who labels which post (slot 2 = hidden overlap) | `sample` |
| `emotion-recognition/annotations_raw.csv` | every annotator's labels | `adjudication-sheet` |
| `emotion-recognition/adjudication.csv` | the adjudicator's decisions | `finalize-labels` |
| `emotion-recognition/annotations_adjudicated.csv` | gold labels (+ `emotion_final`, `emotion_type`); the P-Oracle input | `finalize-labels` |
| `emotion-recognition/merges.json` | the scoring-time merge map | `finalize-labels` |
| `emotion-recognition/predictions_<model>.jsonl` | Task A outputs | `run.py` (gitignored) |
| `advice-generation/replies_<model>_{p0,oracle}.jsonl` | Task B outputs | `run.py` (gitignored) |
| `author-ratings/rated_posts.csv`, `rating_assignment.csv` | the 60 rated posts and who rates them | `rating-sheets` |
| `author-ratings/items_key.csv`, `bestfit_key.csv` | the blinding keys (raters don't open them) | `rating-sheets` |
| `author-ratings/ratings.csv`, `bestfit.csv` | rubric scores, strategy codes, best-fit choices | `collect-ratings` |
| `public/model_outputs.csv.gz`, `variance_outputs.csv.gz` | every model record without its text (labels, counts, run metadata), so a fresh clone reruns the analysis without the gitignored JSONL | `export-public` |

## Datasheet

The public release and its card are built from this folder by `workflow.py release`; the card is
[`DATASET_CARD.md`](DATASET_CARD.md) (it becomes the release's `README.md`).

- **Version:** v1.0 (`[release] version` in `03-evaluation/config.toml`)
- **Composition:** 236 sampled posts, 214 kept after annotation (22 excluded); recognition and P0 advice for all
  236 posts × 2 models; P-Oracle advice for 63 kept rated-set candidates × 2 models (selected by gold label from a grid of
  6,816 replies per model); variance runs of 30 posts × 3 seeds; 60 rated posts, 300 rated replies, 375
  ratings (25% double-rated), 75 best-fit choices
- **Label schema:** see `emotion-recognition/label-schema.json`
- **Provenance:** every row keeps its Reddit `id` / `comment_id` back to bronze
- **PII:** no author information; emails, URLs, phone numbers, handles and reviewed person names are replaced with placeholders (`[EMAIL]`, `[URL]`, `[PHONE]`, `[HANDLE]`, `u/[USER]`, `[NAME]`). The release has no text for excluded posts, and their advice replies are blanked
- **Intended use:** non-commercial research on Filipino emotion recognition and culturally grounded advice; not for deployed mental-health advice or for profiling people
- **License:** CC BY-NC 4.0 (gated); the code is MIT
