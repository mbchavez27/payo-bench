# Publication plan: Payo Benchmark as a resource for Filipino empathic computing and NLP

Status: **plan, nothing published yet.** The tooling is built and tested. Uploading waits for the advisor's review
and the open decisions below. The repository itself is already public on GitHub.

## What we contribute

| Contribution | What it is | Where it goes | License (proposed) |
| --- | --- | --- | --- |
| **Codebook** | Filipino emotion annotation codebook (culture-bound and shared emotions, cultural concepts, expression, domain, need type; sources verified), the empathic-advice rating rubric, and the advice-strategy codebook | GitHub (`02-llm/codebook/`) and inside the dataset (`codebook/`) | CC BY 4.0 (open reuse), to decide |
| **Dataset** | 214 PII-masked r/adviceph posts with their top community reply; gold labels with every annotator's raw labels and the adjudication; 300 blind-rated replies | Hugging Face, gated dataset | CC BY-NC 4.0, research only |
| **Benchmark** | Task A (emotion recognition, scored automatically) and Task B (advice, rated by people), two baselines (Gemma 3 4B, SEA-LION v4 4B) with every prompt and output, a scorer (`benchmark.py`), and the full analysis | GitHub (code, MIT) and Hugging Face (data) | MIT (code) |

## What is ready

| Piece | Command or file | Checked |
| --- | --- | --- |
| Release folder (data + codebook + prompts + card + sha256 manifest) | `uv run python 03-evaluation/workflow.py release` | Builds; no text from the 22 excluded posts anywhere in it |
| Paper reproduction from the release | `uv run python reproduce.py` | All 42 tables match the committed results |
| Scoring a new model on Task A | `uv run python benchmark.py preds.jsonl --name my-model` | Gemma's own predictions reproduce Gemma's published scores exactly |
| Dataset card | [`02-llm/gold/DATASET_CARD.md`](02-llm/gold/DATASET_CARD.md) | Gating terms, contents, collection, PII, exclusions, intended use, limits |
| Datasheet | [`02-llm/gold/README.md`](02-llm/gold/README.md) | Filled |
| Anonymous copy for double-blind review | `uv run python anonymize_for_review.py` | No names left; reproduces |

## Steps, in order

1. **Advisor review** of this plan, the dataset card and the open decisions below.
2. **Ethics check.** Confirm that the ethics approval (or exemption) covers releasing PII-masked Reddit text, and
   check the card's wording on Reddit's terms against Reddit's current Data API / user agreement.
3. **Paper anonymity.** If the target venue is double-blind, publish the dataset after the decision (or as the
   venue allows), and use the anonymous copy for review.
4. **Author list.** Full names in paper order in `CITATION.cff` (and the card's citation, which points to it).
5. **Hugging Face.** Log in (`uv run hf auth login`), create the dataset `mbchavez27/payo-bench` as gated, rebuild
   (`workflow.py release --force`) and upload with the command `release` prints. Then run `uv run python reproduce.py`
   on a clean clone to check the download.
6. **GitHub release and DOI** (optional). Turn on the repository at zenodo.org (GitHub integration), tag `v1.0`,
   and publish a GitHub release. Zenodo mints the DOI. Add the DOI to `CITATION.cff`, the card and the paper.
7. **Announce.** Put the dataset link and DOI in the paper's data availability statement.

## Open decisions (for the advisor)

- **Codebook license:** CC BY 4.0 for the codebook and rubric, so other Filipino NLP work can reuse them, while
  the data stays CC BY-NC? Right now the release puts everything under CC BY-NC.
- **Gating:** keep the gated access with terms (recommended for real people's posts), or make it open?
- **Annotator names:** the codebook's `source-verification.md` and the annotator ids in the label files name the
  team by first name. Keep them (credit) or pseudonymize them (privacy)? `anonymize_for_review.py` can produce
  either.
- **Authorship:** do the annotators who are not paper authors get acknowledgment, dataset authorship, or both?
- **Venue and timing:** which venue, and whether it is double-blind (decides step 3).
