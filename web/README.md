# Payo Benchmark: pipeline demo site

A single static page that walks through the benchmark pipeline: collection, PII masking, prescreen and sampling, annotation, Task A, Task B, human ratings and analysis. Every number comes from committed result files. The example post and replies are invented and labelled that way, so no real Reddit text or post ids appear on the site.

## View

```sh
python -m http.server -d web 8000   # then open http://localhost:8000
```

The page loads JSON with `fetch`, so it must be served over HTTP. Opening `index.html` directly from disk will not work.

## Regenerate the data

```sh
uv run python web/build_data.py
```

This reads the committed CSVs in `01-preprocessing/silver/`, `03-evaluation/results/` and `02-llm/gold/` (label schema, prompts, author ratings). It keeps only whitelisted numeric and label columns and never reads `notes`, then writes `web/data.json` and copies four paper figures into `web/figures/`.

| File | What it is |
| --- | --- |
| `index.html`, `style.css`, `app.js` | The page (no build step, no dependencies) |
| `data.json` | Generated snapshot of the results |
| `example.json` | Hand-written example post that follows the pipeline (illustrative) |
| `figures/` | Copies of `03-evaluation/figures/paper/*.png` |

The rating means on the page are raw averages over both raters. The paper reports linear mixed-model estimates.
