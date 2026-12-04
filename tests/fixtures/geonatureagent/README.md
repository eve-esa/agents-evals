# GeoNatureAgent fixtures

Diaz-Ireland et al., *GeoNatureAgent Benchmark*, SIGSPATIAL '26 (arXiv:2606.12821).

## Published results (CC-BY-4.0)

From the GeoNatureAgent Benchmark dataset on Zenodo (concept DOI
10.5281/zenodo.20450995), licensed CC-BY-4.0.

- `published_results.jsonl.gz`: one row for each published (model, case, seed),
  1,860 rows in total. The rows are cut down from the `results.jsonl` files
  inside `raw_traces.zip` in record 20467836 (v1.2.0). Only the seven
  experiment folders that the paper's `sources.yaml` names are used. Claude
  Sonnet 4 keeps seeds 42 and 1337, as `sources.yaml` does. For each row the
  file keeps:
  - the agent output fields the scorer reads (`full_answer`, `tools_used`,
    `actions`, `rounds`, `chart_urls`, `error`, tokens, `cost_usd`);
  - upstream's own verdicts (`passed`, `checks`, the partial-credit scores and
    `error_category`).

  Conversation traces are dropped.
- `results_per_case.jsonl.gz`: `results_per_case.jsonl` from record 20454498,
  gzipped (MD5 of the original file: 4ba7d8da4b5cb0388519b591f45c7bf0).
- `leaderboard.csv` (MD5 054bb512bb8b653a867e7b6de12e2d94) and `per_category.csv`
  (MD5 592e6985e0994bfc836909054c4cf055): from record 20454498, unchanged.

## Upstream code (Apache-2.0)

`upstream/` holds files from github.com/gabrielireland/GeoNatureAgent_Benchmark
at 6576859ac424ff4bfe4b0588313f40becec4f76e, unchanged. They are used only as
the reference in the differential tests.

- `geoagentbench/scoring.py`
- `geoagentbench/llm_client.py`
- `scripts/compile_final_results.py`
