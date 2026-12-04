# GeoNatureAgent Benchmark v5: porting notes

Paper: Diaz-Ireland et al., *GeoNatureAgent Benchmark*, SIGSPATIAL '26,
arXiv:2606.12821.

Code: github.com/gabrielireland/GeoNatureAgent_Benchmark (Apache-2.0; see `LICENSE`).

Data: Zenodo concept DOI 10.5281/zenodo.20450995 (CC-BY-4.0).

## Revisions

- `upstream.lock.toml` pins `88daf4d` for the repo and Zenodo record `22287704`
  (v1.3.0, aligned with the camera-ready) for the data. The files setup
  downloads are identical to v1.2.0. Against v1.1.0 only `admin_boundaries.zip`
  changed: its `spain_provinces.geojson` was empty and is now byte-identical
  to `vendor/data/spain_provinces.geojson`. v1.3.0 also adds the v6 expansion
  (10 tasks, not ported) and GPT-4o and Gemma-3-27B rows to the leaderboard,
  without per-case results; the test fixtures keep the seven-model tables.
- Zenodo software record v1.2.0 is cut from `1324db9`, the parent of
  `6576859`. The commit between them changes only citation metadata and the
  paper sources, so the copied code is the camera-ready code.
- The code is copied from `6576859ac424ff4bfe4b0588313f40becec4f76e`, the
  parent of `acdeb61`. `acdeb61` is the post-publication v7 change. It altered:
  - `exec_list_layers`, `exec_get_legend` and `exec_get_layer_bounds`;
  - the `reject_task` description in `tools.json`.

  `6576859` and `88daf4d` differ only in those v7 files and in v7-only files
  (`prompts/v4.md`, `benchmark_v7.json`, `mcp_server.py`, `config.py`).
- The published runs (12–14 May 2026) ran on the authors' Cloud Run
  deployment. The open-source API is that system rebuilt for self-hosting, and
  the commits after the runs that touch the files copied here are
  reproduction fixes:
  - `3de8d1b`: local chart files instead of GCS;
  - `2d6abb9`: restores `spain_provinces.geojson`, which was committed empty;
  - `a4e38c7`: bundles the erosion parquet;
  - `be8d11a`: fixes the prompt default.

## Copied files

`vendor/` holds upstream `api/`, with the same layout:

| Upstream | Here | Change |
|---|---|---|
| `api/agent/tools/{__init__,executors,models}.py`, `tools.json` | `vendor/agent/tools/` | Absolute imports made relative. The parquet path reads `GEONATUREAGENT_DATA`. A `ruff: noqa` header was added. |
| `api/agent/{provinces,security,charts}.py`, `province_rankings.json`, `data/*.json`, `prompts/v3.md` | `vendor/agent/` | Imports made relative. `charts.py` has a `ruff: noqa` header. |
| `api/admin_manager.py` | `vendor/admin_manager.py` | The admin index, CCAA and municipalities are read from `GEONATUREAGENT_DATA`. Provinces are read from `vendor/data/`. |
| `api/cache_manager.py` | `vendor/cache_manager.py` | `ruff: noqa` header only. `solver.ToolRuntime` passes `local_dev_root=GEONATUREAGENT_DATA`. |
| `api/active-layers.json` | `vendor/active-layers.json` | `bigearthnet_lulc` is set to `"enabled": false`. See protocol note 8. |
| `api/symbology/*`, `api/services/*` | `vendor/symbology/`, `vendor/services/` | None. |
| `api/data/{spain_provinces.geojson,portugal_districts.json,bigearthnet_portugal_stats.json}` | `vendor/data/` | None. |
| `geoagentbench/cases/benchmark_v5.json` | `data/benchmark_v5.json` | None. Byte-identical to Zenodo `benchmark_v5_tasks.json`. |
| `geoagentbench/scoring.py` | `scoring.py` | Verbatim. Adds `capability_passed` (from `scripts/compile_final_results.py`) and `PRICING` / `compute_cost` (from `geoagentbench/metrics.py`). |

Ported, not copied:

- `api/agent/agent.py` `run_agent` became `solver.run_agent`, with the same
  branches and the same order.
- From `geoagentbench/llm_client.py`, the `LiteLLMClient` message conversion,
  response normalisation and text tool-call parsers are in `solver.py`.
- From `api/agent/session.py`, `_trim_messages` is in `solver.py`.

`event_logger.py`, `mcp_server.py` and the FastAPI app are not used.

`setup.py` downloads into `GEONATUREAGENT_DATA`:
- the two COGs (`cogs/`), MD5 taken from the Zenodo API;
- `admin_boundaries.zip`, unpacked. Its `spain_provinces.geojson` (empty in
  v1.1.0, identical to the vendored copy since v1.2.0) is skipped, because the
  tools read the vendored copy;
- `murcia_zonal_stats.parquet`, from GitHub at the pinned revision, checked by
  SHA-256.

## Validation

All of the following use the fixtures in `tests/fixtures/geonatureagent/`.

1. **Verdicts.** All 1,860 published (model × case × seed) outputs are
   re-scored. Each output comes from `raw_traces.zip` in Zenodo v1.2.0
   (record 20467836), limited to the folders in the paper's `sources.yaml`.
   Every field matches upstream's own verdicts: `passed`, the `checks` list,
   `check_score`, `quality_check_score`, `keyword_coverage`, tool and action
   P/R/F1, `error_category`, rounds and cost utilisation, and cost. The
   `results_per_case.jsonl` columns also match (`passed`,
   `passed_with_cost_gate`, `error_category`). See
   `tests/test_geonatureagent_published.py`.
2. **Aggregates.** `leaderboard.csv` is reproduced to its printed precision
   for all 7 models: accuracy mean ± std, per-seed accuracy, check score,
   keyword coverage, cost per seed, cost per case and tokens per seed.
   `per_category.csv` is reproduced the same way.
3. **Differential tests.** The port is compared with upstream `scoring.py`,
   `compile_final_results.py` and the `llm_client.py` parsers and converter,
   copied unchanged under `fixtures/geonatureagent/upstream/`.
4. **Tools, checked by hand.** This replay is not a committed test.
   - **Method.** The published tool calls are replayed through the vendored
     tools, with the injected AOIs taken from `tools_called`. The data is the
     Zenodo files plus the parquet, and `rf_gully_probability` calls are left
     out to avoid the 537 MB raster.
   - **Exact matches.** `analyze_area` 685/685 (CO₂ and BigEarthNet),
     `compare_areas` 79/79, `analyze_multi_layer` 17/17,
     `lookup_municipality` 219/219, `lookup_province` 786/786,
     `find_top_n` 382/382, `query_erosion_stats` 39/39, `list_layers` 73/73,
     `toggle_layer` 126/126, `get_legend` 20/20, `get_centroids` 7/7,
     `reject_task` 103/103.
   - **Mismatches.** `get_layer_bounds` differs only in the last digit of one
     coordinate. `create_buffer` differs in the last float digits.
     `select_features_by_spatial_relationship` lists one province twice in 2 of
     21 calls with geopandas 1.2.0. Upstream does not pin geopandas.

## Protocol notes and differences

1. **`max_tokens` is the paper's 4096.** The paper (Section 4.1) and the
   experiment YAMLs say 4096, and that is the default here. Upstream,
   `agent.py` calls `llm_client.create_message(..., max_tokens=2048)` and both
   clients forward that value. `config.client_kwargs` carries only
   temperature, top_p, top_k, seed and the Vertex settings. So the published
   runs were capped at 2048; pass `max_tokens: 2048` to reproduce them.
   `max_turns: 10` is likewise unused: `MAX_TOOL_ROUNDS = 10` is hard-coded.
2. **The `max_tokens` continuation is not ported.** `LiteLLMClient` returns
   `tool_use` when the reply has tool calls and `end_turn` otherwise; it never
   returns `max_tokens`. Six of the seven published models used it. The
   solver normalises responses the same way, so a truncated reply with no tool
   call is the final answer. Only Claude, through the native Anthropic client,
   could reach `run_agent`'s continuation branch.
3. **Tool-call arguments.** Upstream calls `json.loads` on every argument
   string, and a failure makes the case an error. Here an Inspect `parse_error`
   makes the case an error with the same record. Inspect's parser is more
   lenient: it recovers a JSON object with stray trailing quotes, and maps
   non-object arguments to the first parameter. Those calls upstream would
   have failed.
4. **Tokens.** Upstream counted `prompt_tokens`. Inspect's `input_tokens`
   excludes cached prompt tokens, so cache read and write tokens are added
   back.
5. **Seeds and epochs.** Epoch *e* is sent `seed = seeds[e-1]`, by default the
   paper's {42, 1337, 2024}. Temperature is 1.0. The reducer keeps each
   epoch's values, so accuracy is reported as the paper does: per-seed mean
   with one sample standard deviation. A provider that ignores `seed` gives
   independent samples. The paper's Claude runs were in the same position,
   with two samples.
6. **Charts.** The published runs uploaded charts to GCS (`gs://` URIs). Since
   `3de8d1b`, upstream's reproduction default (`LOCAL_DEV_MODE=true`) writes
   the PNG locally and returns a `file://` URI. `chart_generated` only checks
   that `chart_urls` is non-empty, so the check is unchanged. Charts go to
   `CHART_OUTPUT_DIR`, or the temp directory if that is unset. `generate_chart`
   holds a process lock, because pyplot is not thread-safe and samples run
   concurrently; upstream ran one case per process.
7. **Case definitions.** The released `benchmark_v5.json` differs from the
   definitions the published runs were scored with in 11 cases:
   - cost budgets (V5_31, 32, 56, 57, 60, 62);
   - the accents in `must_contain` (V5_38, 57, 67, 69, 93);
   - V5_36 adds a numeric check;
   - V5_62 has `max_rounds` 8 instead of 10.

   These definitions were not published as a file. They are read from the
   `checks` of every published row (`dataset.PAPER_RUN_DELTAS`). The agent sees
   the same question and history under both definitions, so each sample is
   scored by two separate scorers: `geonatureagent_v5` (the released file,
   headline) and `geonatureagent_paper_runs`. Re-scoring the published outputs
   with the released file lowers every model's accuracy by 0.7 to 7.0 points;
   Claude Sonnet 4 drops from 60.8 to 53.8.
8. **BigEarthNet in the layer catalog.** All 73 published `list_layers`
   results list two layers, and toggling `bigearthnet_lulc` returned "not
   found". The deployment's catalog did not register the JSON layer. Disabling
   it here reproduces those outputs. `analyze_area` serves the indicator from
   the JSON file before any catalog lookup, so analysis is unchanged.
9. **Errors and timeouts.** The runner gave each case 300 s in a subprocess.
   On a timeout or any exception, the case was recorded with `answer` None and
   scored, normally as a failure. The solver does the same with
   `asyncio.timeout` (`case_timeout`). Model errors that persist after
   Inspect's retries are also recorded this way, not dropped. Upstream ran
   cases one at a time; with `max_samples` > 1 the timeout covers concurrent
   cases.
10. **Cost.** Cost uses upstream's pricing table. A model that is not in it,
    which includes every model in our configs, is priced at $3 / $15 per 1M
    input / output tokens, as upstream does. Cost is reported but not gated.
11. **Stored record.** The agent output in the sample store keeps everything
    the scorer reads. Geometries (injected `aoi`, action `geojson`) are
    replaced by their type, and the conversation is in `state.messages`.

## Dependencies

The scorer, dataset and tests need only the base install. Running the tools
needs:
- `rasterio`
- `rio-tiler~=6.7` (pinned upstream; for `get_layer_bounds`)
- `numpy`
- `pandas` and `pyarrow` (for the parquet)
- `matplotlib`
- `shapely`
- `geopandas` (for the GeoBenchX-derived spatial tools)
