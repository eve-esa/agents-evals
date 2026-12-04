# Changes from the original benchmarks

This repository runs public benchmarks, so its scores should match each benchmark's published protocol. Where that protocol has a known bug, we fix it here and say so. Each section below lists what differs from the pinned upstream revision, and why. The revisions are in `src/agentic_evals/upstream.lock.toml`.

How a tool port differs file by file (library swaps, paths, licences) is in each task's `PORTING.md`. This page covers what changes a score.

## Earth-Bench

Upstream: [opendatalab/Earth-Agent](https://github.com/opendatalab/Earth-Agent) at `ca1dfae`. Paper: Feng et al., ICLR 2026, [arXiv:2509.23141](https://arxiv.org/abs/2509.23141), Appendix B.2. The metric functions reproduce all 26 published score files (`tests/test_earth_bench_metrics.py`).

- **Packed gold trajectory ([issue 13](https://github.com/opendatalab/Earth-Agent/issues/13)).** In 53 of the 99 Spectrum tasks, a gold step passes a list of files to a tool parameter typed `str`. The published tools reject that list, so a correct agent needs one call per file where the gold shows one call. Efficiency is then 2–3× too high for every model that uses tools, and TEM and parameter accuracy are capped below 1. We split those gold steps into one call per file before scoring (`metrics.expand_scalar_gold`). The agent's own trace is not changed. 8 steps whose lists differ in length stay as published. Products and RGB have no packed steps.
- **GPT-4o answer polishing ([issue 14](https://github.com/opendatalab/Earth-Agent/issues/14)).** Upstream rewrites each reply with GPT-4o (`process/polish_answer.py`) before extracting the letter. Across the published runs this adds a choice letter to 10.4% of replies that contained none. We extract the letter from the agent's own reply, with upstream's extraction rule.
- **Missing gold for question 43 ([issue 11](https://github.com/opendatalab/Earth-Agent/issues/11)).** The gold file has no entry for question 43, and question 164 has a null answer. Their trajectory metrics are left unscored (NaN, out of the means), and accuracy uses the answer in `question.json`. Upstream never scores question 43 and always marks question 164 wrong.
- **Two answer keys.** `question.json` and the gold file disagree on 28 tasks. The target is the gold file, as in upstream's evaluator. `accuracy_other_key` reports accuracy against `question.json`, so the disagreement stays visible.
- **Runs that hit the recursion limit.** Upstream logs such a run with no tool calls, so every trajectory metric is 0 and the answer is an error. We keep the calls made before the limit and score them.
- **Prompts.** Prompts are rebuilt from the pinned `question.json`. For 16 tasks the published runs used a `benchmark/supported_data/` path that no longer exists, and 12 of those had their question text revised afterwards. Published scores on those tasks are not comparable with ours.
- **Tools.** GDAL is replaced with rasterio, so scores are for this port and the library versions in the `earth-bench` extra.

The task argument `upstream_compat: true` scores against the published gold, with upstream's TEM quirk on an empty gold trajectory. Use it only to reproduce the published trajectory scores. It does not add the GPT-4o polish step.

## GeoBenchX

Upstream: [Solirinai/GeoBenchX](https://github.com/Solirinai/GeoBenchX) at `0edf610`. Paper: Krechetova & Kochedykov, SIGSPATIAL 2025, [arXiv:2503.18129](https://arxiv.org/abs/2503.18129), Section 5.

- **Length difference follows the code.** The paper describes `length_diff` relative to the candidate's length. Upstream's `generate_eval_stats` divides by the mean reference length, and the paper's tables were computed with that code. We follow the code.
- **Step metrics are an addition.** `geobenchx_steps` reports TAO, TIO, TEM and parameter accuracy with Earth-Bench's formulas, taking the best match over a task's reference solutions. These numbers are not part of the GeoBenchX protocol and never enter the official score.
- **Judges are kept separate.** The official score is the share of no match, partial and match, one row per judge. The panel number is the unweighted mean of the judges' shares (Section 5.2), with no majority vote. The paper's judges include retired checkpoints. We do not substitute another model for a retired one; record the judge with every result.
- **Tool names.** Some hosts return `reject_task` with trailing whitespace and then reject the next request with HTTP 400. The agent strips that whitespace before the call.
- **Tools.** GDAL is imported only by `generate_contours_display`. The other 23 tools run without it.

## EO-Gym

Upstream: [paperuploadacount/EO-Gym](https://huggingface.co/datasets/paperuploadacount/EO-Gym) at `d168c28`. Paper: [arXiv:2605.01250](https://arxiv.org/abs/2605.01250), Section 5 and Appendix D. The metric functions are checked against upstream's `agent_passk.py` (`tests/test_eo_gym_metrics.py`).

- **Pass@k follows the code; the paper's estimator is also reported.** The released code judges trajectories in order and stops at the first correct one, so Pass@k is 1 when that trajectory is among the first k. The paper describes the unbiased estimator of Chen et al. (2021). We report the code's value as Pass@k and the estimator as `unbiased_pass@k`.
- **Image references.** The prompt gives images as the dataset's relative `EO_GYM_DATA/...` paths, as upstream's driver does for vLLM runs. Upstream's OpenAI default is base64 data URLs, which would paste every image into the text a second time.
- **Text-only models.** EO-Gym puts imagery in the prompt. With the task argument `vision: false` no agent runs, and every task is recorded as not applicable instead of scored as wrong.
- **Tool mode.** The released code only has verified tools (perception backed by ground truth). `tool_mode="unverified"` is rejected rather than silently run as verified.
- **Server.** The copied server runs on CPU, preloads no models, and reads imagery from `data/eo_gym`. Scores are for this copy and the library versions in `server/pyproject.toml`.

## ComplexFuncBench

Upstream: [zai-org/ComplexFuncBench](https://github.com/zai-org/ComplexFuncBench) at `c37b284`. Paper: Zhong et al., 2025, [arXiv:2501.10132](https://arxiv.org/abs/2501.10132), Section 3 and Appendix B.1. The loop and comparer are checked against the released classes, run with their imports stubbed (`tests/test_complexfuncbench_upstream.py`).

- **The benchmark's loop is the agent.** The model is driven by the port of `GPTRunner.run`, not by the LangGraph agent, because the benchmark answers each matched call with the annotated API response. That loop is the protocol.
- **Upstream quirks are kept.** The golden list is mutated in place, and the other counting quirks listed in `PORTING.md` are kept, because they change the counts.
- **Response-based match is off by default.** Upstream calls RapidAPI to compare live replies. Without a key every call fails and that match never succeeds, so the call falls through to the LLM judge. Off is what a keyless upstream run measures. `response_match: true` with `RAPID_API_KEY` set turns it on, and the mode is recorded in the task metadata.
- **Success rate is over the scored samples.** Upstream's `basic_metric` divides by fixed totals (150, 400 and 1,000). We divide by the samples that were scored, which gives the same result on a complete run. A model API failure errors the sample instead of scoring it; rerun it with `inspect eval-retry`, as upstream reruns missing ids.
- **Safety cap.** `max_model_calls` (30 in the configs, against at most 5 gold call steps) stops a model that repeats a malformed call forever. Upstream has no cap. A capped sample fails with `error_type` `max_model_calls`.
- **Tool schemas.** The configs set `strict_tools: false`. Inspect's `openai-api` provider otherwise sends `strict: true`, which upstream never sent and which makes every optional parameter required.
- Rates are fractions in [0, 1]. Table 2 prints percentages.

## TaskBench

Upstream: [microsoft/JARVIS](https://github.com/microsoft/JARVIS) `taskbench/` at `7624cf3`. Paper: Shen et al., NeurIPS 2024 Datasets and Benchmarks, [arXiv:2311.18760](https://arxiv.org/abs/2311.18760), Section 4. The released `evaluate.py` and `inference.py` run in the differential tests (`tests/test_taskbench_upstream.py`), and their metric file must equal ours.

- **Data from Hugging Face.** The samples come from the `microsoft/Taskbench` dataset at a pinned revision, not from the repo's data folders.
- **Format failures are excluded.** A reply that is still not JSON after the reformat retry never reaches upstream's predictions file. We score it NaN, so it is left out of every metric and still counted in the log.
- **Carried arguments in id order.** When an argument fails to parse, `evaluate.py` reuses the previous one, taken in the iteration order of a Python `set`. That order changes with the hash seed, and upstream's own t-F1 and v-F1 moved by up to about 0.04 points between runs. We walk each group in id order. With upstream forced to that order, every metric equals `evaluate.py` on all three domains.
- **ROUGE bootstrap is seeded.** `datasets.load_metric("rouge")` no longer exists. We reimplement it (`rouge_score`, median of 1,000 bootstrap means), seeded with `default_rng(0)`; upstream's draw was unseeded.
- **Missing demos.** Two demo ids that upstream lists are not in `data.json` (HuggingFace `14611002`, Multimedia `19003517`). They are skipped, as upstream: 2 demos on HuggingFace gives one.
- **Upstream crashes.** Two inputs abort `evaluate.py`: an empty flattened list (e-F1 on the single split, which has no links) and a malformed temporal link. We report NaN for the first and drop the sample for the second.
- **One epoch.** The metrics are computed over the run from each sample's score metadata. Run one epoch.
- **W&B summary.** The F1s are micro-averaged over the run, so the W&B summary copies the eval's metric results (`corpus_metrics`) instead of averaging per-sample values.

## GeoNatureAgent

Upstream: [gabrielireland/GeoNatureAgent_Benchmark](https://github.com/gabrielireland/GeoNatureAgent_Benchmark) at `88daf4d` (tools copied from `6576859`, the last commit before the v7 changes). Data: Zenodo record `22287704` (v1.3.0, camera-ready). Paper: Diaz-Ireland et al., SIGSPATIAL 2026, [doi:10.1145/3841645.3844198](https://doi.org/10.1145/3841645.3844198), [arXiv:2606.12821](https://arxiv.org/abs/2606.12821). The scorer reproduces the published per-case results and leaderboard (`tests/test_geonatureagent_published.py`).

- **The benchmark's loop is the agent.** The upstream agent loop (v3 prompt, at most 10 tool rounds) and its LiteLLM message handling are ported as the solver.
- **max_tokens follows the paper.** We use the paper's 4,096 (Section 4.1). Upstream's `agent.py` sent 2,048, so the published runs were capped lower; a run with `max_tokens: 2048` reproduces their setting.
- **Two case definitions.** The released `benchmark_v5.json` differs from the definitions the published runs were scored with in 11 cases. `geonatureagent_v5` scores against the released file and is the headline. `geonatureagent_paper_runs` scores against the run-time definitions and is reported separately.
- **Capability excludes cost.** Pass is strict over every check except `max_cost_usd` (upstream `compile_final_results.py`). `passed_with_cost_gate` keeps the gated value. Cost uses upstream's pricing table and is reported, not gated.
- **One layer disabled.** All 73 published `list_layers` results list two layers, because the deployment's catalog did not register `bigearthnet_lulc`. We disable it to reproduce those outputs. `analyze_area` still serves that indicator, so analysis is unchanged.
- **Errors and timeouts.** As upstream, a case that times out (300 s) or raises is recorded with no answer and scored, normally as a failure. Upstream ran cases one at a time; with `max_samples` above 1 the timeout also covers waiting on concurrent cases.
- **Charts.** Charts are written to a local `file://` path instead of Google Cloud Storage.
- **Seeds.** Each epoch runs one seed (42, 1337, 2024 by default), and accuracy is the mean ± std over seeds. The W&B summary copies those results (`corpus_metrics`), not per-sample means.
