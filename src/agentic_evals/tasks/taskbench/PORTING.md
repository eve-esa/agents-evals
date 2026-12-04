# TaskBench port

Paper: Shen et al., "TaskBench: Benchmarking Large Language Models for Task Automation", NeurIPS 2024 Datasets and Benchmarks, arXiv:2311.18760.

Code: [microsoft/JARVIS](https://github.com/microsoft/JARVIS) `taskbench/` at `7624cf388b47334ff8a0868e7d862dde18cfda86`. That directory last changed at `342e3b86a4323ae790be7b45627b974d201a5075`. The licence is MIT, copyright Microsoft Corporation; see `LICENSE`.

Data: the Hugging Face dataset `microsoft/Taskbench` (MIT) at `d12764a8fa650f49f50507a02c3e707c71c67621`. Both pins are in `upstream.lock.toml`.

Verbatim copies of `evaluate.py` and `inference.py` are in `tests/fixtures/taskbench/upstream`. The differential tests run them.

## What maps to what

| Upstream | Here |
|---|---|
| `inference.main`: tool list, demos, prompt | `dataset.py`, `prompts.tool_string`, `prompts.build_prompt` |
| `inference.get_response`: parse and reformat | `prompts.parse_reply`, `prompts.reformat_prompt`, `prompts.parse_reformat_reply`, `solver.taskbench_inference` |
| `evaluate.evaluate`, per-sample loop | `metrics.process_sample` (per-sample scorer) |
| `evaluate.evaluate`, after the loop | `metrics.corpus_metrics`, `scorers.taskbench_metrics` |
| `--splits all --n_tools all --mode add` | One metric key per group: overall, `single_`, `chain_`, `dag_`, `tools_<n>_` |

The paper's metrics (Section 4) map to `evaluate.py` keys and to our metric names as follows:

| Paper | `evaluate.py` key | Metric here |
|---|---|---|
| n-F1 | `node_micro_f1_no_matching` | `n_f1` |
| e-F1 | `link_binary_f1` | `e_f1` |
| NED | `edit_distance` | `ned` |
| t-F1 | `argument_task_argname_binary_f1_no_matching` | `t_f1` |
| v-F1 | `argument_task_argname_value_binary_f1_no_matching` | `v_f1` |
| R1, R2, RL | `step_rouge1`, `step_rouge2`, `step_rougeL` | `rouge1`, `rouge2`, `rougeL` |
| BsF | `step_bertscore_f1` | `bertscore_f1` |

Metrics are fractions in [0, 1]. The paper prints them times 100. `samples`, `node_supports` and `step_supports` are upstream's support counts.

## Protocol

The defaults follow the repository README and are the settings deliverable D3.2.1 used:

- `use_demos 2`
- `reformat true`, `reformat_by self`
- resource dependencies on HuggingFace and Multimedia, temporal on DailyLifeAPIs

The `inference.py` payload is temperature 0.2, top_p 0.1, frequency_penalty 0, presence_penalty 1.05 and max_tokens 2000, sent as a single user message.

The demos are the upstream ids, taking the first `use_demos` of them. Two ids are missing from the Hugging Face `data.json`, and upstream skips them:

- 14611002, so 2-shot HuggingFace sends one demo;
- 19003517, so 3-shot Multimedia sends two.

## Modifications

- **Data source.** The data is the Hugging Face copy. The GitHub `data.json` files do not have the fields `evaluate.py` reads.
- **Samples.** Each unique id in `data.json` becomes one sample. This is the set `evaluate.py` scores, since it intersects label and prediction ids: 5,555 Multimedia, 7,457 HuggingFace and 4,318 DailyLifeAPIs. HuggingFace id 32742251 appears twice, and its last row is kept, as upstream's dict keeps it. The request text comes from `data.json`. It matches `user_requests.jsonl` for every scored id.
- **Format failures.** A reply that does not parse after the reformat is a `ContentFormatError` upstream, and that sample never reaches the predictions file. Here the sample is scored NaN, which Inspect counts as unscored, and it is left out of every metric. Errors that `get_response`'s list merge raises are treated the same way.
- **ROUGE.** `datasets.load_metric("rouge")` no longer exists. That metric was `rouge_score` (`use_stemmer=False`) with `BootstrapAggregator`, and upstream took `mid`: the median of 1000 bootstrap means of the per-sample F-measure. That draw was unseeded. Here it uses `numpy.random.default_rng(0)`.
- **BERTScore.** `datasets.load_metric("bertscore")` with `model_type="roberta-large"` becomes `bert_score.score(..., model_type="roberta-large", batch_size=64)`, which keeps the defaults: layer 17, no idf, no baseline rescaling. The result is the mean F1.
- **Edit distance.** `Levenshtein.ratio` (pinned at 0.21.1 upstream) is reimplemented as the normalized Indel similarity. It matched `Levenshtein` 0.27 bit for bit on 20,000 random tool-index sequences.
- **Carried arguments.** When an argument fails to parse, `evaluate.py` reuses the previous `new_argument`. When the failure is the first argument of a sample, that `new_argument` comes from another sample, in the iteration order of a Python `set` of ids. That order changes with the hash seed. On the full data with fixed predictions, upstream's own t-F1 and v-F1 moved by up to about 0.04 points between runs.
  - 33 Multimedia and 19 HuggingFace gold graphs hit this case, because their first argument is an out-of-range or malformed `<node-j>`.
  - The port walks each group in id order. The first sample of a group that needs a carried argument is dropped, as upstream's `NameError` drops it.
  - With upstream forced to the same order, every metric in every group equals `evaluate.py` on all three full domains. That held for gold and for perturbed predictions.
- **Upstream crashes.** Two inputs abort `evaluate.py`, and the port returns NaN for them:
  - An empty flattened list, for example e-F1 on the single split, which has no links. scikit-learn rejects it.
  - A malformed temporal link. The port drops that sample.
- **Epochs.** The metrics are corpus-level and read each sample's score metadata. Run one epoch.

## Checks

These tests run offline:

- `tests/test_taskbench_upstream.py` runs the released `evaluate.main` on the fixture subset with synthetic predictions. The predictions hit every rewriting branch. The test also runs `inference.main` with the HTTP call replaced, and `get_response` against a fake `aiohttp`. It asserts identical metrics, step texts, prompts, generation parameters and parse results.
- The same comparison was run once on the full Hugging Face data and matched exactly in every group of all three domains.

No per-model predictions are published, so the paper's tables cannot be reproduced without running models.
