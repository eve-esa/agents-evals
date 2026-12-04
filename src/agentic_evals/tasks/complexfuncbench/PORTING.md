# ComplexFuncBench

Source: [zai-org/ComplexFuncBench](https://github.com/zai-org/ComplexFuncBench) at `c37b284e2f2e03ee456115b7c4b7e537f534be37`. Paper: Zhong et al., *ComplexFuncBench: Exploring Multi-Step and Constrained Function Calling under Long-Context Scenario*, arXiv:2501.10132. Test set: Hugging Face dataset [zai-org/ComplexFuncBench](https://huggingface.co/datasets/zai-org/ComplexFuncBench) at `5dc7739343f8c87aee465931ba66db13a0fb5dd4` (Apache-2.0), file `ComplexFuncBench.jsonl`. Both pins are in `upstream.lock.toml`.

## Permission

The GitHub repository has no `LICENSE` file. Nothing from it is committed here. `setup.py` clones the pinned revision into `data/complexfuncbench/upstream` (gitignored). At run time `upstream.py` reads these files from that clone:

- the judge prompts in `prompts/compare.py` and `prompts/response.py`, parsed with `ast`;
- `utils/exact_match_values.json`;
- `utils/tool_info.json`.

The task refuses to build unless the clone is at the pinned revision.

`tests/fixtures/complexfuncbench/sample.jsonl` holds three rows of the Apache-2.0 test set: `Attraction-27`, `Cross-179` and `Cross-196`.

## What was reimplemented, not copied

- `compare.py` reimplements `CompareFCBase` and `CompareFC`: `format_check`, `add_free_function`, `rule_based`, `value_checker`, `remove_called_fc`, `get_error_message`, `mapping_call`, `compare_single_call` and `compare_turn_prediction`.
- `runner.py` reimplements the golden bookkeeping of `ModelRunner`: `init_golden`, `update_current_golden`, `return_result`, `process_matches`, `only_free_function` and `get_success_turn`.
- `solver.py` reimplements the `GPTRunner.run` loop.
- `judges.py` reimplements `decode_json`, `CompareFCBase.llm_based` and `FunctionCallGPT` (`runner/response_runner.py`).
- `rapidapi.py` reimplements `RapidAPICall._call` and `response_based`.
- `metrics.py` reimplements `print_results.basic_metric`.

`tests/test_complexfuncbench_upstream.py` execs the released classes with their imports stubbed. It drives both loops with the same scripted turns: 14 scripts per row on 120 rows of the full set, or on the three fixture rows when the set is absent. The test checks that the two sides agree on the message, the success turn, the correct-call count and the whole generated conversation. It also checks `summarize` against `basic_metric` on a synthetic 1,000-row result file.

The upstream quirks below are kept, because they change the counts:

- **Golden list mutated in place.** The comparer receives the runner's golden list. `mapping_call` sorts its argument keys, and `remove_called_fc` pops from it.
- **Remove while iterating.** The drop loop in `return_result` removes items while it iterates over the list. When two optional lookups are left at the end, one of them survives, so the sample is `stop_early`. Skipping a step of two `Taxi_Search_Location` calls fails for this reason.
- **Stale errors fail the sample.** The last compared turn can leave a list of errors behind, for example when one of two parallel calls missed. That list fails the sample even when the next reply is a final answer and the golden trajectory is complete.
- **Repeated free functions count as correct.** A free function that is called again matches itself again, and each time it adds to the correct-call count.
- **An empty golden list counts as all free.** When the list empties, the next step is appended at once.

## Protocol differences

- **The loop is the agent.** This is not a LangGraph agent: the benchmark answers each matched call with the annotated API response, so the loop has to own the conversation. The user approved this exception to `AGENTS.md`.
- **Assistant text next to tool calls is dropped from the history.** Upstream sends `content: None` on those turns. Reasoning blocks are kept.
- **Empty replies.** A reply with no tool calls and no text is a final answer of `""`, which the response judges score -2. Upstream's `None` content is `unknown_error`, and the sample is dropped.
- **Errors and denominators.** A model API failure errors the Inspect sample, and that sample is not scored. Upstream drops the sample on API errors and reruns the missing ids. Use `inspect eval-retry`. `basic_metric` divides by the fixed counts 150, 400 and 1000. Here the denominator is the scored samples, which gives the same result on a complete run.
- **Tool schemas.** Inspect's `ToolParams` adds `additionalProperties: false` to each function schema. Inspect's `openai-api` provider also sends `strict: true` by default, which upstream never sent and which would make every optional parameter required. Both configs set `strict_tools: false`. Keep that in any new config.
- **`max_model_calls`.** This cap is optional and is not in upstream, which has no cap. A model that repeats a malformed call forever would loop. The configs set 30, against at most 5 golden call steps. A capped sample fails with `error_type` `max_model_calls`.
- **Missing `is_equal`.** A judge reply that parses but has no `is_equal` counts as not equal. Upstream raises `KeyError` there.
- **Response match.** Off by default (`response_match=false`). Upstream needs `RAPID_API_KEY`. Without the key every request fails, so the match never succeeds, and off is what a keyless run measures. With `response_match=true` the key is required, and parameters are encoded as `requests` encodes them. The mode is in the task metadata.
- **Judges** are the `compare` role (`gpt-4o-2024-05-13` in the paper) and the `grader` role (`gpt-4o-2024-08-06`), both at temperature 0. Inspect's own retries replace upstream's 10 retries on exceptions. The 10 attempts for a parseable 0–2 response score are kept.
- **Embedder.** `FlagModel('BAAI/bge-large-en-v1.5', use_fp16=True).encode(...)`, as upstream builds it, from whichever FlagEmbedding version is installed. Upstream pins no version.
- **Logged rates are fractions in `[0, 1]`.** Table 2 prints percentages. Completeness and correctness are on the 0–2 scale.
- **Sections 4.3.1 and 4.3.2 are not metrics.** The per-sample score metadata keeps the final message, its `error_type` values, the success turn and the predicted and golden call turns. The paper does not give the counting rule behind Figure 4's error shares.

Benchmark notes stay in this file.
