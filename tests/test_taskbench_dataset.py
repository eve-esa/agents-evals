"""TaskBench samples, prompts and parsing, on the offline fixture subset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_evals.tasks.taskbench import dataset, prompts
from agentic_evals.tasks.taskbench.solver import (
    PROTOCOL_CONFIG,
    STORE_KEY,
    taskbench_inference,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "taskbench"


def test_samples_are_unique_ids_with_last_row():
    rows = dataset.read_rows("huggingface", FIXTURE)
    ds = dataset.taskbench_dataset("huggingface", "resource", data_dir=FIXTURE)
    assert len(rows) == len(ds) + 1  # 32742251 appears twice
    by_id = {sample.id: sample for sample in ds}
    last = [row for row in rows if row["id"] == "32742251"][-1]
    assert by_id["32742251"].metadata["label"]["task_nodes"] == last["task_nodes"]


def test_metadata_split_and_tool_count():
    ds = dataset.taskbench_dataset("multimedia", "resource", data_dir=FIXTURE)
    rows = {row["id"]: row for row in dataset.read_rows("multimedia", FIXTURE)}
    for sample in ds:
        row = rows[sample.id]
        assert sample.metadata["type"] == row["type"]
        assert sample.metadata["tool_count"] == len(row["task_nodes"])
        assert sample.metadata["dependency_type"] == "resource"


def test_filters():
    ds = dataset.taskbench_dataset("multimedia", "resource", splits="chain,dag", n_tools=[3, 4], data_dir=FIXTURE)
    assert len(ds) > 0
    assert {sample.metadata["type"] for sample in ds} <= {"chain", "dag"}
    assert {sample.metadata["tool_count"] for sample in ds} <= {3, 4}
    with pytest.raises(ValueError):
        dataset.taskbench_dataset("multimedia", "resource", splits="tree", data_dir=FIXTURE)


def test_dailylifeapis_is_temporal_only():
    assert dataset.default_dependency_type("dailylifeapis") == "temporal"
    with pytest.raises(ValueError):
        dataset.check_dependency_type("dailylifeapis", "resource")


def test_demos_follow_upstream_ids():
    hf = dataset.demos(dataset.read_rows("huggingface", FIXTURE), "huggingface", "resource", 2)
    # 14611002 is not in data.json, so 2-shot HuggingFace has one demo.
    assert len(hf) == 1
    assert set(hf[0]["result"]) == {"task_steps", "task_nodes"}
    mm = dataset.demos(dataset.read_rows("multimedia", FIXTURE), "multimedia", "resource", 2)
    assert len(mm) == 2
    daily = dataset.demos(dataset.read_rows("dailylifeapis", FIXTURE), "dailylifeapis", "temporal", 2)
    assert len(daily) == 2
    assert set(daily[0]["result"]) == {"task_steps", "task_nodes", "task_links"}
    assert dataset.demos([], "multimedia", "resource", 0) == []


def test_prompt_shape():
    ds = dataset.taskbench_dataset("multimedia", "resource", data_dir=FIXTURE)
    prompt = ds[0].input
    assert isinstance(prompt, str)
    assert prompt.startswith("# TASK LIST #:\n{")
    assert prompt.count("# EXAMPLE #:") == 2
    assert prompt.endswith("now please generate your result in a strict JSON format:\n# RESULT #:")


def test_temporal_tool_list_keeps_parameter_names_only():
    tools = dataset.load_tool_desc("dailylifeapis", FIXTURE)["nodes"]
    block = prompts.tool_string(tools, "temporal")
    first = json.loads(block.splitlines()[1])
    assert first["parameters"] == [parameter["name"] for parameter in tools[0]["parameters"]]
    assert list(first) == list(tools[0])


def test_parse_reply_cleaning():
    reply = 'Sure.\n# RESULT #: {"task_steps": ["a\\_b"],\n "task_nodes": []}'
    assert prompts.parse_reply(reply) == {"task_steps": ["a_b"], "task_nodes": []}
    with pytest.raises(json.JSONDecodeError):
        prompts.parse_reply("no json here")


def test_reformat_prompt_and_parse():
    text = prompts.reformat_prompt('{"task_steps": [\n', "resource")
    assert text.endswith('# RESULT #:{"task_steps": [\n# STRICT JSON FORMAT #:')
    assert prompts.parse_reformat_reply('# STRICT JSON FORMAT #: {"a": 1}') == {"a": 1}


class _Output:
    def __init__(self, completion: str):
        self.completion = completion


class _State:
    def __init__(self):
        self.output = _Output("")
        self.store = _Store()


class _Store(dict):
    def set(self, key, value):
        self[key] = value


class _Model:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []

    async def generate(self, messages, config=None):
        del config
        self.prompts.append(messages[0].content)
        return _Output(self.reply)


def _run_solver(first: str, second: str | None, monkeypatch, reformat: bool = True) -> tuple[dict, _Model]:
    import asyncio

    from agentic_evals.tasks.taskbench import solver as solver_module

    model = _Model(second or "")
    monkeypatch.setattr(solver_module, "get_model", lambda *args, **kwargs: model)

    async def generate(state, tool_calls="loop", **kwargs):
        assert tool_calls == "none"
        state.output = _Output(first)
        return state

    solve = taskbench_inference(dependency_type="resource", reformat=reformat)
    state = asyncio.run(solve(_State(), generate))
    return state.store[STORE_KEY], model


def test_solver_parses_first_reply(monkeypatch):
    record, model = _run_solver('# RESULT #: {"task_steps": [], "task_nodes": []}', None, monkeypatch)
    assert record["result"] == {"task_steps": [], "task_nodes": []}
    assert not record["reformatted"] and not record["format_failure"]
    assert model.prompts == []


def test_solver_reformats_then_flags_failure(monkeypatch):
    record, model = _run_solver("not json", '{"task_steps": [], "task_nodes": []}', monkeypatch)
    assert record["reformatted"] and record["result"] == {"task_steps": [], "task_nodes": []}
    assert model.prompts[0].startswith("Please format the result # RESULT #")
    record, _ = _run_solver("not json", "still not json", monkeypatch)
    assert record["format_failure"] and record["result"] is None
    record, model = _run_solver("not json", None, monkeypatch, reformat=False)
    assert record["format_failure"] and model.prompts == []


def test_protocol_generate_config():
    assert PROTOCOL_CONFIG.temperature == 0.2
    assert PROTOCOL_CONFIG.top_p == 0.1
    assert PROTOCOL_CONFIG.frequency_penalty == 0
    assert PROTOCOL_CONFIG.presence_penalty == 1.05
    assert PROTOCOL_CONFIG.max_tokens == 2000
