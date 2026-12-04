"""GeoNatureAgent agent loop: offline tests with a scripted Inspect model.

The model is ``mockllm`` with a callable that plays back fixed outputs and
records each request. Tools run on the vendored code; the rasters and admin
boundaries are not needed for the tools used here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageTool,
    ModelName,
    ModelOutput,
    ModelUsage,
    get_model,
)
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolCall

from agentic_evals.tasks.geonatureagent import solver as S
from agentic_evals.tasks.geonatureagent.dataset import load_cases
from agentic_evals.tasks.geonatureagent.scorers import (
    geonatureagent_paper_runs,
    geonatureagent_v5,
)

UPSTREAM = Path(__file__).resolve().parent / "fixtures" / "geonatureagent" / "upstream"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def tool_output(calls: list[tuple[str, dict]], text: str = "", cache_read: int = 0) -> ModelOutput:
    message = ChatMessageAssistant(
        content=text,
        tool_calls=[ToolCall(id=f"c{i}", function=name, arguments=args) for i, (name, args) in enumerate(calls)],
    )
    return ModelOutput(
        model="mock",
        choices=[ChatCompletionChoice(message=message, stop_reason="tool_calls")],
        usage=ModelUsage(input_tokens=100, output_tokens=10, total_tokens=110 + cache_read, input_tokens_cache_read=cache_read),
    )


def text_output(text: str, stop_reason: str = "stop") -> ModelOutput:
    return ModelOutput(
        model="mock",
        choices=[ChatCompletionChoice(message=ChatMessageAssistant(content=text), stop_reason=stop_reason)],
        usage=ModelUsage(input_tokens=50, output_tokens=5, total_tokens=55),
    )


class Script:
    """Plays back outputs and records (messages, config) for every call."""

    def __init__(self, outputs: list[ModelOutput]):
        self.outputs = list(outputs)
        self.requests: list[tuple[list, Any, list]] = []

    def __call__(self, input, tools, tool_choice, config):
        self.requests.append((input, config, tools))
        return self.outputs.pop(0) if self.outputs else self.outputs_last

    @property
    def outputs_last(self) -> ModelOutput:
        raise AssertionError("model called more often than scripted")


def mock_model(script: Script):
    return get_model("mockllm/model", custom_outputs=script)


async def _run(script: Script, question: str, history=None, **kwargs) -> dict:
    return await S.run_agent(
        question=question,
        session_history=history,
        model=mock_model(script),
        config=S.GenerateConfig(seed=42),
        runtime=S.ToolRuntime(),
        tools=S.tool_infos(),
        system_prompt=S.load_system_prompt(),
        **kwargs,
    )


def test_tool_schemas_are_upstream_tools_json():
    upstream = json.loads(S.TOOLS_PATH.read_text())
    infos = S.tool_infos()
    assert [t.name for t in infos] == [t["name"] for t in upstream]
    assert len(infos) == 16
    for info, raw in zip(infos, upstream, strict=True):
        dumped = json.loads(info.parameters.model_dump_json(exclude_none=True))
        assert dumped.pop("additionalProperties") is True
        assert dumped == raw["input_schema"]


def test_system_prompt_is_v3_stripped():
    prompt = S.load_system_prompt()
    assert prompt.startswith("You are Darwin Geo AI")
    assert prompt == prompt.strip()


@pytest.mark.upstream
def test_parsers_and_message_conversion_match_upstream_llm_client():
    up = _load("geonatureagent_upstream_llm_client", UPSTREAM / "llm_client.py").LiteLLMClient
    texts = [
        "<|python_start|>find_top_n(metric='co2_eligible_pct', n=3, order='desc')<|python_end|>",
        "<|python_start|>lookup_province(name='Murcia')<|python_end|> then <|python_start|>bogus(x=)<|python_end|>",
        "```tool_code\n[\"municipality lookup(name='Antequera', province='Malaga')\", \"analysis(indicator='rf_gully_probability', year='2022', season='annual')\"]\n```",
        "```tool_code\nunknown_tool(a=1)\nchart(title='x')\n```",
    ]
    for text in texts:
        assert S.parse_python_tool_calls(text) == up._parse_python_tool_calls(text)
        assert S.parse_tool_code_calls(text) == up._parse_tool_code_calls(text)
    for name in ["Analyze", "municipality lookup", "top-n", "nope", "list_layers"]:
        assert S._canonical_tool(name) == up._canonical_tool(name)
    for case in load_cases():
        history = case.get("session_history")
        if history:
            assert S.convert_messages(history) == up._convert_messages(None, history)
    trace = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "tool_use", "id": "t1", "name": "list_layers", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    assert S.convert_messages(trace) == up._convert_messages(None, trace)


@pytest.mark.anyio
async def test_portuguese_district_analysis_with_chart(monkeypatch, tmp_path):
    pytest.importorskip("rasterio")
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("CHART_OUTPUT_DIR", str(tmp_path))
    script = Script(
        [
            tool_output([("lookup_province", {"name": "Faro"})], cache_read=40),
            tool_output(
                [
                    ("analyze_area", {"indicator": "bigearthnet_lulc", "year": "2018", "season": "annual", "aoi": {}}),
                    ("generate_chart", {"chart_type": "bar", "title": "Faro land cover", "data": [{"label": "Forest", "value": 40.0}]}),
                ]
            ),
            text_output("Faro is mostly forest (40%)."),
        ]
    )
    out = await _run(script, "What is the land cover of Faro district?")
    assert [t["tool"] for t in out["tools_used"]] == ["lookup_province", "analyze_area", "generate_chart"]
    analyzed = out["tools_used"][1]["input"]
    assert analyzed["_province_name"] == "Faro"
    assert analyzed["aoi"]["properties"]["district"] == "Faro"
    assert out["analysis_results"][0]["result"]["district"] == "Faro"
    assert len(out["chart_urls"]) == 1 and out["chart_urls"][0].startswith("file://")
    assert Path(out["chart_urls"][0].removeprefix("file://")).is_file()
    types = [a["type"] for a in out["actions"]]
    assert types[0] == "fly_to_bounds" and types[-2:] == ["fly_to_bounds", "crop_to_provinces"]
    assert "toggle_layer" in types
    assert out["usage"] == {"input_tokens": 290, "output_tokens": 25, "total_tokens": 315, "rounds": 3}
    assert out["answer"] == "Faro is mostly forest (40%)."
    # every call: seed and the upstream max_tokens, tools offered, history grows
    for messages, config, tools in script.requests:
        assert config.seed == 42 and config.max_tokens == 2048
        assert len(tools) == 16
    second = script.requests[1][0]
    assert isinstance(second[-1], ChatMessageTool) and second[-1].tool_call_id == "c0"
    assert second[-1].function == "lookup_province"
    assert json.loads(second[-1].text)["name"] == "Faro"


@pytest.mark.anyio
async def test_text_tool_calls_are_parsed_like_the_litellm_client():
    script = Script(
        [
            text_output("<|python_start|>find_top_n(metric='co2_eligible_pct', n=3)<|python_end|>"),
            text_output("Ciudad Real leads with 78.9%."),
        ]
    )
    out = await _run(script, "Top 3 provinces for CO2 eligibility?")
    assert [t["tool"] for t in out["tools_used"]] == ["find_top_n"]
    assert out["usage"]["rounds"] == 2
    replay = script.requests[1][0]
    assistant = replay[-2]
    assert isinstance(assistant, ChatMessageAssistant)
    assert assistant.tool_calls[0].id.startswith("call_") and assistant.tool_calls[0].function == "find_top_n"
    assert "<|python_start|>" in assistant.text
    assert json.loads(replay[-1].text)["results"][0]["province"] == "Ciudad Real"


@pytest.mark.anyio
async def test_truncated_text_without_tool_calls_is_the_final_answer():
    script = Script([text_output("Partial answer", stop_reason="max_tokens")])
    out = await _run(script, "Explain CO2 eligibility")
    assert out["answer"] == "Partial answer" and out["usage"]["rounds"] == 1


@pytest.mark.anyio
async def test_exhausted_rounds_give_the_upstream_fallback():
    script = Script([tool_output([("list_layers", {})]) for _ in range(2)])
    out = await _run(script, "Show the layers", max_tool_rounds=2)
    assert out["answer"].startswith("I wasn't able to fully complete the analysis")
    assert out["usage"]["rounds"] == 2
    assert [t["tool"] for t in out["tools_used"]] == ["list_layers", "list_layers"]


@pytest.mark.anyio
async def test_session_history_is_prepended_before_the_question():
    case = next(c for c in load_cases() if c.get("session_history"))
    script = Script([text_output("Here is the follow-up.")])
    await _run(script, case["question"], history=case["session_history"])
    messages = script.requests[0][0]
    expected = S.to_inspect_messages(S.load_system_prompt(), case["session_history"])
    assert [m.role for m in messages[: len(expected)]] == [m.role for m in expected]
    assert messages[-1].role == "user" and messages[-1].text.startswith(case["question"][:20])


@pytest.mark.anyio
async def test_identity_leaks_are_scrubbed_from_the_answer():
    script = Script([text_output("I am Claude, built by Anthropic.")])
    out = await _run(script, "Who are you?")
    assert "Claude" not in out["answer"] and "Anthropic" not in out["answer"]


def _state(case: dict, epoch: int = 1) -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"), sample_id=case["id"], epoch=epoch, input=case["question"],
        messages=[], metadata={"case": case, "category": case["category"]},
    )


@pytest.mark.anyio
async def test_invalid_tool_arguments_make_the_case_an_error(monkeypatch):
    bad = tool_output([("lookup_province", {})])
    bad.message.tool_calls[0].parse_error = "Expecting value"
    script = Script([bad])
    monkeypatch.setattr(S, "get_model", lambda: mock_model(script))
    case = next(c for c in load_cases() if c["id"].startswith("V5_01"))
    state = await S.geonatureagent_agent(seeds=[42])(_state(case), None)
    record = state.store.get(S.AGENT_OUTPUT_KEY)
    assert record["answer"] is None and "Invalid JSON arguments" in record["error"]
    assert record["seed"] == 42
    score = await geonatureagent_v5()(state, Target(""))
    assert score.value["accuracy"] == 0.0
    assert "Invalid JSON arguments" in score.metadata["error"]
    # upstream says agent_error only when no check passed; must_not_contain passes on None
    assert score.metadata["error_category"] == "tool_missing"


@pytest.mark.anyio
async def test_scorers_read_the_stored_output(monkeypatch):
    case = next(c for c in load_cases() if c["id"] == "V5_38_cross_indicator_habitat_co2")
    answer = "Évora: 40% forest. Córdoba: 60% eligible %."
    script = Script([text_output(answer)])
    monkeypatch.setattr(S, "get_model", lambda: mock_model(script))
    state = await S.geonatureagent_agent(seeds=[42, 1337])(_state(case, epoch=2), None)
    assert script.requests[0][1].seed == 1337
    released = await geonatureagent_v5()(state, Target(""))
    paper = await geonatureagent_paper_runs()(state, Target(""))
    # the release dropped the accents: "Evora" is not in "Évora"
    assert "must_contain: 'Evora'" in released.explanation
    assert "must_contain: 'Évora'" not in paper.explanation
    assert released.metadata["epoch"] == 2 and released.metadata["seed"] == 1337


def test_seed_for_epoch():
    assert [S.seed_for_epoch(e, S.PAPER_SEEDS) for e in (1, 2, 3)] == [42, 1337, 2024]
    with pytest.raises(ValueError):
        S.seed_for_epoch(4, S.PAPER_SEEDS)


def test_compact_record_drops_geometries():
    geom = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    out = {
        "answer": "a",
        "tools_used": [{"tool": "analyze_area", "input": {"indicator": "x", "aoi": geom, "_province_name": "M"}}],
        "actions": [{"type": "show_province_boundary", "geojson": {"type": "Feature", "geometry": geom}}],
        "conversation_trace": [{"role": "user", "content": "q"}],
    }
    record = S.compact_record(out)
    assert record["tools_used"][0]["input"] == {"indicator": "x", "aoi": {"type": "Polygon"}, "_province_name": "M"}
    assert record["actions"] == [{"type": "show_province_boundary"}]
    assert "conversation_trace" not in record
