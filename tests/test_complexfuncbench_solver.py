"""The ComplexFuncBench loop, scorer and task, offline.

A scripted model stands in for the model under test; the judges are mockllm
roles; the clone is a synthetic directory with the same layout (its prompts
are placeholders, not upstream text).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ModelOutput,
    get_model,
)
from inspect_ai.model._model_output import ChatCompletionChoice
from inspect_ai.tool import ToolCall

from agentic_evals import paths
from agentic_evals.tasks.complexfuncbench import dataset, embedder, judges, upstream
from agentic_evals.tasks.complexfuncbench.compare import CallComparer
from agentic_evals.tasks.complexfuncbench.solver import (
    replace_invalid_chars,
    run_episode,
)
from agentic_evals.tasks.complexfuncbench.upstream import Template

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "complexfuncbench" / "sample.jsonl"
EXACT = {
    "Get_Popular_Attraction_Near_By": ["hotel_id"],
    "Taxi_Search_Location": ["query"],
    "Search_Taxi": ["pick_up_place_id", "drop_off_place_id", "pick_up_date", "pick_up_time"],
    "Vehicle_Details": [],
    "Search_Attraction_Location": ["query"],
    "Get_Attraction_Details": ["slug"],
    "Payment_features_of_the_Hotel": ["hotel_id"],
}


class HashEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = np.zeros(256)
            for index in range(len(text) - 2):
                vector[int(hashlib.md5(text[index : index + 3].encode()).hexdigest(), 16) % 256] += 1
            rows.append(vector / (np.linalg.norm(vector) or 1.0))
        return np.vstack(rows)


def calls_output(*calls: tuple[str, dict]) -> ModelOutput:
    tool_calls = [
        ToolCall(id=f"call_{index}", function=replace_invalid_chars(name), arguments=arguments)
        for index, (name, arguments) in enumerate(calls)
    ]
    message = ChatMessageAssistant(content="thinking aloud", tool_calls=tool_calls, model="scripted")
    return ModelOutput(model="scripted", choices=[ChatCompletionChoice(message=message, stop_reason="tool_calls")])


class Scripted:
    def __init__(self, outputs: list[ModelOutput]) -> None:
        self.outputs = list(outputs)
        self.seen: list[list] = []

    async def generate(self, messages, tools=None, tool_choice=None, config=None):
        del tools, tool_choice, config
        self.seen.append(list(messages))
        if self.outputs:
            return self.outputs.pop(0)
        return ModelOutput.from_content("scripted", "done")


async def never(*args):
    del args
    return False


def row(sample_id: str) -> dict:
    return dataset.load_records(SAMPLE)[sample_id]


def golden_steps(sample_id: str) -> list[list[dict]]:
    return [turn["function_call"] for turn in row(sample_id)["conversations"] if "function_call" in turn]


def run(sample_id: str, outputs: list[ModelOutput], max_model_calls: int | None = None):
    model = Scripted(outputs)
    comparer = CallComparer(EXACT, HashEmbedder(), never)
    episode = asyncio.run(run_episode(row(sample_id), model, comparer, max_model_calls=max_model_calls))
    return episode, model


def replay(sample_id: str) -> list[ModelOutput]:
    steps = [calls_output(*[(c["name"], c["arguments"]) for c in step]) for step in golden_steps(sample_id)]
    return [*steps, ModelOutput.from_content("scripted", "Here is the taxi.")]


def test_golden_replay_succeeds():
    episode, model = run("Cross-196", replay("Cross-196"))
    assert episode.success and episode.message == "Success."
    assert (episode.correct_calls, episode.total_calls, episode.success_turn, episode.total_turns) == (4, 4, 3, 3)
    assert episode.real_turns == 3 and episode.model_calls == 4
    assert episode.final_response == "Here is the taxi."
    # The tool result of a matched call is the annotated response.
    last_chat = model.seen[-1]
    tool = [message for message in last_chat if isinstance(message, ChatMessageTool)]
    assert json.loads(tool[0].text) == row("Cross-196")["conversations"][2]["content"][0]
    # Assistant text that came with tool calls is not sent back.
    assert all(message.text == "" for message in last_chat if isinstance(message, ChatMessageAssistant))


def test_skipping_two_free_lookups_is_stop_early():
    steps = golden_steps("Cross-196")
    outputs = [
        calls_output(*[(c["name"], c["arguments"]) for c in steps[0]]),
        calls_output(*[(c["name"], c["arguments"]) for c in steps[2]]),
        ModelOutput.from_content("scripted", "ok"),
    ]
    episode, _ = run("Cross-196", outputs)
    assert episode.message == {"error_type": "stop_early", "content": "Stop early."}
    assert episode.correct_calls == 2 and episode.success_turn == 1


def test_wrong_value_ends_the_sample():
    episode, _ = run("Cross-196", [calls_output(("Get_Popular_Attraction_Near_By", {"hotel_id": "1"}))])
    assert episode.message == [
        {"error_type": "value_error", "content": "Parameter hotel_id value is not correct in prediction."}
    ]
    assert episode.success_turn == 0 and episode.final_response is None and episode.real_turns == 1


def test_format_error_is_returned_and_the_loop_continues():
    outputs = [calls_output(("Get_Popular_Attraction_Near_By", {})), *replay("Cross-196")]
    episode, model = run("Cross-196", outputs)
    assert episode.success and episode.model_calls == 5
    first_tool = next(message for message in model.seen[1] if isinstance(message, ChatMessageTool))
    assert "requires parameters" in json.loads(first_tool.text)["error"]


def test_unknown_function_is_decode_error_and_extra_calls_are_hallucination():
    episode, _ = run("Cross-196", [calls_output(("Nope", {}))])
    assert episode.message["error_type"] == "decode_error"
    outputs = replay("Cross-196")[:-1] + [calls_output(("Search_Taxi", {"pick_up_place_id": "x"}))]
    episode, _ = run("Cross-196", outputs)
    assert episode.message["error_type"] == "func_hallucination"
    assert episode.correct_calls == 4 and episode.success_turn == 3


def test_parse_error_is_decode_error():
    message = ChatMessageAssistant(
        content="",
        tool_calls=[ToolCall(id="c", function="Search_Taxi", arguments={}, parse_error="bad json")],
    )
    output = ModelOutput(model="scripted", choices=[ChatCompletionChoice(message=message, stop_reason="tool_calls")])
    episode, _ = run("Cross-196", [output])
    assert episode.message["error_type"] == "decode_error"


def test_model_call_cap():
    outputs = [calls_output(("Get_Popular_Attraction_Near_By", {}))] * 5
    episode, _ = run("Cross-196", outputs, max_model_calls=3)
    assert episode.message["error_type"] == "max_model_calls" and episode.model_calls == 3


def test_episode_works_with_mockllm():
    outputs = replay("Attraction-27")[1:]
    model = get_model("mockllm/model", custom_outputs=outputs)
    comparer = CallComparer(EXACT, HashEmbedder(), never)
    episode = asyncio.run(run_episode(row("Attraction-27"), model, comparer))
    assert episode.success and episode.correct_calls == 1 and episode.total_calls == 2


def test_response_eval_scores_and_sentinels():
    template = Template(template="Q [args1] R [args2]", args_order=("query", "gen_response"))
    history = Template(template="H [args1] R [args2]", args_order=("history", "gen_response"))
    prompts = {"complete": ("sys", template), "correct": ("sys", history)}
    convs = row("Attraction-27")["conversations"]
    replies = [
        ModelOutput.from_content("judge", "not json"),
        ModelOutput.from_content("judge", '```json\n{"score": 2, "reason": "all"}\n```'),
        ModelOutput.from_content("judge", '{"score": 7}'),
    ] + [ModelOutput.from_content("judge", "x")] * 9
    grader = get_model("mockllm/model", custom_outputs=replies)
    result = asyncio.run(judges.response_eval(grader, prompts, convs, "The Taj Mahal is ..."))
    assert result == {
        "complete": {"score": 2, "reason": "all"},
        "correct": {"score": -1, "reason": "Correctness Eval failed."},
    }
    empty = asyncio.run(judges.response_eval(grader, prompts, convs, ""))
    assert empty["complete"]["score"] == -2 and empty["correct"]["score"] == -2


def test_llm_call_judge_parses_is_equal():
    template = Template(template="[args1]|[args2]|[args3]|[args4]", args_order=("functions", "history", "function_call_1", "function_call_2"))
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("j", '{"is_equal": true, "reason": "same"}'), ModelOutput.from_content("j", "??")])
    judge = judges.LLMCallJudge(model, "sys", template)
    assert asyncio.run(judge([], [], {"name": "a"}, {"name": "a"})) is True
    assert asyncio.run(judge([], [], {"name": "a"}, {"name": "b"})) is None


@pytest.fixture
def fake_clone(tmp_path, monkeypatch):
    clone = tmp_path / "upstream"
    (clone / "prompts").mkdir(parents=True)
    (clone / "utils").mkdir()
    (clone / ".git").mkdir()
    (clone / ".git" / "HEAD").write_text(upstream.lock()["rev"] + "\n")
    (clone / "prompts" / "compare.py").write_text(
        'from prompts.prompts import SimpleTemplatePrompt\n'
        'system_prompt = """placeholder compare system"""\n'
        'user_prompt = SimpleTemplatePrompt(template=("""F [args1] H [args2] 1 [args3] 2 [args4]"""), '
        'args_order=["functions", "history", "function_call_1", "function_call_2"])\n'
    )
    (clone / "prompts" / "response.py").write_text(
        'from prompts.prompts import SimpleTemplatePrompt\n'
        'complete_system_prompt = """placeholder complete"""\n'
        'complete_user_prompt = SimpleTemplatePrompt(template=("""Q [args1] R [args2]"""), args_order=["query", "gen_response"])\n'
        'correct_system_prompt = """placeholder correct"""\n'
        'correct_user_prompt = SimpleTemplatePrompt(template=("""H [args1] R [args2]"""), args_order=["history", "gen_response"])\n'
    )
    (clone / "utils" / "exact_match_values.json").write_text(json.dumps(EXACT))
    (clone / "utils" / "tool_info.json").write_text(json.dumps({"booking-com15": {"host": "h", "path_params": [], "name_to_url": {}}}))
    data = tmp_path / "data"
    data.mkdir()
    (data / dataset.FILENAME).write_text(SAMPLE.read_text())
    monkeypatch.setattr(paths, "COMPLEXFUNCBENCH_UPSTREAM", clone)
    monkeypatch.setattr(paths, "COMPLEXFUNCBENCH_DATA", data)
    monkeypatch.setattr(embedder, "shared_embedder", lambda: HashEmbedder())
    for cached in (upstream._prompt_module, upstream.exact_match_values, upstream.tool_info, dataset.load_records):
        cached.cache_clear()
    yield clone
    for cached in (upstream._prompt_module, upstream.exact_match_values, upstream.tool_info, dataset.load_records):
        cached.cache_clear()


def test_clone_prompts_are_parsed(fake_clone):
    system, template = upstream.compare_prompts()
    assert system == "placeholder compare system"
    assert template.args_order == ("functions", "history", "function_call_1", "function_call_2")
    assert set(upstream.response_prompts()) == {"complete", "correct"}
    assert upstream.require_pinned_clone() == upstream.lock()["rev"]


def test_task_end_to_end_offline(fake_clone, tmp_path, monkeypatch):
    from inspect_ai import eval as inspect_eval

    # Keep the inspect-wandb hooks (pyproject [tool.inspect-wandb]) off the network.
    monkeypatch.setenv("INSPECT_WANDB_MODELS_ENABLED", "false")
    monkeypatch.setenv("INSPECT_WANDB_WEAVE_ENABLED", "false")
    monkeypatch.setenv("WANDB_MODE", "disabled")

    from agentic_evals.tasks.complexfuncbench.task import complexfuncbench

    model = get_model("mockllm/model", custom_outputs=replay("Cross-196"))
    grader = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("g", '{"score": 1, "reason": "r"}')] * 2,
    )
    task = complexfuncbench(ids="Cross-196")
    assert task.metadata["response_match"] == "off"
    [log] = inspect_eval(
        task,
        model=model,
        model_roles={"grader": grader, "compare": "mockllm/model"},
        display="none",
        log_dir=str(tmp_path / "logs"),
    )
    assert log.status == "success", log.error
    [sample] = log.samples
    score = sample.scores["complexfuncbench_scorer"]
    assert score.value == {"success": 1.0, "correct_calls": 4, "total_calls": 4, "completeness": 1, "correctness": 1}
    assert score.metadata["match_stages"] == {"rule": 4}
    metrics = {name: metric.value for result in log.results.scores for name, metric in result.metrics.items()}
    assert metrics["success"] == 1.0 and metrics["call_acc"] == 1.0
    assert metrics["success/Cross"] == 1.0
