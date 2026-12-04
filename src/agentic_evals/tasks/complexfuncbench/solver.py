"""The ComplexFuncBench driver loop as an Inspect solver.

Reimplements ``runner/gpt_runner.py`` on top of ``runner.GoldenTracker`` and
``compare.CallComparer`` (Zhong et al. 2025, arXiv:2501.10132, Section 3.1 and
Appendix B.2). The benchmark is its own tool environment: there are no live
tools. Each tool call the model makes is matched against the golden calls,
and a matched call gets the annotated API response as its tool result.

One loop step, as upstream:

1. Generate with the 40 function schemas, ``tool_choice="auto"``, no system
   prompt. Names outside ``[a-zA-Z0-9_-]`` are sent with ``-`` and mapped
   back (``replace_invalid_chars``).
2. Tool calls while no golden call is left: ``func_hallucination``. A call
   with an unknown name or unparseable arguments: ``decode_error``.
3. Compare the turn. No match and no format error ends the sample with the
   comparison errors. Otherwise each call gets its golden response, its
   format error, or the generic "problem with your api call" reply.
4. A reply without tool calls is the final answer; ``finish`` decides
   success or ``stop_early``.

Differences that do not change the protocol: assistant text that comes with
tool calls is dropped from the history (upstream sends ``content: None``);
reasoning blocks are kept so reasoning models can continue. An empty reply
with no tool calls is a final answer of ``""`` (upstream's ``None`` content
would drop the sample). ``max_model_calls`` is not in upstream, which has no
cap; when set and reached, the sample fails with ``max_model_calls``.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall, ToolInfo, ToolParams

from agentic_evals.tasks.complexfuncbench import upstream
from agentic_evals.tasks.complexfuncbench.compare import (
    CallComparer,
    Embedder,
    ResponseMatcher,
)
from agentic_evals.tasks.complexfuncbench.dataset import golden_counts, record
from agentic_evals.tasks.complexfuncbench.judges import LLMCallJudge
from agentic_evals.tasks.complexfuncbench.runner import (
    UNEXPECTED_CALL_RESPONSE,
    GoldenTracker,
)

RESULT_KEY = "complexfuncbench"
_INVALID = re.compile(r"[^a-zA-Z0-9_-]")


def replace_invalid_chars(name: str) -> str:
    return _INVALID.sub("-", name)[:64]


def tool_infos(functions: list[dict[str, Any]]) -> tuple[list[ToolInfo], dict[str, str]]:
    """Schemas for the model, and the map from sent name back to the dataset name."""
    infos: list[ToolInfo] = []
    back: dict[str, str] = {}
    for function in functions:
        sent = replace_invalid_chars(function["name"])
        back.setdefault(sent, function["name"])
        infos.append(
            ToolInfo(
                name=sent,
                description=function.get("description", ""),
                parameters=ToolParams.model_validate(function["parameters"]),
            )
        )
    return infos, back


def decode_call(call: ToolCall, back: dict[str, str]) -> dict[str, Any] | None:
    """``get_standard_fc``: dataset name and arguments, or ``None`` when invalid."""
    name = back.get(call.function)
    if name is None or call.parse_error:
        return None
    arguments = call.arguments
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return None
    return {"name": name, "arguments": arguments}


def _decode_error(call: ToolCall) -> dict[str, str]:
    arguments = json.dumps(call.arguments, ensure_ascii=False)
    return {"error_type": "decode_error", "content": f"Function(arguments={arguments!r}, name={call.function!r}) is not Valid."}


def _history_message(message: ChatMessageAssistant) -> ChatMessageAssistant:
    if isinstance(message.content, str):
        content: Any = ""
    else:
        content = [part for part in message.content if isinstance(part, ContentReasoning)] or ""
    return message.model_copy(update={"content": content})


@dataclass
class Episode:
    message: Any
    success_turn: int
    correct_calls: int
    total_turns: int
    total_calls: int
    real_turns: int
    model_calls: int
    final_response: str | None
    gen_convs: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    last_output: ModelOutput | None = field(default=None, repr=False)

    @property
    def success(self) -> bool:
        return self.message == "Success."

    def to_dict(self) -> dict[str, Any]:
        out = asdict(replace(self, last_output=None))
        out.pop("last_output")
        return out


def _episode(
    tracker: GoldenTracker,
    comparer: CallComparer,
    convs: list[dict[str, Any]],
    message: Any,
    success_turn: int,
    golden: tuple[int, int],
    model_calls: int,
) -> Episode:
    final = convs[-1].get("content") if convs[-1]["role"] == "assistant" and "content" in convs[-1] else None
    return Episode(
        message=message,
        success_turn=success_turn,
        correct_calls=tracker.correct_count,
        total_turns=golden[0],
        total_calls=golden[1],
        real_turns=sum(1 for turn in convs if turn["role"] == "assistant" and "function_call" in turn),
        model_calls=model_calls,
        final_response=final,
        gen_convs=convs,
        trace=comparer.trace,
    )


async def run_episode(
    row: dict[str, Any],
    model: Model,
    comparer: CallComparer,
    chat: list[ChatMessage] | None = None,
    max_model_calls: int | None = None,
    on_step: Any = None,
) -> Episode:
    """Run one sample. ``chat`` is filled with the Inspect transcript."""
    convs_gold, functions = row["conversations"], row["functions"]
    golden = golden_counts(convs_gold)
    comparer.add_free_function(convs_gold)
    infos, back = tool_infos(functions)
    tracker = GoldenTracker(convs_gold)
    chat = chat if chat is not None else []
    if not chat:
        chat.append(ChatMessageUser(content=convs_gold[0]["content"]))
    convs: list[dict[str, Any]] = [{"role": "user", "content": convs_gold[0]["content"]}]
    last_errors: Any = None
    calls = 0
    last_output: list[ModelOutput | None] = [None]

    def done(error: Any) -> Episode:
        message, turn = tracker.finish(error)
        episode = _episode(tracker, comparer, convs, message, turn, golden, calls)
        episode.last_output = last_output[0]
        return episode

    while True:
        if max_model_calls is not None and calls >= max_model_calls:
            return done({"error_type": "max_model_calls", "content": f"Reached {max_model_calls} model calls."})
        output = await model.generate(chat, tools=infos, tool_choice="auto")
        calls += 1
        reply = output.message
        last_output[0] = output
        if reply.tool_calls:
            chat.append(_history_message(reply))
            if not tracker.golden_fcs:
                return done(
                    {
                        "error_type": "func_hallucination",
                        "content": "`self.golden_fcs == []`. Expected to stop. But Model continue to output function call.",
                    }
                )
            decoded: list[dict[str, Any]] = []
            for call in reply.tool_calls:
                item = decode_call(call, back)
                if item is None:
                    return done(_decode_error(call))
                decoded.append(item)
            convs.append({"role": "assistant", "function_call": decoded})
            last_errors, success_map, matched, format_error = await comparer.compare_turn_prediction(
                functions, convs[:-1], copy.deepcopy(decoded), tracker.golden_fcs, tracker.golden_obs
            )
            if not success_map and format_error == {}:
                return done(last_errors)
            tracker.correct_count += len(success_map)
            observations = []
            for index, call in enumerate(reply.tool_calls):
                if index in success_map:
                    observation = success_map[index]
                elif index in format_error:
                    observation = format_error[index]
                else:
                    observation = UNEXPECTED_CALL_RESPONSE
                observations.append(observation)
                chat.append(
                    ChatMessageTool(
                        content=json.dumps(observation, ensure_ascii=False),
                        tool_call_id=call.id,
                        function=call.function,
                    )
                )
            tracker.process_matches(matched, comparer.free_functions)
            convs.append({"role": "observation", "content": observations})
            if on_step is not None:
                on_step(tracker, convs, calls)
        else:
            chat.append(reply)
            convs.append({"role": "assistant", "content": output.completion})
            return done(last_errors)


@solver
def complexfuncbench_solver(
    response_match: bool = False,
    max_model_calls: int | None = None,
    embedder: Embedder | None = None,
    response_matcher: ResponseMatcher | None = None,
) -> Solver:
    """Upstream's evaluation loop against the sample's golden trajectory.

    Args:
        response_match: Run the RapidAPI response match. Needs ``RAPID_API_KEY``.
        max_model_calls: Optional safety cap on model calls per sample (not in upstream).
        embedder: Override the bge-large-en-v1.5 embedder (tests).
        response_matcher: Override the RapidAPI matcher (tests).
    """
    from agentic_evals.tasks.complexfuncbench import rapidapi
    from agentic_evals.tasks.complexfuncbench.embedder import shared_embedder

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        row = record(str(state.sample_id))
        system, template = upstream.compare_prompts()
        judge = LLMCallJudge(get_model(role="compare", required=True), system, template)
        matcher = response_matcher
        if matcher is None and response_match:
            key = rapidapi.api_key()
            if key is None:
                raise RuntimeError("response_match=true needs RAPID_API_KEY in the environment.")
            matcher = rapidapi.RapidAPI(upstream.tool_info(), key).responses_match
        comparer = CallComparer(upstream.exact_match_values(), embedder or shared_embedder(), judge, matcher)

        def progress(tracker: GoldenTracker, convs: list[dict[str, Any]], calls: int) -> None:
            state.store.set(
                f"{RESULT_KEY}:progress",
                {"correct_calls": tracker.correct_count, "model_calls": calls, "turns": len(convs)},
            )

        state.messages = [message for message in state.messages if isinstance(message, ChatMessageUser)][:1]
        episode = await run_episode(
            row, get_model(), comparer, chat=state.messages, max_model_calls=max_model_calls, on_step=progress
        )
        state.store.set(RESULT_KEY, episode.to_dict())
        if episode.last_output is not None:
            state.output = episode.last_output
        return state

    return solve
