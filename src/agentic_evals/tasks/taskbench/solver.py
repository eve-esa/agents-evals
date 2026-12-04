"""TaskBench inference as an Inspect solver (``inference.py``, microsoft/JARVIS, MIT).

Shen et al., arXiv:2311.18760, Section 4. The model gets the prompt as one
user message and no tools. Its reply is parsed as ``get_response`` does.
When that fails and ``reformat`` is on, the reformat prompt is sent as a new
single-message request, to the same model by default (``reformat_by
self``). If that reply does not parse either, upstream raises
``ContentFormatError`` and the sample never reaches the predictions file, so
it is left out of every metric. Here the sample is recorded as a format
failure and scored NaN (Inspect counts it as unscored).
"""

from __future__ import annotations

import json
from typing import Any

from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

from agentic_evals.tasks.taskbench.prompts import (
    parse_reformat_reply,
    parse_reply,
    reformat_prompt,
)

STORE_KEY = "taskbench"

# inference.py payload: temperature 0.2, top_p 0.1, frequency_penalty 0,
# presence_penalty 1.05, max_tokens 2000. The reformat request reuses it.
PROTOCOL_CONFIG = GenerateConfig(
    temperature=0.2,
    top_p=0.1,
    frequency_penalty=0.0,
    presence_penalty=1.05,
    max_tokens=2000,
)


def _first_attempt(text: str) -> tuple[Any, str | None]:
    try:
        return parse_reply(text), None
    except json.JSONDecodeError as exc:
        return None, f"JSONDecodeError: {exc}"


@solver
def taskbench_inference(dependency_type: str = "resource", reformat: bool = True, reformat_by: str = "self") -> Solver:
    """Generate once, parse, and ask for a reformat when the JSON is invalid.

    The record under ``state.store["taskbench"]`` holds ``result`` (the parsed
    reply), ``format_failure``, ``reformatted``, the raw replies and the error.
    A non-JSON error raised by upstream's list merge is a format failure too:
    upstream's ``inference`` would fail that sample.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state = await generate(state, tool_calls="none")
        first = state.output.completion or ""
        record: dict[str, Any] = {
            "result": None,
            "format_failure": False,
            "reformatted": False,
            "raw": first,
            "reformat_raw": None,
            "error": None,
        }
        try:
            result, error = _first_attempt(first)
        except Exception as exc:  # noqa: BLE001 - upstream lets this escape and drops the sample
            result, error = None, f"{type(exc).__name__}: {exc}"
            record.update(format_failure=True, error=error)
            state.store.set(STORE_KEY, record)
            return state
        if error is None:
            record["result"] = result
        elif reformat:
            message = ChatMessageUser(content=reformat_prompt(first, dependency_type))
            if reformat_by == "self":
                # The eval's model, with the eval's generate config.
                output = await get_model().generate([message])
            else:
                output = await get_model(reformat_by).generate([message], config=PROTOCOL_CONFIG)
            second = output.completion or ""
            record.update(reformatted=True, reformat_raw=second)
            try:
                record["result"] = parse_reformat_reply(second)
            except json.JSONDecodeError as exc:
                record.update(format_failure=True, error=f"ContentFormatError: {exc}")
        else:
            record.update(format_failure=True, error=f"ContentFormatError: {error}")
        state.store.set(STORE_KEY, record)
        return state

    return solve
