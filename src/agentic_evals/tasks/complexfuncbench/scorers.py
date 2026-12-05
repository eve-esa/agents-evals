"""ComplexFuncBench scorer: the solver's outcome plus the response judges.

The call evaluation already ran inside the solver (``solver.RESULT_KEY``).
This scorer adds the Section 3.2 completeness and correctness scores from the
``grader`` role when the sample ended with a final answer, as
``process_example`` does, and reports the Table 2 metrics (``metrics.py``).

Per-sample metadata also keeps what Sections 4.3.1 and 4.3.2 analyse, without
turning it into a metric: the final message and its ``error_type`` values,
the success turn, and predicted versus golden call turns.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from inspect_ai.model import get_model
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import TaskState

from agentic_evals.tasks.complexfuncbench import upstream
from agentic_evals.tasks.complexfuncbench.dataset import record
from agentic_evals.tasks.complexfuncbench.judges import response_eval
from agentic_evals.tasks.complexfuncbench.metrics import (
    VALID_RESPONSE_SCORES,
    by_domain,
    overall,
)
from agentic_evals.tasks.complexfuncbench.solver import RESULT_KEY


def error_types(message: Any) -> list[str]:
    """``error_type`` values in a final message (a dict, a list of dicts, or ``"Success."``)."""
    items = message if isinstance(message, list) else [message]
    return [str(item["error_type"]) for item in items if isinstance(item, dict) and "error_type" in item]


def _response_value(resp_eval: dict[str, Any] | None, key: str) -> float:
    """The judge score, or NaN when there is none.

    NaN, not None: Inspect's epoch reducer turns a None inside a dict score
    into 0.0, which would count an unjudged sample as a 0 (``print_results``
    skips it).
    """
    if resp_eval is None:
        return math.nan
    value = resp_eval[key]["score"]
    return float(value) if value in VALID_RESPONSE_SCORES and not isinstance(value, bool) else math.nan


def _unfinished(state: TaskState) -> dict[str, Any]:
    """A sample stopped by an Inspect limit before the loop returned."""
    progress = state.store.get(f"{RESULT_KEY}:progress", {}) or {}
    return {
        "message": {"error_type": "sample_limit", "content": "The sample stopped before the loop finished."},
        "success_turn": 0,
        "correct_calls": int(progress.get("correct_calls", 0)),
        "total_turns": int(state.metadata.get("golden_turns", 0)),
        "total_calls": int(state.metadata.get("golden_calls", 0)),
        "real_turns": None,
        "model_calls": int(progress.get("model_calls", 0)),
        "final_response": None,
    }


@scorer(metrics=[overall(), by_domain()])
def complexfuncbench_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        del target
        result = state.store.get(RESULT_KEY) or _unfinished(state)
        final = result.get("final_response")
        resp_eval = None
        if final is not None:
            resp_eval = await response_eval(
                get_model(role="grader", required=True),
                upstream.response_prompts(),
                record(str(state.sample_id))["conversations"],
                final,
            )
        success = result["message"] == "Success."
        stages = Counter(step["stage"] for step in result.get("trace", []) if step.get("match"))
        return Score(
            value={
                "success": 1.0 if success else 0.0,
                "correct_calls": result["correct_calls"],
                "total_calls": result["total_calls"],
                "completeness": _response_value(resp_eval, "complete"),
                "correctness": _response_value(resp_eval, "correct"),
            },
            answer=final,
            explanation=result["message"] if isinstance(result["message"], str) else repr(result["message"]),
            metadata={
                "domain": state.metadata.get("domain"),
                "message": result["message"],
                "error_types": error_types(result["message"]),
                "success_turn_num": result["success_turn"],
                "total_turn_num": result["total_turns"],
                "real_turn_num": result.get("real_turns"),
                "model_calls": result.get("model_calls"),
                "resp_eval": resp_eval,
                "match_stages": dict(stages),
            },
        )

    return score
