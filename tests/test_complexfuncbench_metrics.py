"""Table 2 aggregation for ComplexFuncBench (``metrics.summarize``)."""

from __future__ import annotations

import math

import pytest
from inspect_ai.scorer import SampleScore, Score

from agentic_evals.tasks.complexfuncbench import metrics
from agentic_evals.tasks.complexfuncbench.scorers import error_types


def row(domain, success, correct, total, complete=None, correct_score=None):
    return {
        "domain": domain,
        "success": success,
        "correct_calls": correct,
        "total_calls": total,
        "completeness": complete,
        "correctness": correct_score,
    }


def test_summarize_pools_calls_and_skips_invalid_response_scores():
    rows = [
        row("Hotels", 1, 3, 3, 2, 2),
        row("Hotels", 0, 1, 4, 1, None),
        row("Cross", 0, 0, 5, None, 0),
        row("Cross", 1, 5, 5, -1, -2),
    ]
    out = metrics.summarize(rows)
    assert out["success"] == pytest.approx(0.5)
    assert out["call_acc"] == pytest.approx(9 / 17)
    assert out["completeness"] == pytest.approx(1.5)
    assert out["correctness"] == pytest.approx(1.0)
    assert out["success/Hotels"] == pytest.approx(0.5)
    assert out["call_acc/Cross"] == pytest.approx(0.5)
    assert math.isnan(out["success/Flights"]) and math.isnan(out["call_acc/Flights"])


def test_metric_functions_read_score_values():
    scores = [
        SampleScore(
            score=Score(value={"success": 1.0, "correct_calls": 2, "total_calls": 2, "completeness": 2, "correctness": 1}),
            sample_metadata={"domain": "Flights"},
        ),
        SampleScore(
            score=Score(value={"success": 0.0, "correct_calls": 0, "total_calls": 2, "completeness": None, "correctness": None}),
            sample_metadata={"domain": "Flights"},
        ),
    ]
    overall = metrics.overall()(scores)
    assert overall == {"success": 0.5, "call_acc": 0.5, "completeness": 2.0, "correctness": 1.0}
    domain = metrics.by_domain()(scores)
    assert domain["success/Flights"] == 0.5 and domain["call_acc/Flights"] == 0.5
    assert set(domain) == {f"{k}/{d}" for k in ("success", "call_acc") for d in ("Hotels", "Flights", "Car-Rental", "Attraction", "Cross")}


def test_error_types():
    assert error_types("Success.") == []
    assert error_types({"error_type": "stop_early", "content": ""}) == ["stop_early"]
    assert error_types([{"error_type": "value_error"}, None, {"error_type": "param_missing"}]) == ["value_error", "param_missing"]


def test_unjudged_samples_survive_the_epoch_reducer():
    """A sample with no final answer has no judge score and is left out (print_results skips it).

    Inspect's mean reducer turns None inside a dict score into 0.0, so the
    scorer records NaN, which the reducer keeps and the metric skips.
    """
    import math

    from inspect_ai.scorer._reducer import mean_score

    from agentic_evals.tasks.complexfuncbench.scorers import _response_value

    judged = {"complete": {"score": 2}, "correct": {"score": 1}}
    rows = []
    for resp in (judged, None):
        value = {
            "success": 0.0,
            "correct_calls": 0,
            "total_calls": 1,
            "completeness": _response_value(resp, "complete"),
            "correctness": _response_value(resp, "correct"),
        }
        reduced = mean_score()([Score(value=value)]).value
        rows.append({"domain": "Hotels", **reduced})
    assert math.isnan(rows[1]["completeness"])
    out = metrics.summarize(rows)
    assert out["completeness"] == 2.0 and out["correctness"] == 1.0
