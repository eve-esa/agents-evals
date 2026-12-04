"""GeoNatureAgent scoring: unit tests and a differential test against upstream.

``fixtures/geonatureagent/upstream/`` holds upstream ``scoring.py`` and
``compile_final_results.py`` at 6576859 unchanged. The port must agree with
them on every published output, under both case definitions, and on
synthetic edge cases.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from collections import defaultdict
from pathlib import Path

import pytest
from inspect_ai.scorer import SampleScore, Score
from test_geonatureagent_published import agent_output, published_rows

from agentic_evals.tasks.geonatureagent import scoring
from agentic_evals.tasks.geonatureagent.dataset import (
    PAPER_RUN_DELTAS,
    case_for,
    load_cases,
)
from agentic_evals.tasks.geonatureagent.scorers import (
    category_accuracy,
    error_categories,
    geonatureagent_seeds,
    score_case,
    seed_accuracy,
)

UPSTREAM = Path(__file__).resolve().parent / "fixtures" / "geonatureagent" / "upstream"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def upstream_scoring():
    return _load("geonatureagent_upstream_scoring", UPSTREAM / "scoring.py")


@pytest.fixture(scope="module")
def upstream_compile():
    return _load("geonatureagent_upstream_compile", UPSTREAM / "compile_final_results.py")


@pytest.fixture(scope="module")
def cases() -> dict[str, dict]:
    return {c["id"]: c for c in load_cases()}


SYNTHETIC_OUTPUTS = [
    # runner error record: answer None, no usage
    {"error": "Case timed out after 300s", "answer": None, "full_answer": "", "tools_used": [], "actions": [], "usage": {}},
    # empty answer, a chart, one round
    {"answer": "", "tools_used": [{"tool": "generate_chart"}], "actions": [], "usage": {"rounds": 1}, "chart_urls": ["file:///x.png"]},
    # rounds over budget, forbidden keyword present
    {"answer": "Error: not found. Murcia 68.5 %", "tools_used": [{"tool": "lookup_province"}], "actions": [{"type": "report"}], "usage": {"rounds": 11}},
    # numbers beyond the 120-character window after the label
    {"answer": "Ciudad Real" + " " * 130 + "78.9%", "tools_used": [], "actions": [], "usage": {"rounds": 2}},
]


@pytest.mark.upstream
@pytest.mark.parametrize("case_set", ["v5", "v5_paper_runs"])
def test_port_matches_upstream_on_published_outputs(upstream_scoring, cases, case_set):
    for row in published_rows():
        case = case_for(cases[row["case_id"]], case_set)
        out = agent_output(row)
        ours = scoring.score_result(case, dict(out), row["duration_ms"], row["cost_usd"])
        theirs = upstream_scoring.score_result(case, dict(out), row["duration_ms"], row["cost_usd"])
        assert ours.__dict__ == theirs.__dict__, (row["model"], row["case_id"], row["seed"])


@pytest.mark.upstream
def test_port_matches_upstream_on_synthetic_outputs(upstream_scoring, upstream_compile, cases):
    for case in cases.values():
        for out in SYNTHETIC_OUTPUTS:
            for cost in (0.0, 0.5):
                ours = scoring.score_result(case, dict(out), 1234, cost)
                theirs = upstream_scoring.score_result(case, dict(out), 1234, cost)
                assert ours.__dict__ == theirs.__dict__, case["id"]
                assert scoring.capability_passed(ours.__dict__) == upstream_compile._capability_passed(theirs.__dict__)


@pytest.mark.upstream
def test_seed_aggregates_match_compile_final_results(upstream_compile, cases):
    """``seed_accuracy`` against upstream ``aggregate_model`` on the released cases."""
    by_model: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for row in published_rows():
        value, result = score_case(cases[row["case_id"]], agent_output(row), row["model_id"])
        by_model[row["model"]].append((row, value, result))
    reduce = geonatureagent_seeds()
    epoch_of = {42: 1, 1337: 2, 2024: 3}
    for model, items in by_model.items():
        upstream_rows = [
            {**result, "seed": row["seed"], "metadata": {"category": row["category"]}} for row, _, result in items
        ]
        expected = upstream_compile.aggregate_model(model, upstream_rows)
        grouped = defaultdict(list)
        for row, value, result in items:
            grouped[row["case_id"]].append(
                Score(value=value, metadata={"epoch": epoch_of[row["seed"]], "seed": row["seed"],
                                             "category": row["category"], "error_category": result["error_category"]})
            )
        samples = [SampleScore(sample_id=k, score=reduce(v)) for k, v in grouped.items()]
        got = seed_accuracy()(samples)
        assert math.isclose(got["accuracy_mean"], expected["accuracy_mean"], abs_tol=1e-12), model
        assert math.isclose(got["accuracy_std"], expected["accuracy_std"], abs_tol=1e-12), model
        ours = category_accuracy()(samples)
        for cat, acc in upstream_compile.category_breakdown(upstream_rows).items():
            assert math.isclose(ours[f"category_{cat}"], acc, abs_tol=1e-12), (model, cat)
        failures = [r["error_category"] or "none" for _, v, r in items if not v["accuracy"]]
        dist = error_categories()(samples)
        for cat in set(failures):
            assert math.isclose(dist[f"error_{cat}"], failures.count(cat) / len(failures)), (model, cat)


def test_capability_pass_ignores_only_the_cost_check():
    case = {"id": "x", "expected_tools": ["find_top_n"], "must_contain": ["Murcia"], "max_rounds": 3, "max_cost_usd": 0.1}
    out = {"answer": "Murcia", "tools_used": [{"tool": "find_top_n"}], "actions": [], "usage": {"rounds": 2}}
    over_budget = scoring.score_result(case, dict(out), 10, 0.5).__dict__
    assert not over_budget["passed"]
    assert scoring.capability_passed(over_budget)
    assert over_budget["error_category"] == "cost_exceeded"
    too_many_rounds = scoring.score_result(case, {**out, "usage": {"rounds": 4}}, 10, 0.01).__dict__
    assert not scoring.capability_passed(too_many_rounds)
    assert too_many_rounds["error_category"] == "rounds_exceeded"


def test_error_category_follows_check_order_and_skips_expected_actions():
    """Upstream walks checks in build order; ``expected_actions`` has no category."""
    case = {"id": "x", "expected_tools": [], "expected_actions": ["fly_to_bounds"], "must_contain": ["Beja"],
            "ground_truth": [{"label": "Beja", "expected_pct": 40.0, "tolerance": 2.0}], "max_rounds": 5}
    out = {"answer": "Faro 10%", "tools_used": [], "actions": [], "usage": {"rounds": 1}}
    result = scoring.score_result(case, out, 10, 0.0).__dict__
    # must_contain fails before numeric_accuracy in check order
    assert result["error_category"] == "keyword_missing"
    only_actions = scoring.score_result({**case, "must_contain": [], "ground_truth": []}, dict(out), 10, 0.0).__dict__
    assert not only_actions["passed"] and only_actions["error_category"] is None


def test_numeric_accuracy_reads_first_percentage_within_120_characters():
    case = {"id": "x", "ground_truth": [{"label": "Ciudad Real", "expected_pct": 78.9, "tolerance": 2.0}]}
    near = scoring.check_numeric_accuracy(case, {"answer": "In Ciudad Real, 77.5 % is eligible"})
    assert near[0]["passed"] and near[0]["found_pct"] == 77.5
    far = scoring.check_numeric_accuracy(case, {"answer": "Ciudad Real" + "x" * 120 + " 78.9%"})
    assert not far[0]["passed"] and far[0]["note"] == "no_value_found"


def test_keyword_coverage_without_must_contain_counts_as_zero():
    case = {"id": "x", "expected_tools": ["list_layers"]}
    out = {"answer": "ok", "tools_used": [{"tool": "list_layers"}], "actions": [], "usage": {"rounds": 1}}
    value, result = score_case(case, out, "unknown-model")
    assert result["keyword_coverage"] is None
    assert value["keyword_coverage"] == 0.0
    assert math.isnan(value["action_f1"])


def test_unknown_models_use_default_pricing():
    assert scoring.compute_cost("openai-api/eve/eve-esa/EVE-Instruct", 1_000_000, 1_000_000) == 18.0
    assert scoring.compute_cost("vertex_ai/gemini-2.5-pro", 1_000_000, 0) == 1.25


def test_paper_run_deltas_change_only_scoring_fields(cases):
    scoring_fields = {"max_cost_usd", "max_rounds", "must_contain", "ground_truth"}
    for case_id, delta in PAPER_RUN_DELTAS.items():
        assert set(delta) <= scoring_fields
        changed = case_for(cases[case_id], "v5_paper_runs")
        assert changed["question"] == cases[case_id]["question"]
        assert changed.get("session_history") == cases[case_id].get("session_history")
    assert case_for(cases["V5_38_cross_indicator_habitat_co2"], "v5_paper_runs")["must_contain"] == ["Évora", "Córdoba", "%"]
    assert case_for(cases["V5_01_municipality_co2_lorca"], "v5_paper_runs") == cases["V5_01_municipality_co2_lorca"]
    with pytest.raises(ValueError):
        case_for(cases["V5_01_municipality_co2_lorca"], "v6")  # type: ignore[arg-type]
