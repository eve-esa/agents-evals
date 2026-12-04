"""Re-score the published GeoNatureAgent results and rebuild the leaderboard.

The fixture holds the agent outputs and upstream verdicts of the seven
published models, 1,860 (model, case, seed) rows (Zenodo, CC-BY-4.0; see
fixtures/geonatureagent/README.md). With the case definitions the runs were
scored with (``case_set="v5_paper_runs"``), this port reproduces:
- every per-case verdict;
- every number in ``leaderboard.csv`` and ``per_category.csv``.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import pytest
from inspect_ai.scorer import SampleScore, Score

from agentic_evals.tasks.geonatureagent.dataset import (
    PAPER_RUN_DELTAS,
    case_for,
    load_cases,
)
from agentic_evals.tasks.geonatureagent.scorers import (
    category_accuracy,
    cost_summary,
    geonatureagent_seeds,
    score_case,
    seed_accuracy,
)

pytestmark = pytest.mark.upstream

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "geonatureagent"
VERDICT_FIELDS = (
    "checks",
    "check_score",
    "quality_check_score",
    "keyword_coverage",
    "tool_precision",
    "tool_recall",
    "tool_f1",
    "action_precision",
    "action_recall",
    "action_f1",
    "error_category",
    "rounds_utilization",
    "cost_utilization",
    "rounds",
    "cost_usd",
)


def published_rows() -> list[dict]:
    with gzip.open(FIXTURES / "published_results.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def agent_output(row: dict) -> dict:
    """The fields of a ``run_agent`` result that the scorer reads, from a published row."""
    return {
        "answer": None if row["error"] else row["full_answer"],
        "full_answer": row["full_answer"],
        "tools_used": [{"tool": t} for t in row["tools_used"]],
        "actions": [{"type": a} for a in row["actions"]],
        "usage": (
            {"rounds": row["rounds"], "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"]}
            if row["rounds"]
            else {"input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"]}
        ),
        "chart_urls": row["chart_urls"],
        "error": row["error"],
        "_duration_ms": row["duration_ms"],
    }


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return published_rows()


@pytest.fixture(scope="module")
def cases() -> dict[str, dict]:
    return {c["id"]: c for c in load_cases()}


def _scored(rows: list[dict], cases: dict[str, dict], case_set: str) -> list[tuple[dict, dict, dict]]:
    out = []
    for row in rows:
        value, result = score_case(case_for(cases[row["case_id"]], case_set), agent_output(row), row["model_id"])
        out.append((row, value, result))
    return out


def test_fixture_matches_the_paper_grid(rows):
    assert len(rows) == 1860
    per_model = defaultdict(set)
    for r in rows:
        per_model[r["model"]].add(r["seed"])
    assert per_model["Claude Sonnet 4"] == {42, 1337}
    assert all(seeds == {42, 1337, 2024} for m, seeds in per_model.items() if m != "Claude Sonnet 4")


def test_every_published_verdict_is_reproduced(rows, cases):
    for row, value, result in _scored(rows, cases, "v5_paper_runs"):
        key = (row["model"], row["case_id"], row["seed"])
        assert bool(result["passed"]) == row["passed"], key
        for field in VERDICT_FIELDS:
            assert result[field] == row[field], (key, field)


def test_results_per_case_columns_are_reproduced(rows, cases):
    with gzip.open(FIXTURES / "results_per_case.jsonl.gz", "rt", encoding="utf-8") as f:
        published = {(r["experiment_id"], r["case_id"], r["seed"]): r for r in map(json.loads, f)}
    assert len(published) == 1860
    for row, value, result in _scored(rows, cases, "v5_paper_runs"):
        pub = published[(row["experiment_id"], row["case_id"], row["seed"])]
        assert value["accuracy"] == float(pub["passed"])
        assert value["passed_with_cost_gate"] == float(pub["passed_with_cost_gate"])
        assert result["error_category"] == pub["error_category"]
        assert result["check_score"] == pub["check_score"]
        assert result["keyword_coverage"] == pub["keyword_coverage"]


def _reduced(scored: list[tuple[dict, dict, dict]]) -> dict[str, list[SampleScore]]:
    """Per model: one reduced SampleScore per case, as Inspect builds them."""
    epoch_of = {42: 1, 1337: 2, 2024: 3}
    grouped: dict[tuple[str, str], list[Score]] = defaultdict(list)
    for row, value, result in scored:
        grouped[(row["model"], row["case_id"])].append(
            Score(
                value=value,
                metadata={
                    "epoch": epoch_of[row["seed"]],
                    "seed": row["seed"],
                    "category": row["category"],
                    "error_category": result["error_category"],
                },
            )
        )
    reduce = geonatureagent_seeds()
    out: dict[str, list[SampleScore]] = defaultdict(list)
    for (model, case_id), scores in grouped.items():
        out[model].append(SampleScore(sample_id=case_id, score=reduce(scores)))
    return out


def _leaderboard() -> dict[str, dict[str, str]]:
    with (FIXTURES / "leaderboard.csv").open() as f:
        return {r["model"]: r for r in csv.DictReader(f)}


def test_leaderboard_is_reproduced(rows, cases):
    board = _leaderboard()
    reduced = _reduced(_scored(rows, cases, "v5_paper_runs"))
    assert set(reduced) == set(board)
    for model, samples in reduced.items():
        pub = board[model]
        seeds = seed_accuracy()(samples)
        cost = cost_summary()(samples)
        mean_of = lambda key: sum(s.score.value[key] for s in samples) / len(samples)
        assert f"{seeds['accuracy_mean']:.4f}" == pub["accuracy_mean"], model
        assert f"{seeds['accuracy_std']:.4f}" == pub["accuracy_std"], model
        for seed in (42, 1337, 2024):
            if pub[f"accuracy_seed_{seed}"]:
                assert f"{seeds[f'accuracy_seed{seed}']:.4f}" == pub[f"accuracy_seed_{seed}"], (model, seed)
        assert f"{mean_of('accuracy'):.4f}" == pub["accuracy_mean"], model
        assert f"{mean_of('check_score'):.4f}" == pub["check_score_mean"], model
        assert f"{mean_of('keyword_coverage'):.4f}" == pub["keyword_coverage_mean"], model
        assert f"{cost['cost_per_seed']:.4f}" == pub["cost_per_seed_mean"], model
        assert f"{cost['cost_per_case']:.5f}" == pub["cost_per_case"], model
        assert f"{cost['tokens_per_seed']:.0f}" == pub["tokens_per_seed_mean"], model


def test_per_category_accuracy_is_reproduced(rows, cases):
    with (FIXTURES / "per_category.csv").open() as f:
        table = {r["model"]: r for r in csv.DictReader(f)}
    reduced = _reduced(_scored(rows, cases, "v5_paper_runs"))
    for model, samples in reduced.items():
        cats = category_accuracy()(samples)
        for cat, published in table[model].items():
            if cat == "model":
                continue
            assert f"{cats[f'category_{cat}']:.4f}" == published, (model, cat)


def test_released_case_file_scores_the_published_outputs_lower(rows, cases):
    """The released v5 file differs from the run-time definitions in 11 cases."""
    assert len(PAPER_RUN_DELTAS) == 11
    released = _reduced(_scored(rows, cases, "v5"))
    paper = _reduced(_scored(rows, cases, "v5_paper_runs"))
    for model in paper:
        acc_released = seed_accuracy()(released[model])["accuracy_mean"]
        acc_paper = seed_accuracy()(paper[model])["accuracy_mean"]
        assert acc_released <= acc_paper, model
    claude = seed_accuracy()(released["Claude Sonnet 4"])
    assert math.isclose(claude["accuracy_mean"], 100 / 186)
