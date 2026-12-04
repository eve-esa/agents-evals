"""GeoNatureAgent scorers and the paper's aggregates.

Diaz-Ireland et al., arXiv:2606.12821. Per case, ``scoring.score_result`` (a
verbatim port of upstream ``geoagentbench/scoring.py``) runs the checks of
Table "Scoring checks" (tab:checks). Across cases and seeds the aggregates
follow ``scripts/compile_final_results.py``, the script the paper names as the
source of every reported number (Section 4.2 "Aggregation Protocol"):

- ``accuracy``: binary capability pass, every applicable check except
  ``max_cost_usd`` (``scoring.capability_passed``). Reported as the per-seed
  mean with one sample standard deviation across seeds (``accuracy_std``,
  ``accuracy_seed<k>``).
- ``passed_with_cost_gate``: upstream ``passed``, cost budget included. The
  paper reports it only in the per-case CSV; it is not the headline.
- ``check_score``, ``quality_check_score``: fraction of checks passed.
- ``keyword_coverage``: fraction of ``must_contain`` terms found. A case with
  no ``must_contain`` counts as 0 in the mean, as in the compile script
  (``r.get("keyword_coverage") or 0``).
- ``tool_precision`` / ``tool_recall`` / ``tool_f1`` and the action
  equivalents: set metrics, averaged over cases where they are defined.
- ``category_<name>``: accuracy pooled over seeds per category
  (``category_breakdown``).
- ``error_<category>``: share of capability failures per error category
  (Section 3.3 "Error classification"). The category is upstream's
  ``_auto_classify_error`` verbatim; ``none`` counts failures it leaves
  unlabelled (only ``expected_actions`` failed).
- ``cost_per_case``, ``cost_per_seed``, ``tokens_per_seed``: reported, not
  gated. Cost uses upstream's pricing table; a model not in it is priced at
  $3 / $15 per 1M input / output tokens.

Each run is scored twice, by separate scorers: ``geonatureagent_v5`` with the
released case file and ``geonatureagent_paper_runs`` with the definitions the
published leaderboard was scored with (see ``dataset.PAPER_RUN_DELTAS``).
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

from inspect_ai.scorer import (
    Metric,
    SampleScore,
    Score,
    Scorer,
    ScoreReducer,
    Target,
    Value,
    mean,
    metric,
    score_reducer,
    scorer,
)
from inspect_ai.solver import TaskState

from agentic_evals.tasks.geonatureagent.dataset import CaseSet, case_for
from agentic_evals.tasks.geonatureagent.scoring import (
    capability_passed,
    compute_cost,
    score_result,
)
from agentic_evals.tasks.geonatureagent.solver import AGENT_OUTPUT_KEY

MEAN_KEYS = (
    "accuracy",
    "passed_with_cost_gate",
    "check_score",
    "quality_check_score",
    "keyword_coverage",
    "tool_precision",
    "tool_recall",
    "tool_f1",
    "action_precision",
    "action_recall",
    "action_f1",
    "rounds",
)
# Per-epoch fields the reducer keeps for the seed-level aggregates.
EPOCH_KEYS = ("accuracy", "check_score", "keyword_coverage", "cost_usd", "input_tokens", "output_tokens")


def _num(value: float | None) -> float:
    return math.nan if value is None else float(value)


def score_case(case: dict[str, Any], output: dict[str, Any], model_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score one agent output. Returns the score value and the ``ScoredResult`` dict."""
    usage = output.get("usage") or {}
    cost = compute_cost(model_id, usage.get("input_tokens", 0), usage.get("output_tokens", 0))
    agent_output = {k: v for k, v in output.items() if not k.startswith("_")}
    result = score_result(case, agent_output, output.get("_duration_ms", 0), cost, question=case.get("question", ""))
    row = result.__dict__
    value = {
        "accuracy": float(capability_passed(row)),
        "passed_with_cost_gate": float(bool(row["passed"])),
        "check_score": float(row["check_score"]),
        "quality_check_score": float(row["quality_check_score"]),
        # compile_final_results.py: r.get("keyword_coverage") or 0
        "keyword_coverage": float(row["keyword_coverage"] or 0),
        "tool_precision": _num(row["tool_precision"]),
        "tool_recall": _num(row["tool_recall"]),
        "tool_f1": _num(row["tool_f1"]),
        "action_precision": _num(row["action_precision"]),
        "action_recall": _num(row["action_recall"]),
        "action_f1": _num(row["action_f1"]),
        "rounds": float(row["rounds"]),
        "cost_usd": float(cost),
        "input_tokens": float(row["input_tokens"]),
        "output_tokens": float(row["output_tokens"]),
    }
    return value, row


def _make_scorer(case_set: CaseSet) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        output = state.store.get(AGENT_OUTPUT_KEY)
        if output is None:
            raise RuntimeError("no GeoNatureAgent agent output in the sample store; run geonatureagent_agent")
        case = case_for(state.metadata["case"], case_set)
        value, row = score_case(case, output, str(state.model))
        failed = [c["check"] for c in row["checks"] if not c.get("passed")]
        return Score(
            value=value,
            answer=output.get("answer") or "",
            explanation="all checks passed" if not failed else "failed: " + "; ".join(failed),
            metadata={
                "case_set": case_set,
                "epoch": state.epoch,
                "seed": output.get("seed"),
                "category": case.get("category", ""),
                "difficulty": case.get("difficulty", ""),
                "error_category": row["error_category"],
                "error": row["error"],
                "keyword_coverage_raw": row["keyword_coverage"],
                "checks": row["checks"],
                "tools_used": row["tools_used"],
                "actions": row["actions"],
                "chart_urls": output.get("chart_urls", []),
                "cost_usd": value["cost_usd"],
                "duration_ms": row["duration_ms"],
            },
        )

    return score


@metric
def seed_accuracy() -> Metric:
    """Per-seed capability accuracy, its mean and sample std (Section 4.2)."""

    def compute(scores: list[SampleScore]) -> Value:
        by_seed = _per_epoch(scores, "accuracy")
        if not by_seed:
            return {}
        accs = {seed: sum(v) / len(v) for seed, v in by_seed.items()}
        out: dict[str, float] = {f"accuracy_seed{seed}": acc for seed, acc in sorted(accs.items())}
        values = list(accs.values())
        out["accuracy_mean"] = statistics.mean(values)
        out["accuracy_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        return out

    return compute


@metric
def category_accuracy() -> Metric:
    """Capability accuracy per category, pooled over seeds (``category_breakdown``)."""

    def compute(scores: list[SampleScore]) -> Value:
        by_cat: dict[str, list[float]] = defaultdict(list)
        for s in scores:
            meta = s.score.metadata or {}
            for e in meta.get("epochs", []):
                by_cat[meta.get("category", "")].append(e["accuracy"])
        return {f"category_{cat}": sum(v) / len(v) for cat, v in sorted(by_cat.items()) if v}

    return compute


@metric
def error_categories() -> Metric:
    """Share of capability failures in each error category (Section 3.3)."""

    def compute(scores: list[SampleScore]) -> Value:
        counts: dict[str, int] = defaultdict(int)
        for s in scores:
            for e in (s.score.metadata or {}).get("epochs", []):
                if not e["accuracy"]:
                    counts[e.get("error_category") or "none"] += 1
        total = sum(counts.values())
        return {f"error_{cat}": n / total for cat, n in sorted(counts.items())} if total else {}

    return compute


@metric
def cost_summary() -> Metric:
    """Mean cost per case, and mean cost and tokens of one seed's run."""

    def compute(scores: list[SampleScore]) -> Value:
        cost = _per_epoch(scores, "cost_usd")
        tokens_in = _per_epoch(scores, "input_tokens")
        tokens_out = _per_epoch(scores, "output_tokens")
        if not cost:
            return {}
        per_seed_cost = [sum(v) for v in cost.values()]
        per_seed_tokens = [sum(tokens_in[k]) + sum(tokens_out[k]) for k in cost]
        n_cases = statistics.mean(len(v) for v in cost.values())
        return {
            "cost_per_seed": statistics.mean(per_seed_cost),
            "cost_per_case": statistics.mean(per_seed_cost) / n_cases,
            "tokens_per_seed": statistics.mean(per_seed_tokens),
        }

    return compute


def _per_epoch(scores: list[SampleScore], key: str) -> dict[Any, list[float]]:
    by_seed: dict[Any, list[float]] = defaultdict(list)
    for s in scores:
        for e in (s.score.metadata or {}).get("epochs", []):
            by_seed[e.get("seed", e["epoch"])].append(e[key])
    return by_seed


def _metrics() -> list[Any]:
    return [
        {key: [mean()] for key in MEAN_KEYS},
        seed_accuracy(),
        category_accuracy(),
        error_categories(),
        cost_summary(),
    ]


@scorer(metrics=_metrics())
def geonatureagent_v5() -> Scorer:
    """Checks against the released v5 case file (``data/benchmark_v5.json``)."""
    return _make_scorer("v5")


@scorer(metrics=_metrics())
def geonatureagent_paper_runs() -> Scorer:
    """Checks against the case definitions the published leaderboard was scored with."""
    return _make_scorer("v5_paper_runs")


@score_reducer(name="geonatureagent_seeds")
def geonatureagent_seeds() -> ScoreReducer:
    """Mean over epochs, keeping each epoch's fields for the seed-level metrics."""

    def reduce(scores: list[Score]) -> Score:
        ordered = sorted(scores, key=lambda s: (s.metadata or {}).get("epoch", 0))
        keys = ordered[0].value.keys()  # type: ignore[union-attr]
        value = {}
        for k in keys:
            vals = [s.value[k] for s in ordered if not math.isnan(s.value[k])]  # type: ignore[index]
            value[k] = sum(vals) / len(vals) if vals else math.nan
        first = ordered[0].metadata or {}
        epochs = [
            {
                "epoch": (s.metadata or {}).get("epoch"),
                "seed": (s.metadata or {}).get("seed"),
                "error_category": (s.metadata or {}).get("error_category"),
                **{k: s.value[k] for k in EPOCH_KEYS},  # type: ignore[index]
            }
            for s in ordered
        ]
        return Score(
            value=value,
            answer=ordered[-1].answer,
            explanation=" | ".join(f"epoch {e['epoch']}: {s.explanation}" for e, s in zip(epochs, ordered, strict=True)),
            metadata={
                "case_set": first.get("case_set"),
                "category": first.get("category", ""),
                "difficulty": first.get("difficulty", ""),
                "epochs": epochs,
            },
        )

    return reduce
