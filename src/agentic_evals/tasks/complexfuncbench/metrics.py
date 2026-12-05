"""ComplexFuncBench metrics (Zhong et al. 2025, arXiv:2501.10132).

Only the numbers Table 2 reports, computed as ``print_results.basic_metric``:

- Success Rate (Section 3.1): share of samples whose final message is
  ``"Success."``. Overall and per domain (Hotels, Flights, Car-Rental,
  Attraction, Cross).
- Call Accuracy (Section 3.1, Eq. 2): ``sum(c_i) / sum(n_i)``, correct calls
  over golden calls, pooled over samples. Overall and per domain.
- Completeness and Correctness (Section 3.2): mean GPT-4o score (0 to 2) over
  samples whose score is 0, 1 or 2. Failed (-1) and empty-answer (-2) scores
  and samples without a final answer are left out.

``basic_metric`` divides successes by fixed counts (150 per single domain,
400 for Cross, 1000 overall), so a sample dropped on an API error counts as
a failure there. Here the denominator is the scored samples. On a complete
run of all 1000 samples the two agree. Samples that error in Inspect are not
scored; rerun them with ``inspect eval-retry``, as upstream reruns the ids
missing from its result file. Rates are fractions in [0, 1]; Table 2 prints
them times 100.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from inspect_ai.scorer import Metric, SampleScore, metric

from agentic_evals.tasks.complexfuncbench.dataset import DOMAINS

VALID_RESPONSE_SCORES = {0, 1, 2}


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else math.nan


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Table 2 numbers from per-sample rows.

    A row has ``domain``, ``success`` (0/1), ``correct_calls``, ``total_calls``,
    ``completeness`` and ``correctness`` (a score or ``None``).
    """
    success: dict[str, list[float]] = {domain: [] for domain in DOMAINS}
    calls: dict[str, list[int]] = {domain: [0, 0] for domain in DOMAINS}
    response: dict[str, list[float]] = {"completeness": [], "correctness": []}
    for row in rows:
        domain = row["domain"]
        success.setdefault(domain, []).append(float(row["success"]))
        pair = calls.setdefault(domain, [0, 0])
        pair[0] += int(row["correct_calls"])
        pair[1] += int(row["total_calls"])
        for key in response:
            value = row.get(key)
            # NaN (no judge score) fails the membership test and is skipped.
            if value in VALID_RESPONSE_SCORES and not isinstance(value, bool):
                response[key].append(float(value))
    every = [value for values in success.values() for value in values]
    out = {
        "success": _ratio(sum(every), len(every)),
        "call_acc": _ratio(sum(pair[0] for pair in calls.values()), sum(pair[1] for pair in calls.values())),
        "completeness": _ratio(sum(response["completeness"]), len(response["completeness"])),
        "correctness": _ratio(sum(response["correctness"]), len(response["correctness"])),
    }
    for domain in success:
        out[f"success/{domain}"] = _ratio(sum(success[domain]), len(success[domain]))
        out[f"call_acc/{domain}"] = _ratio(calls[domain][0], calls[domain][1])
    return out


def score_rows(scores: list[SampleScore]) -> list[dict[str, Any]]:
    rows = []
    for sample in scores:
        value = sample.score.value
        if not isinstance(value, dict):
            continue
        rows.append(
            {
                "domain": (sample.sample_metadata or {}).get("domain") or (sample.score.metadata or {}).get("domain"),
                "success": value["success"],
                "correct_calls": value["correct_calls"],
                "total_calls": value["total_calls"],
                "completeness": value.get("completeness"),
                "correctness": value.get("correctness"),
            }
        )
    return rows


@metric
def overall() -> Metric:
    """Success, Call Acc, Completeness and Correctness over all scored samples (Table 2, Overall)."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        summary = summarize(score_rows(scores))
        return {key: summary[key] for key in ("success", "call_acc", "completeness", "correctness")}

    return compute


@metric
def by_domain() -> Metric:
    """Success and Call Acc per domain (Table 2). Domains absent from the run are NaN."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        summary = summarize(score_rows(scores))
        return {key: value for key, value in summary.items() if "/" in key}

    return compute
