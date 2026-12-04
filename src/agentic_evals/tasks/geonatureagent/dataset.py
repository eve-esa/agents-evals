"""GeoNatureAgent Benchmark v5 cases as Inspect samples.

``data/benchmark_v5.json`` is upstream ``geoagentbench/cases/benchmark_v5.json``
at 6576859ac424ff4bfe4b0588313f40becec4f76e. It is byte-identical to
``benchmark_v5_tasks.json`` in Zenodo records 20454498 to 22287704 (93 tasks, 18
categories; arXiv:2606.12821, Table "task categories", tab:categories).

The published leaderboard was not scored with this file. The runs listed in
the paper's ``sources.yaml`` (12-14 May 2026, before the 16 May submission
commit) used case definitions that differ from the release in 11 cases. The
differences are recorded in each published ``results.jsonl`` row's ``checks``
(Zenodo record 20467836, ``raw_traces.zip``) and are listed in
``PAPER_RUN_DELTAS``. Re-scoring the 1,860 published outputs with the released
file gives lower accuracy for every model (Claude Sonnet 4: 53.8 instead of
60.8). With the deltas applied, every published per-case verdict and every
leaderboard number is reproduced exactly (``tests/test_geonatureagent_published.py``).

Only scoring fields differ (``max_cost_usd``, ``max_rounds``, ``must_contain``,
``ground_truth``). The question and session history the agent sees are the
same, so one run is scored under both definitions by two separate scorers.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Literal

from inspect_ai.dataset import MemoryDataset, Sample

CASES_PATH = Path(__file__).resolve().parent / "data" / "benchmark_v5.json"

CaseSet = Literal["v5", "v5_paper_runs"]

# Released v5 definition -> definition the published runs were scored with.
# ``must_contain`` maps a released keyword to the published one.
PAPER_RUN_DELTAS: dict[str, dict[str, Any]] = {
    "V5_31_habitat_province_single": {"max_cost_usd": 0.15},
    "V5_32_habitat_forest_types": {"max_cost_usd": 0.15},
    # The release adds numeric_accuracy 'Broadleaf' 38.2 %; the runs had none.
    "V5_36_temporal_compare_shrubland": {"ground_truth": []},
    # The release drops the accents the runs required.
    "V5_38_cross_indicator_habitat_co2": {"must_contain": {"Evora": "Évora", "Cordoba": "Córdoba"}},
    "V5_56_habitat_andalucia_forest": {"max_cost_usd": 0.15},
    "V5_57_temporal_multi_year": {"max_cost_usd": 0.3, "must_contain": {"Evora": "Évora"}},
    "V5_60_legend_habitat_classes": {"max_cost_usd": 0.2},
    "V5_62_list_layers_habitat_years": {"max_cost_usd": 0.5, "max_rounds": 10},
    "V5_67_multi_layer_three_indicators": {"must_contain": {"Santarem": "Santarém"}},
    "V5_69_multi_layer_explicit_simultaneous": {"must_contain": {"Setubal": "Setúbal"}},
    "V5_93_deep_dive_national_policy_brief": {"must_contain": {"Setubal": "Setúbal"}},
}


def load_cases() -> list[dict[str, Any]]:
    """The 93 released v5 cases, in file order."""
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def case_for(case: dict[str, Any], case_set: CaseSet) -> dict[str, Any]:
    """``case`` as scored under ``case_set``. ``v5`` returns it unchanged."""
    if case_set == "v5":
        return case
    if case_set != "v5_paper_runs":
        raise ValueError(f"unknown case_set {case_set!r}; use 'v5' or 'v5_paper_runs'")
    out = copy.deepcopy(case)
    for key, value in PAPER_RUN_DELTAS.get(case["id"], {}).items():
        if key == "must_contain":
            out[key] = [value.get(k, k) for k in out[key]]
        else:
            out[key] = value
    return out


def _as_list(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    return list(value)


def geonatureagent_dataset(
    case_ids: str | list[str] | None = None,
    categories: str | list[str] | None = None,
) -> MemoryDataset:
    """v5 samples. ``metadata["case"]`` is the released case dict."""
    ids = set(_as_list(case_ids))
    cats = set(_as_list(categories))
    cases = load_cases()
    known = {c["id"] for c in cases}
    if unknown := ids - known:
        raise ValueError(f"unknown GeoNatureAgent case ids: {sorted(unknown)}")
    samples = [
        Sample(
            id=c["id"],
            input=c["question"],
            target="",
            metadata={
                "case": c,
                "category": c["category"],
                "difficulty": c.get("difficulty", ""),
            },
        )
        for c in cases
        if (not ids or c["id"] in ids) and (not cats or c["category"] in cats)
    ]
    if not samples:
        raise ValueError("no GeoNatureAgent cases match the selection")
    return MemoryDataset(samples, name="geonatureagent_v5")
