"""TaskBench scorer and corpus metrics (Shen et al., arXiv:2311.18760, Section 4).

The per-sample scorer runs the body of ``evaluate.py``'s loop
(``metrics.process_sample``) and keeps the node, link, argument and step
lists in the score metadata. ``taskbench_metrics`` then pools them, as
``evaluate`` does, for each group that ``evaluate.py --splits all
--n_tools all --mode add`` reports: overall, the single / chain / dag splits
(Tables 3 and 4) and tool counts 1 to 10.

Metric keys are ``n_f1``, ``e_f1``, ``t_f1``, ``v_f1``, ``ned``, ``rouge1``,
``rouge2``, ``rougeL`` and ``bertscore_f1``, as fractions (the paper prints
them times 100), plus upstream's support counts ``samples``,
``node_supports`` and ``step_supports``. Overall keys have no prefix. A
split's keys start with the split (``chain_n_f1``) and a tool count's with
``tools_<n>_`` (``tools_3_n_f1``). A group with no samples is left out.

Score value: 1.0 when the sample entered the graph metrics, 0.0 when
``evaluate`` would log "Parsing Error" and drop it, and NaN for a format
failure (the reply never parsed, so upstream never wrote a prediction).
Inspect leaves NaN scores out of the metrics and counts them as unscored.
The value is bookkeeping, not a TaskBench metric.
"""

from __future__ import annotations

import json
import math
from typing import Any

from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, metric, scorer
from inspect_ai.solver import TaskState

from agentic_evals.tasks.taskbench import metrics
from agentic_evals.tasks.taskbench.dataset import (
    SPLITS,
    TOOL_COUNTS,
    tool_ids,
    tool_output_types,
)
from agentic_evals.tasks.taskbench.solver import STORE_KEY, _first_attempt


def group_rows(rows: list[dict[str, Any]]) -> list[tuple[str, list[int]]]:
    """``(prefix, row indices)`` for overall, each split and each tool count."""
    groups: list[tuple[str, list[int]]] = [("", list(range(len(rows))))]
    for split in SPLITS:
        members = [i for i, row in enumerate(rows) if row.get("type") == split]
        if members:
            groups.append((f"{split}_", members))
    for count in TOOL_COUNTS:
        members = [i for i, row in enumerate(rows) if row.get("tool_count") == count]
        if members:
            groups.append((f"tools_{count}_", members))
    return groups


def summarize(
    rows: list[dict[str, Any]],
    ids: list[str],
    *,
    text_metrics: bool = True,
) -> dict[str, float]:
    """Every group's metrics from processed rows (score metadata dicts)."""
    rouge_rows: list[dict[str, float] | None] | None = None
    bert_rows: list[float | None] | None = None
    if text_metrics:
        with_steps = [i for i, row in enumerate(rows) if row.get("steps") is not None]
        pairs = [rows[i]["steps"] for i in with_steps]
        rouge_rows = [None] * len(rows)
        bert_rows = [None] * len(rows)
        for i, value in zip(with_steps, metrics.rouge_per_sample(pairs)):
            rouge_rows[i] = value
        for i, value in zip(with_steps, metrics.bertscore_f1_per_sample(pairs)):
            bert_rows[i] = value
    out: dict[str, float] = {}
    for prefix, members in group_rows(rows):
        values = metrics.corpus_metrics(
            [rows[i] for i in members],
            ids,
            rouge_rows=None if rouge_rows is None else [rouge_rows[i] for i in members],
            bertscore_rows=None if bert_rows is None else [bert_rows[i] for i in members],
        )
        out.update({f"{prefix}{key}": value for key, value in values.items()})
    return out


@metric
def taskbench_metrics(text_metrics: bool = True, data_dir: str | None = None) -> Metric:
    """Corpus-level TaskBench metrics for every group (see module docstring).

    Args:
        text_metrics: Compute ROUGE and BERTScore on the task steps
            (``evaluate.py`` does for CoT prompting). Needs ``rouge-score``,
            ``bert-score`` and ``torch``; BERTScore loads roberta-large.
        data_dir: TaskBench data root. Defaults to ``TASKBENCH_DATA``.
    """

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        rows = [dict(sample.score.metadata or {}) for sample in scores]
        rows = [row for row in rows if not row.get("format_failure")]
        if not rows:
            return {"n_f1": math.nan}
        domain = rows[0]["domain"]
        return summarize(rows, tool_ids(domain, data_dir), text_metrics=text_metrics)

    return compute


@scorer(metrics=[taskbench_metrics()])
def taskbench_scorer(data_dir: str | None = None) -> Scorer:
    """Rewrite one prediction as ``evaluate.py`` does and keep its pieces.

    Reads the solver's record (``state.store["taskbench"]``). Without one, a
    different solver ran, and its last completion is parsed with the
    first-attempt parser (no reformat).
    """

    async def score(state: TaskState, target: Target) -> Score:
        del target
        meta = state.metadata
        domain = meta["domain"]
        dependency_type = meta["dependency_type"]
        base = {"id": str(state.sample_id), "domain": domain, "type": meta["type"], "tool_count": meta["tool_count"]}
        record = state.store.get(STORE_KEY)
        if record is None:
            text = state.output.completion or ""
            try:
                result, error = _first_attempt(text)
            except Exception as exc:  # noqa: BLE001 - upstream drops the sample
                result, error = None, f"{type(exc).__name__}: {exc}"
            record = {"result": result, "format_failure": error is not None, "error": error, "raw": text}
        if record.get("format_failure"):
            return Score(
                value=math.nan,
                answer=(record.get("reformat_raw") or record.get("raw") or "")[:2000],
                explanation=f"Format failure, left out of every metric as upstream: {record.get('error')}",
                metadata={**base, "format_failure": True, "reformatted": bool(record.get("reformatted"))},
            )
        output_types = tool_output_types(domain, data_dir) if dependency_type == "resource" else None
        processed = metrics.process_sample(meta["label"], record["result"], dependency_type, output_types)
        if processed["graph"] is not None:
            value = 1.0
            explanation = "Parsed; scored at corpus level."
        else:
            value = 0.0
            explanation = f"evaluate.py would drop this sample (Parsing Error): {processed['error']}"
        return Score(
            value=value,
            answer=json.dumps(record["result"], ensure_ascii=False)[:4000],
            explanation=explanation,
            metadata={**base, "format_failure": False, "reformatted": bool(record.get("reformatted")), **processed},
        )

    return score
