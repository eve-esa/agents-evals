"""TaskBench (Shen et al., NeurIPS 2024 Datasets and Benchmarks, arXiv:2311.18760).

The model reads a tool list and a user request and returns, in one reply, a
tool graph as JSON: task steps, task nodes with arguments, and (temporal
dependencies only) task links. Nothing is executed. The graph is scored
against the gold graph with the paper's metrics (Section 4): n-F1, e-F1,
NED, t-F1, v-F1, and ROUGE-1/2/L and BERTScore F1 on the steps.

Defaults follow the repository README and ``inference.py``: two demos
(``--use_demos 2``), reformat by the same model (``--reformat true
--reformat_by self``), resource dependencies on HuggingFace and Multimedia,
temperature 0.2, top_p 0.1, frequency_penalty 0, presence_penalty 1.05 and
max_tokens 2000. DailyLifeAPIs has only temporal dependencies.

    uv run inspect eval --run-config configs/taskbench/<name>.yaml

Run one epoch: the metrics are corpus-level and read each sample's score
metadata, which epoch reduction does not combine.
"""

from __future__ import annotations

import importlib.util
import tomllib

from inspect_ai import Task, task
from inspect_ai.log import HeadlineMetric

from agentic_evals.paths import UPSTREAM_LOCK
from agentic_evals.run_identity import record_run_identity
from agentic_evals.tasks.taskbench.dataset import (
    check_dependency_type,
    default_dependency_type,
    taskbench_dataset,
)
from agentic_evals.tasks.taskbench.scorers import taskbench_metrics, taskbench_scorer
from agentic_evals.tasks.taskbench.solver import PROTOCOL_CONFIG, taskbench_inference

TEXT_METRIC_MODULES = ("rouge_score", "bert_score", "torch")


def _revision() -> dict[str, str]:
    spec = tomllib.loads(UPSTREAM_LOCK.read_text())["taskbench"]
    return {"rev": spec["rev"], "dataset_revision": spec["revision"]}


def _check_text_metric_deps() -> None:
    missing = [name for name in TEXT_METRIC_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(
            f"TaskBench step metrics need {', '.join(missing)}. Install the taskbench extra "
            "(`uv sync --extra taskbench`) or pass text_metrics=false."
        )


@task
def taskbench(
    domain: str = "multimedia",
    dependency_type: str | None = None,
    use_demos: int = 2,
    reformat: bool = True,
    reformat_by: str = "self",
    splits: str | list[str] = "all",
    n_tools: str | list[int | str] = "all",
    text_metrics: bool = True,
) -> Task:
    """TaskBench on one domain.

    Args:
        domain: huggingface, multimedia or dailylifeapis.
        dependency_type: resource or temporal. Defaults to resource, and to
            temporal for dailylifeapis (resource is refused there, as upstream).
        use_demos: Number of upstream demo ids to use (0 to 3). Ids missing
            from data.json are skipped, as upstream: 2 on HuggingFace gives
            one demo.
        reformat: Ask for a reformat when the first reply is not JSON.
        reformat_by: "self", or an Inspect model name for the reformat call.
        splits: Keep these splits (single, chain, dag), comma-separated, or
            "all". Every split is still reported separately.
        n_tools: Keep samples with these tool counts, or "all".
        text_metrics: Compute ROUGE and BERTScore on the task steps.
    """
    dependency_type = dependency_type or default_dependency_type(domain)
    check_dependency_type(domain, dependency_type)
    if text_metrics:
        _check_text_metric_deps()
    revisions = _revision()
    return Task(
        dataset=taskbench_dataset(domain, dependency_type, use_demos=use_demos, splits=splits, n_tools=n_tools),
        setup=[record_run_identity()],
        solver=taskbench_inference(dependency_type=dependency_type, reformat=reformat, reformat_by=reformat_by),
        scorer=taskbench_scorer(),
        metrics=[taskbench_metrics(text_metrics=text_metrics)],
        headline_metric=HeadlineMetric(scorer="taskbench_scorer", metric="n_f1"),
        config=PROTOCOL_CONFIG,
        metadata={
            "benchmark": "taskbench",
            # Corpus-level metrics: W&B copies the eval results, not per-sample means.
            "corpus_metrics": True,
            # W&B project of the deliverable this benchmark reports to (inspect-wandb
            # reads inspect_wandb_<models|weave>_<setting> from eval metadata).
            "inspect_wandb_models_project": "D3.2.1-task-decomposition",
            "inspect_wandb_weave_project": "D3.2.1-task-decomposition",
            "domain": domain,
            "dependency_type": dependency_type,
            "use_demos": use_demos,
            "reformat": reformat,
            "reformat_by": reformat_by,
            "splits": splits,
            "n_tools": n_tools,
            "text_metrics": text_metrics,
            "taskbench_rev": revisions["rev"],
            "dataset_revision": revisions["dataset_revision"],
            "protocol_note": (
                "Metrics are fractions in [0, 1]; the paper prints them times 100. "
                "Format failures are left out of every metric, as upstream."
            ),
        },
        version=1,
    )
