"""GeoNatureAgent Benchmark v5 (Diaz-Ireland et al., SIGSPATIAL '26, arXiv:2606.12821) as an Inspect task.

93 cases in 18 categories, answered by upstream's single-agent tool loop
(``solver.py``) with the v3 system prompt and 16 tools that run in process on
the vendored API code (``vendor/``). The rasters, admin boundaries and erosion
parquet are downloaded by ``scripts/setup_benchmark.py geonatureagent``.

Paper settings (Section 4.1, the experiment YAMLs and ``agent.py``):
temperature 1.0, 10 tool rounds, seeds {42, 1337, 2024}, one seed per epoch.
``max_tokens`` is the paper's 4096 (Section 4.1, experiment YAMLs). Upstream
``agent.py`` actually sent 2048 on every call, so the published runs were
capped at 2048; pass ``max_tokens=2048`` to reproduce them (see PORTING.md).

Two scorers run on every sample and are reported separately:
``geonatureagent_v5`` (released case file) and ``geonatureagent_paper_runs``
(the definitions the published leaderboard was scored with; with these the
published per-case results are reproduced exactly). Accuracy is the binary
capability pass: every applicable check except ``max_cost_usd``.

    uv run inspect eval --run-config configs/geonatureagent/eve_instruct.yaml
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence

from inspect_ai import Epochs, Task, task
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import Solver

from agentic_evals.paths import UPSTREAM_LOCK
from agentic_evals.run_identity import record_run_identity
from agentic_evals.tasks.geonatureagent.dataset import geonatureagent_dataset
from agentic_evals.tasks.geonatureagent.scorers import (
    geonatureagent_paper_runs,
    geonatureagent_seeds,
    geonatureagent_v5,
)
from agentic_evals.tasks.geonatureagent.solver import (
    CASE_TIMEOUT_SEC,
    MAX_TOKENS,
    MAX_TOOL_ROUNDS,
    PAPER_SEEDS,
    geonatureagent_agent,
)

# Experiment YAMLs (sampling.temperature) and Section 4.1.
DEFAULT_TEMPERATURE = 1.0
# The tool layer, prompt and cases are copied from this upstream revision.
VENDORED_REV = "6576859ac424ff4bfe4b0588313f40becec4f76e"


def _revision() -> dict[str, str]:
    spec = tomllib.loads(UPSTREAM_LOCK.read_text())["geonatureagent"]
    return {"rev": spec["rev"], "zenodo_record": spec["zenodo_record"]}


def _seeds(seeds: str | Sequence[int]) -> list[int]:
    if isinstance(seeds, str):
        return [int(s) for s in seeds.split(",") if s.strip()]
    return [int(s) for s in seeds]


@task
def geonatureagent(
    case_ids: str | list[str] | None = None,
    categories: str | list[str] | None = None,
    seeds: str | list[int] = list(PAPER_SEEDS),
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_tokens: int = MAX_TOKENS,
    case_timeout: float = CASE_TIMEOUT_SEC,
    solver: Solver | None = None,
) -> Task:
    """GeoNatureAgent Benchmark v5.

    Args:
        case_ids: Restrict to these case ids (comma-separated or a list).
        categories: Restrict to these categories.
        seeds: One seed per epoch, in epoch order. Defaults to the paper's
            {42, 1337, 2024}; the task runs one epoch per seed unless the run
            config sets ``epochs`` (at most ``len(seeds)``).
        max_tool_rounds: Model calls per case (upstream ``MAX_TOOL_ROUNDS``).
        max_tokens: Completion cap per call. The paper says 4096; upstream
            ``agent.py`` sent 2048.
        case_timeout: Seconds per case before it is recorded as an error
            (upstream runner: 300).
        solver: Replace the upstream agent loop. It must leave the agent
            output under ``solver.AGENT_OUTPUT_KEY``.
    """
    seed_list = _seeds(seeds)
    if not seed_list:
        raise ValueError("seeds must name at least one seed")
    revisions = _revision()
    return Task(
        dataset=geonatureagent_dataset(case_ids=case_ids, categories=categories),
        setup=[record_run_identity()],
        solver=solver
        or geonatureagent_agent(
            seeds=seed_list, max_tool_rounds=max_tool_rounds, max_tokens=max_tokens, case_timeout=case_timeout
        ),
        scorer=[geonatureagent_v5(), geonatureagent_paper_runs()],
        epochs=Epochs(len(seed_list), geonatureagent_seeds()),
        headline_metric="geonatureagent_v5.accuracy",
        config=GenerateConfig(temperature=DEFAULT_TEMPERATURE, max_tokens=max_tokens),
        metadata={
            "benchmark": "geonatureagent",
            # Corpus-level metrics: W&B copies the eval results, not per-sample means.
            "corpus_metrics": True,
            # W&B project of the deliverable this benchmark reports to (inspect-wandb
            # reads inspect_wandb_<models|weave>_<setting> from eval metadata).
            "inspect_wandb_models_project": "D3.1-tool-calling",
            "inspect_wandb_weave_project": "D3.1-tool-calling",
            "summary_groups": ["category"],
            "case_set": "v5",
            "seeds": seed_list,
            "max_tool_rounds": max_tool_rounds,
            "max_tokens": max_tokens,
            "temperature": DEFAULT_TEMPERATURE,
            "case_timeout": case_timeout,
            "geonatureagent_rev": revisions["rev"],
            "vendored_rev": VENDORED_REV,
            "zenodo_record": revisions["zenodo_record"],
            "protocol_note": (
                "accuracy = capability pass (all applicable checks except max_cost_usd), "
                "per-seed mean +/- sample std as accuracy_mean/accuracy_std. geonatureagent_v5 "
                "uses the released cases; geonatureagent_paper_runs the definitions the "
                "published leaderboard was scored with."
            ),
        },
        version=1,
    )
