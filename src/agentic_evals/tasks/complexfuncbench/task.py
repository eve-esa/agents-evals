"""ComplexFuncBench (Zhong et al. 2025, arXiv:2501.10132) as an Inspect task.

Multi-step, constrained function calling over 40 booking-com15 functions. The
model is driven by the benchmark's own loop (``solver.py``), not by a
LangGraph agent: the benchmark is the tool environment, answering each
matched call with the annotated API response.

Protocol (Appendix B.1): greedy decoding (temperature 0), at most 2048 new
tokens, ``tool_choice="auto"``, no system prompt. Judges, both GPT-4o in the
paper:

- ``compare`` role: LLM-based call match, ``gpt-4o-2024-05-13`` upstream.
- ``grader`` role: completeness and correctness, ``gpt-4o-2024-08-06``.

The response-based match (live RapidAPI) is off by default. It runs only with
``response_match=true`` and ``RAPID_API_KEY`` set; without the key upstream
gets no replies and that match never succeeds, so off is what a run without
a key measures. The mode is recorded in the task metadata.

    uv sync --extra complexfuncbench
    uv run python scripts/setup_benchmark.py complexfuncbench
    uv run inspect eval --run-config configs/complexfuncbench/<name>.yaml

Rates are fractions in [0, 1]; Table 2 prints percentages.
"""

from __future__ import annotations

from inspect_ai import Task, task
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import Solver

from agentic_evals.run_identity import record_run_identity
from agentic_evals.tasks.complexfuncbench import rapidapi, upstream
from agentic_evals.tasks.complexfuncbench.dataset import (
    Domain,
    complexfuncbench_dataset,
)
from agentic_evals.tasks.complexfuncbench.embedder import MODEL_NAME as EMBEDDING_MODEL
from agentic_evals.tasks.complexfuncbench.scorers import complexfuncbench_scorer
from agentic_evals.tasks.complexfuncbench.solver import complexfuncbench_solver

# Appendix B.1 and models/gpt.py (FunctionCallGPT): temperature 0.0, max_tokens 2048.
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 2048


@task
def complexfuncbench(
    domain: Domain = "all",
    ids: str | list[str] | None = None,
    response_match: bool = False,
    max_model_calls: int | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    solver: Solver | None = None,
) -> Task:
    """ComplexFuncBench test set (1,000 samples).

    Args:
        domain: Hotels, Flights, Car-Rental, Attraction, Cross, or "all".
        ids: Restrict to these sample ids (comma-separated or a list).
        response_match: Run the RapidAPI response match (needs ``RAPID_API_KEY``).
        max_model_calls: Safety cap on model calls per sample. Upstream has none;
            leave unset to match it. A capped sample fails with ``max_model_calls``.
        max_tokens: Per-call generation cap (2048 in the paper).
        solver: Replace the upstream loop (for experiments, not the protocol).
    """
    if max_model_calls is not None and max_model_calls < 1:
        raise ValueError("max_model_calls must be at least 1")
    rev = upstream.require_pinned_clone()
    spec = upstream.lock()
    key_present = rapidapi.api_key() is not None
    if response_match and not key_present:
        raise ValueError("response_match=true needs RAPID_API_KEY in the environment.")
    return Task(
        dataset=complexfuncbench_dataset(domain=domain, ids=ids),
        setup=[record_run_identity()],
        solver=solver or complexfuncbench_solver(response_match=response_match, max_model_calls=max_model_calls),
        scorer=complexfuncbench_scorer(),
        headline_metric="complexfuncbench_scorer.success",
        config=GenerateConfig(temperature=DEFAULT_TEMPERATURE, max_tokens=max_tokens),
        metadata={
            "benchmark": "complexfuncbench",
            # Corpus-level metrics: W&B copies the eval results, not per-sample means.
            "corpus_metrics": True,
            # W&B project of the deliverable this benchmark reports to (inspect-wandb
            # reads inspect_wandb_<models|weave>_<setting> from eval metadata).
            "inspect_wandb_models_project": "D3.1-tool-calling",
            "inspect_wandb_weave_project": "D3.1-tool-calling",
            "domain": domain,
            "ids": ids,
            "response_match": "rapidapi" if response_match else "off",
            "rapid_api_key_present": key_present,
            "max_model_calls": max_model_calls,
            "max_tokens": max_tokens,
            "temperature": DEFAULT_TEMPERATURE,
            "embedding_model": EMBEDDING_MODEL,
            "complexfuncbench_rev": rev,
            "dataset_revision": spec["revision"],
            "judges": {"compare": "gpt-4o-2024-05-13 (paper)", "grader": "gpt-4o-2024-08-06 (paper)"},
            "protocol_note": (
                "Rates are fractions in [0, 1]; Table 2 of arXiv:2501.10132 prints percentages. "
                "Success is over scored samples; upstream divides by 150/400/1000."
            ),
        },
        version=1,
    )
