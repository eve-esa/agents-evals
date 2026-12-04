"""ComplexFuncBench test set as Inspect samples.

Zhong et al. 2025, arXiv:2501.10132, Section 2 and Appendix A.2. The file is
``ComplexFuncBench.jsonl`` from the Hugging Face dataset
``zai-org/ComplexFuncBench`` (Apache-2.0) at the revision in
``upstream.lock.toml``: 1,000 rows of ``{id, conversations, functions}``.
The domain is ``id.rsplit("-", 1)[0]`` (``print_results.py``): Hotels,
Flights, Car-Rental and Attraction have 150 rows each, Cross has 400.

A conversation is the user query, then alternating assistant
``function_call`` turns and ``observation`` turns, then the annotated final
assistant answer. The solver reads the whole record by sample id
(``record``), so the log keeps only the query and a few counts.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any, Literal

from inspect_ai.dataset import MemoryDataset, Sample

from agentic_evals import paths

FILENAME = "ComplexFuncBench.jsonl"
DOMAINS = ("Hotels", "Flights", "Car-Rental", "Attraction", "Cross")
# print_results.py divides each domain's successes by these counts.
DOMAIN_SIZES = {"Hotels": 150, "Flights": 150, "Car-Rental": 150, "Attraction": 150, "Cross": 400}

Domain = Literal["all", "Hotels", "Flights", "Car-Rental", "Attraction", "Cross"]


def data_file(root: Path | None = None) -> Path:
    return (root or paths.COMPLEXFUNCBENCH_DATA) / FILENAME


def domain_of(sample_id: str) -> str:
    return sample_id.rsplit("-", 1)[0]


@cache
def load_records(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Rows keyed by ``id``, in file order."""
    path = path or data_file()
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Download it with `uv run python scripts/setup_benchmark.py complexfuncbench`."
        )
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                records[row["id"]] = row
    return records


def record(sample_id: str, path: Path | None = None) -> dict[str, Any]:
    return load_records(path)[str(sample_id)]


def golden_counts(conversations: list[dict[str, Any]]) -> tuple[int, int]:
    """``(turn_count, call_count)`` as ``process_example`` counts them."""
    turns = calls = 0
    for turn in conversations:
        if turn["role"] == "assistant" and "function_call" in turn:
            turns += 1
            calls += len(turn["function_call"])
    return turns, calls


def _ids(ids: str | list[str] | None) -> set[str] | None:
    if ids is None or ids == "":
        return None
    if isinstance(ids, str):
        return {part.strip() for part in ids.split(",") if part.strip()}
    return {str(item) for item in ids}


def to_sample(row: dict[str, Any]) -> Sample:
    turns, calls = golden_counts(row["conversations"])
    return Sample(
        id=row["id"],
        input=row["conversations"][0]["content"],
        metadata={
            "domain": domain_of(row["id"]),
            "golden_turns": turns,
            "golden_calls": calls,
            "n_functions": len(row["functions"]),
        },
    )


def complexfuncbench_dataset(
    domain: Domain = "all",
    ids: str | list[str] | None = None,
    path: Path | None = None,
) -> MemoryDataset:
    if domain != "all" and domain not in DOMAINS:
        raise ValueError(f"domain must be 'all' or one of {DOMAINS}")
    wanted = _ids(ids)
    rows = load_records(path).values()
    samples = [
        to_sample(row)
        for row in rows
        if (domain == "all" or domain_of(row["id"]) == domain) and (wanted is None or row["id"] in wanted)
    ]
    if wanted is not None:
        missing = wanted - {str(sample.id) for sample in samples}
        if missing:
            raise ValueError(f"ids not in the {domain} split: {sorted(missing)}")
    return MemoryDataset(samples, name="complexfuncbench")
