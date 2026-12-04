"""TaskBench samples, read from the Hugging Face dataset ``microsoft/Taskbench``.

Shen et al., arXiv:2311.18760, Section 3 (data) and Table 1. Each domain
folder (``data_huggingface``, ``data_multimedia``, ``data_dailylifeapis``)
holds ``data.json`` (one JSON object per line: ``id``, ``user_request``,
``task_steps``, ``task_nodes``, ``task_links``, ``type``) and
``tool_desc.json``. ``scripts/setup_benchmark.py taskbench`` downloads them
at the revision pinned in ``upstream.lock.toml``.

The GitHub copies of ``data.json`` do not have the schema ``evaluate.py``
reads, so the Hugging Face files are the source. Samples are the unique ids
of ``data.json``; that is the set ``evaluate.py`` can score (it intersects
label and prediction ids). A repeated id keeps its last row, as the dict in
``evaluate.py`` does. ``user_request`` in ``data.json`` is the text
``user_requests.jsonl`` holds for the same id.

Splits are ``data["type"]`` (single, chain, dag) and the tool count is
``len(task_nodes)``, the two filters ``evaluate.py`` applies.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Literal

from inspect_ai.dataset import MemoryDataset, Sample

from agentic_evals.paths import TASKBENCH_DATA
from agentic_evals.tasks.taskbench.prompts import build_prompt, tool_string

Domain = Literal["huggingface", "multimedia", "dailylifeapis"]
DependencyType = Literal["resource", "temporal"]

DOMAINS: tuple[str, ...] = ("huggingface", "multimedia", "dailylifeapis")
SPLITS: tuple[str, ...] = ("single", "chain", "dag")
# evaluate.py "--n_tools all" is 1..10.
TOOL_COUNTS: tuple[int, ...] = tuple(range(1, 11))

# inference.py demo ids. The first use_demos are kept, then the data.json rows
# with those ids are the demos, in file order. 14611002 (huggingface) and
# 19003517 (multimedia) are not in the Hugging Face data.json, so 2-shot
# HuggingFace has one demo and 3-shot Multimedia has two, as upstream.
DEMO_IDS: dict[str, list[str]] = {
    "temporal": ["38563456", "27267145", "91005535"],
    "huggingface": ["10523150", "14611002", "22067492"],
    "multimedia": ["30934207", "20566230", "19003517"],
}


def domain_dir(domain: str, data_dir: str | Path | None = None) -> Path:
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}, got {domain!r}")
    root = Path(data_dir) if data_dir else TASKBENCH_DATA
    return root / f"data_{domain}"


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run `uv run python scripts/setup_benchmark.py taskbench`.")
    return path


@cache
def _tool_desc(path: Path) -> dict:
    return json.loads(_require(path).read_text(encoding="utf-8"))


def load_tool_desc(domain: str, data_dir: str | Path | None = None) -> dict:
    return _tool_desc(domain_dir(domain, data_dir) / "tool_desc.json")


def tool_ids(domain: str, data_dir: str | Path | None = None) -> list[str]:
    """Tool ids in ``tool_desc.json`` order (``types_name`` in ``evaluate``)."""
    return [tool["id"] for tool in load_tool_desc(domain, data_dir)["nodes"]]


def tool_output_types(domain: str, data_dir: str | Path | None = None) -> dict[str, str]:
    """``tool_output_type_map`` of ``evaluate``: first output type, or ``none``."""
    return {
        tool["id"]: tool["output-type"][0] if len(tool["output-type"]) else "none"
        for tool in load_tool_desc(domain, data_dir)["nodes"]
    }


def read_rows(domain: str, data_dir: str | Path | None = None) -> list[dict]:
    """``data.json`` rows in file order, repeats included."""
    path = _require(domain_dir(domain, data_dir) / "data.json")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def default_dependency_type(domain: str) -> str:
    return "temporal" if domain == "dailylifeapis" else "resource"


def check_dependency_type(domain: str, dependency_type: str) -> None:
    if dependency_type not in ("resource", "temporal"):
        raise ValueError("dependency_type must be 'resource' or 'temporal'")
    if dependency_type == "resource" and domain == "dailylifeapis":
        # inference.py: "Resource dependency type only support data_huggingface and data_multimedia"
        raise ValueError("dailylifeapis has no input/output types; use dependency_type='temporal'")


def demos(rows: list[dict], domain: str, dependency_type: str, use_demos: int) -> list[dict]:
    """The in-context examples ``inference.main`` builds."""
    if not use_demos:
        return []
    wanted = DEMO_IDS["temporal" if dependency_type == "temporal" else domain][:use_demos]
    out = []
    for data in rows:
        if data["id"] in wanted:
            result = {"task_steps": data["task_steps"], "task_nodes": data["task_nodes"]}
            if dependency_type == "temporal":
                result["task_links"] = data["task_links"]
            out.append({"user_request": data["user_request"], "result": result})
    return out


def _as_list(value: str | int | list | tuple | None) -> list[str] | None:
    """``"all"``, ``None`` or empty means no filter. Commas split a string."""
    if value is None:
        return None
    items = value.split(",") if isinstance(value, str) else list(value)
    items = [str(item).strip() for item in items if str(item).strip()]
    if not items or "all" in items or "overall" in items:
        return None
    return items


def taskbench_dataset(
    domain: str,
    dependency_type: str,
    *,
    use_demos: int = 2,
    splits: str | list[str] | None = "all",
    n_tools: str | int | list[int | str] | None = "all",
    data_dir: str | Path | None = None,
) -> MemoryDataset:
    """One Inspect sample per unique ``data.json`` id.

    ``input`` is the full prompt (tool list, goal, requirements, demos and
    request) as one user message. Metadata carries the split (``type``), the
    tool count (``tool_count`` = ``len(task_nodes)``) and the gold graph
    (``label``) for the scorer.
    """
    check_dependency_type(domain, dependency_type)
    if use_demos < 0:
        raise ValueError("use_demos must be >= 0")
    tools = load_tool_desc(domain, data_dir)["nodes"]
    if "input-type" not in tools[0] and dependency_type != "temporal":
        raise ValueError("tool list has no input-type; only temporal dependencies apply")
    rows = read_rows(domain, data_dir)
    examples = demos(rows, domain, dependency_type, use_demos)
    block = tool_string(tools, dependency_type)

    split_filter = _as_list(splits)
    if split_filter is not None and not set(split_filter) <= set(SPLITS):
        raise ValueError(f"splits must be drawn from {SPLITS} or 'all', got {split_filter}")
    count_filter = _as_list(n_tools)

    labels: dict[str, dict] = {}
    for row in rows:
        labels[row["id"]] = row
    samples = []
    for sample_id, row in labels.items():
        count = len(row["task_nodes"])
        if split_filter is not None and row["type"] not in split_filter:
            continue
        if count_filter is not None and str(count) not in count_filter:
            continue
        samples.append(
            Sample(
                id=sample_id,
                input=build_prompt(row["user_request"], block, examples, dependency_type),
                metadata={
                    "domain": domain,
                    "dependency_type": dependency_type,
                    "type": row["type"],
                    "tool_count": count,
                    "label": {
                        "task_steps": row["task_steps"],
                        "task_nodes": row["task_nodes"],
                        "task_links": row.get("task_links", []),
                    },
                },
            )
        )
    return MemoryDataset(samples, name=f"taskbench_{domain}")
