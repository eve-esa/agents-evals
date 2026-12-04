"""Download the TaskBench data from Hugging Face.

``microsoft/Taskbench`` (MIT) is fetched at the revision pinned in
``upstream.lock.toml``: ``data.json``, ``tool_desc.json`` and
``user_requests.jsonl`` of the three domain folders (about 37 MB) go into
``data/taskbench`` (``TASKBENCH_DATA``). The BERTScore model (roberta-large)
is fetched into the Hugging Face cache, so a run does not download it while
scoring. ``--skip-data`` downloads nothing.
"""

from __future__ import annotations

import tomllib

from agentic_evals.paths import TASKBENCH_DATA, UPSTREAM_LOCK
from agentic_evals.tasks.taskbench.dataset import DOMAINS

FILES = ("data.json", "tool_desc.json", "user_requests.jsonl")


def allow_patterns() -> list[str]:
    return [f"data_{domain}/{name}" for domain in DOMAINS for name in FILES]


def install(args) -> None:
    if args.skip_data:
        print("TaskBench data skipped (--skip-data).", flush=True)
        return
    from huggingface_hub import snapshot_download

    spec = tomllib.loads(UPSTREAM_LOCK.read_text())["taskbench"]
    TASKBENCH_DATA.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=spec["repo_id"],
        repo_type=spec["repo_type"],
        revision=spec["revision"],
        allow_patterns=allow_patterns(),
        local_dir=TASKBENCH_DATA,
    )
    missing = [pattern for pattern in allow_patterns() if not (TASKBENCH_DATA / pattern).is_file()]
    if missing:
        raise SystemExit(f"TaskBench download incomplete; missing {missing}")
    from agentic_evals.tasks.taskbench.metrics import BERTSCORE_MODEL

    model = snapshot_download(repo_id=BERTSCORE_MODEL, ignore_patterns=["onnx/*", "*.onnx", "*.h5", "*.msgpack", "*.ot"])
    print(f"TaskBench BERTScore model ({BERTSCORE_MODEL}): {model}", flush=True)
    print(f"TaskBench data at {TASKBENCH_DATA} (revision {spec['revision']}).", flush=True)
