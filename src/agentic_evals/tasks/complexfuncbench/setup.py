"""Download the ComplexFuncBench test file and clone the evaluation code.

``ComplexFuncBench.jsonl`` (about 40 MB, Apache-2.0) comes from the Hugging
Face dataset pinned in ``upstream.lock.toml`` into ``data/complexfuncbench``.
The GitHub repository has no license, so its prompts and lookup tables are not
copied into this package; the pinned revision is cloned into
``data/complexfuncbench/upstream`` and read from there. ``--skip-data`` skips
the download and still clones. The bge-large-en-v1.5 embedder is fetched into
the Hugging Face cache here, so a run never downloads it mid-eval (a stalled
download holds the cache lock and blocks every sample). If a run host cannot
download a file, run with ``HF_HUB_OFFLINE=1`` to load what is cached.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from agentic_evals.paths import COMPLEXFUNCBENCH_DATA, COMPLEXFUNCBENCH_UPSTREAM
from agentic_evals.tasks.complexfuncbench.dataset import FILENAME
from agentic_evals.tasks.complexfuncbench.embedder import MODEL_NAME as EMBEDDER_MODEL
from agentic_evals.tasks.complexfuncbench.upstream import GITHUB_URL, lock


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def clone_upstream(dest: Path, rev: str) -> None:
    """Clone ``rev`` into ``dest`` unless that checkout is already there."""
    if (dest / ".git").is_dir():
        current = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        if current == rev:
            print(f"ComplexFuncBench evaluation code already at {rev}.", flush=True)
            return
        _run(["git", "-C", str(dest), "fetch", "--depth", "1", "origin", rev])
        _run(["git", "-C", str(dest), "checkout", rev])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--filter=blob:none", GITHUB_URL, str(dest)])
    _run(["git", "-C", str(dest), "checkout", rev])


def install(args) -> None:
    spec = lock()
    clone_upstream(COMPLEXFUNCBENCH_UPSTREAM, spec["rev"])
    if args.skip_data:
        print("ComplexFuncBench test file skipped (--skip-data).", flush=True)
        return
    from huggingface_hub import hf_hub_download

    COMPLEXFUNCBENCH_DATA.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=spec["repo_id"],
        repo_type=spec["repo_type"],
        revision=spec["revision"],
        filename=FILENAME,
        local_dir=COMPLEXFUNCBENCH_DATA,
    )
    print(f"ComplexFuncBench test file: {path}", flush=True)
    embedder = snapshot_model(EMBEDDER_MODEL)
    print(f"ComplexFuncBench embedder ({EMBEDDER_MODEL}): {embedder}", flush=True)


# ONNX and other framework exports are not read by FlagEmbedding.
MODEL_IGNORE = ["onnx/*", "*.onnx", "*.h5", "*.msgpack", "*.ot"]


def snapshot_model(repo_id: str) -> str:
    """Fetch a model into the Hugging Face cache (``HF_HOME``)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo_id, ignore_patterns=MODEL_IGNORE)
