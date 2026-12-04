"""TaskBench run configs parse with Inspect and build the task (fixture data, no model calls)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agentic_evals.tasks.taskbench import dataset
from agentic_evals.tasks.taskbench import task as task_module

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs" / "taskbench").glob("*.yaml"))
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "taskbench"


def test_base_configs_exist():
    assert {path.name for path in CONFIGS} >= {
        "eve_instruct_multimedia.yaml",
        "eve_instruct_huggingface.yaml",
        "mistral_small_3_2_multimedia.yaml",
        "mistral_small_3_2_huggingface.yaml",
    }


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_config_parses_and_builds(path, monkeypatch):
    from inspect_ai._cli.eval import parse_run_config

    parse_run_config(str(path))
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["task"]["task"] == "agentic_evals/taskbench"
    assert config["eval_config"]["epochs"] == 1
    generate = config["generate_config"]
    assert (generate["temperature"], generate["top_p"], generate["presence_penalty"], generate["max_tokens"]) == (0.2, 0.1, 1.05, 2000)

    monkeypatch.setattr(dataset, "TASKBENCH_DATA", FIXTURE)
    args = dict(config["task"]["args"], text_metrics=False)
    built = task_module.taskbench(**args)
    assert len(built.dataset) > 0
    assert built.metadata["domain"] == args["domain"]
