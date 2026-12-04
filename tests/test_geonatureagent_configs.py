"""GeoNatureAgent run configs parse with Inspect and build the task (no model calls)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agentic_evals.tasks.geonatureagent.task import geonatureagent

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs" / "geonatureagent").glob("*.yaml"))


def test_base_configs_exist():
    assert {path.name for path in CONFIGS} >= {"eve_instruct.yaml", "mistral_small_3_2.yaml"}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_config_parses_and_builds(path):
    from inspect_ai._cli.eval import parse_run_config

    parse_run_config(str(path))
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["task"]["task"] == "agentic_evals/geonatureagent"
    assert config["eval_config"]["epochs"] == 3
    assert config["generate_config"]["temperature"] == 1.0
    assert config["generate_config"]["max_tokens"] == 4096
    built = geonatureagent(**config["task"]["args"])
    assert len(built.dataset) == 93
    assert built.metadata["seeds"] == [42, 1337, 2024]
    assert built.epochs == 3
    assert built.config.temperature == 1.0 and built.config.max_tokens == 4096
