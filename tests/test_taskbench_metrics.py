"""TaskBench metric port: hand-checked cases and the scorer's grouping."""

from __future__ import annotations

import asyncio
import importlib.util
import math
from pathlib import Path

import pytest

from agentic_evals.tasks.taskbench import dataset, metrics, scorers
from agentic_evals.tasks.taskbench.solver import STORE_KEY

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "taskbench"
OUTPUT_TYPES = {"Video-to-Audio": "audio", "Audio Noise Reduction": "audio", "Audio Effects": "audio"}

LABEL = {
    "task_steps": ["Extract audio", "Reduce noise", "Add reverb"],
    "task_nodes": [
        {"task": "Audio Effects", "arguments": ["<node-1>", "reverb"]},
        {"task": "Audio Noise Reduction", "arguments": ["<node-2>"]},
        {"task": "Video-to-Audio", "arguments": ["example.mp4"]},
    ],
    "task_links": [],
}


def test_levenshtein_ratio_matches_indel_similarity():
    assert metrics.levenshtein_ratio([], []) == 1.0
    assert metrics.levenshtein_ratio([1], []) == 0.0
    assert metrics.levenshtein_ratio([1, 2, 3], [1, 3]) == pytest.approx(0.8)
    assert metrics.levenshtein_ratio([1, 2], [2, 1]) == pytest.approx(0.5)
    # "kitten" vs "sitting": LCS 4, so 1 - 5 / 13.
    assert metrics.levenshtein_ratio("kitten", "sitting") == pytest.approx(8 / 13)


def test_resource_rewriting_builds_links_and_typed_arguments():
    out = metrics.process_sample(LABEL, {"task_steps": LABEL["task_steps"], "task_nodes": LABEL["task_nodes"]}, "resource", OUTPUT_TYPES)
    graph = out["graph"]
    assert out["error"] is None
    assert sorted(map(tuple, graph["label_links"])) == [
        ("Audio Noise Reduction", "Audio Effects"),
        ("Video-to-Audio", "Audio Noise Reduction"),
    ]
    assert "Audio Effects-audio-Audio Noise Reduction" in graph["pred_arg_values"]
    assert "Audio Effects-text-reverb" in graph["pred_arg_values"]
    assert "Video-to-Audio-video-example.mp4" in graph["pred_arg_values"]
    assert out["steps"] == ["Extract audio\nReduce noise\nAdd reverb"] * 2
    scores = metrics.graph_metrics([graph], list(OUTPUT_TYPES))
    assert scores == {"n_f1": 1.0, "e_f1": 1.0, "t_f1": 1.0, "v_f1": 1.0, "ned": 0.0}


def test_process_sample_does_not_mutate_inputs():
    result = {"task_steps": ["x"], "task_nodes": [{"task": "Audio Effects", "arguments": ["a.wav"]}]}
    before = repr(LABEL), repr(result)
    metrics.process_sample(LABEL, result, "resource", OUTPUT_TYPES)
    assert (repr(LABEL), repr(result)) == before


def test_graph_error_keeps_steps_as_upstream():
    out = metrics.process_sample(LABEL, {"task_steps": [{"description": "d"}]}, "resource", OUTPUT_TYPES)
    assert out["graph"] is None and out["error"].startswith("KeyError")
    assert out["steps"][0] == "d"
    out = metrics.process_sample(LABEL, [{"task_steps": []}], "resource", OUTPUT_TYPES)
    assert out["steps"] is None and out["graph"] is None


def test_step_join_fallbacks():
    assert metrics._join_steps(["a", "b"]) == "a\nb"
    assert metrics._join_steps([{"step": "a"}, {"step": "b"}]) == "a\nb"
    assert metrics._join_steps("ab") == "a\nb"
    assert metrics._join_steps([]) == "[]"


def test_stale_argument_on_failure_and_self_reference():
    result = {
        "task_steps": ["s"],
        "task_nodes": [{"task": "Audio Effects", "arguments": ["a.wav", 3, "<node-0>", "<node-x>"]}],
    }
    graph = metrics.process_sample(LABEL, result, "resource", OUTPUT_TYPES)["graph"]
    # 3 and <node-x> fail and reuse the last argument; <node-0> is a self reference.
    assert graph["label_arg_values"] == ["Audio Effects-audio-a.wav"] * 3


def test_hallucinated_tool_counts_nothing_in_node_f1():
    graphs = [
        {
            "label_names": ["A"],
            "pred_names": ["A", "Ghost"],
            "label_links": [],
            "pred_links": [],
            "label_arg_names": ["A-text"],
            "pred_arg_names": ["A-text"],
            "label_arg_values": ["A-text-x"],
            "pred_arg_values": ["A-text-y"],
        }
    ]
    scores = metrics.graph_metrics(graphs, ["A", "B"])
    assert scores["n_f1"] == 1.0
    assert scores["v_f1"] == 0.0
    assert math.isnan(scores["e_f1"])
    # [1, 0] against [1]: ratio 2/3.
    assert scores["ned"] == pytest.approx(1 / 3)


def test_bootstrap_mid():
    assert metrics.bootstrap_mid([0.5] * 10) == 0.5
    assert math.isnan(metrics.bootstrap_mid([]))
    values = [0.0, 1.0] * 50
    assert metrics.bootstrap_mid(values) == metrics.bootstrap_mid(values)
    assert abs(metrics.bootstrap_mid(values) - 0.5) < 0.05


def test_temporal_links_and_malformed_link():
    label = {
        "task_steps": ["a", "b"],
        "task_nodes": [{"task": "x", "arguments": [{"name": "p", "value": "1"}]}, {"task": "y", "arguments": []}],
        "task_links": [{"source": "x", "target": "y"}],
    }
    good = metrics.process_sample(label, dict(label), "temporal", None)["graph"]
    assert good["label_links"] == [["x", "y"]]
    assert metrics.graph_metrics([good], ["x", "y"])["e_f1"] == 1.0
    bad = metrics.process_sample(label, {**label, "task_links": [{"target": "y"}]}, "temporal", None)
    assert bad["graph"] is None and bad["error"].startswith("KeyError")


class _State:
    def __init__(self, sample_id, metadata, record):
        self.sample_id = sample_id
        self.metadata = metadata
        self.store = {STORE_KEY: record}


def _score_fixture(domain: str, results: dict[str, object]) -> list:
    from inspect_ai.scorer import SampleScore

    score = scorers.taskbench_scorer(data_dir=str(FIXTURE))
    ds = dataset.taskbench_dataset(domain, dataset.default_dependency_type(domain), data_dir=FIXTURE)
    out = []
    for sample in ds:
        result = results.get(sample.id)
        record = {"result": result, "format_failure": result is None, "error": None if result else "x"}
        value = asyncio.run(score(_State(sample.id, sample.metadata, record), None))
        out.append(SampleScore(score=value, sample_id=sample.id, sample_metadata=sample.metadata))
    return out


@pytest.mark.parametrize("domain", ["multimedia", "huggingface", "dailylifeapis"])
def test_gold_predictions_score_perfectly(domain):
    rows = {row["id"]: row for row in dataset.read_rows(domain, FIXTURE)}
    results = {
        sample_id: {key: row[key] for key in ("task_steps", "task_nodes", "task_links")} for sample_id, row in rows.items()
    }
    sample_scores = _score_fixture(domain, results)
    rows_meta = [dict(s.score.metadata) for s in sample_scores]
    summary = scorers.summarize(rows_meta, dataset.tool_ids(domain, FIXTURE), text_metrics=False)
    assert summary["n_f1"] == 1.0
    assert summary["ned"] == 0.0
    if domain == "dailylifeapis":
        assert summary["t_f1"] == summary["v_f1"] == 1.0
    else:
        # A few gold graphs start with a broken <node-j>; upstream then scores
        # gold against itself a little below 1 on t-F1 and v-F1 too.
        assert 0.9 < summary["t_f1"] < 1.0
        assert 0.9 < summary["v_f1"] < 1.0
    assert summary["e_f1"] == 1.0
    assert summary["samples"] == len(rows)
    assert summary["chain_n_f1"] == 1.0
    assert "tools_1_n_f1" in summary
    assert "rouge1" not in summary


def test_format_failures_are_unscored():
    rows = dataset.read_rows("multimedia", FIXTURE)
    first = rows[0]
    results = {first["id"]: {key: first[key] for key in ("task_steps", "task_nodes")}}
    sample_scores = _score_fixture("multimedia", results)
    unscored = [s for s in sample_scores if isinstance(s.score.value, float) and math.isnan(s.score.value)]
    assert len(unscored) == len(sample_scores) - 1
    compute = scorers.taskbench_metrics(text_metrics=False, data_dir=str(FIXTURE))
    scored = [s for s in sample_scores if s not in unscored]
    summary = compute(scored)
    assert summary["samples"] == 1.0
    assert summary["n_f1"] == 1.0


@pytest.mark.skipif(importlib.util.find_spec("rouge_score") is None, reason="rouge-score not installed")
def test_rouge_matches_rouge_score_aggregator():
    import numpy as np
    from rouge_score import rouge_scorer, scoring

    pairs = [["the cat sat", "the cat sat on the mat"], ["a b c d", "a c d e"], ["x", "y"], ["Load image\nCaption it", "load the image\ncaption"]]
    rows = metrics.rouge_per_sample(pairs)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    aggregator = scoring.BootstrapAggregator()
    for prediction, reference in pairs:
        aggregator.add_scores(scorer.score(reference, prediction))
    np.random.seed(0)
    reference_mid = aggregator.aggregate()
    for key in ("rouge1", "rouge2", "rougeL"):
        values = [row[key] for row in rows]
        assert np.mean(values) == pytest.approx(np.mean([scorer.score(r, p)[key].fmeasure for p, r in pairs]))
        assert metrics.bootstrap_mid(values) == pytest.approx(reference_mid[key].mid.fmeasure, abs=0.05)


def test_carried_argument_comes_from_previous_sample_in_id_order():
    # The gold graph's first argument is out of range, so upstream reuses the
    # previous sample's last argument (evaluate.py's leftover new_argument).
    broken = {
        "task_steps": ["s"],
        "task_nodes": [{"task": "Audio Effects", "arguments": ["<node-5>"]}],
        "task_links": [],
    }
    first = metrics.process_sample(LABEL, {"task_steps": ["s"], "task_nodes": []}, "resource", OUTPUT_TYPES)
    second = metrics.process_sample(broken, {"task_steps": ["s"], "task_nodes": []}, "resource", OUTPUT_TYPES)
    assert first["last_argument"] == {"name": "video", "value": "example.mp4"}
    assert second["last_argument"] is None
    assert second["graph"]["pred_arg_names"] == [f"Audio Effects-{metrics.CARRIED_NAME}"]
    rows = [{**second, "id": "2"}, {**first, "id": "1"}]
    resolved = metrics.resolve_carried_arguments(rows)
    assert resolved[0]["pred_arg_values"] == ["Audio Effects-video-example.mp4"]
    # Alone in its group, the sample is dropped (upstream's NameError).
    assert metrics.resolve_carried_arguments([{**second, "id": "2"}]) == [None]
