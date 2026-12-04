"""Differential checks against TaskBench's released ``evaluate.py`` and ``inference.py``.

Verbatim copies of both files (microsoft/JARVIS ``taskbench/`` at the
revision in ``upstream.lock.toml``, MIT) are in
``tests/fixtures/taskbench/upstream``. ``evaluate.main`` runs on the fixture
subset with synthetic predictions that hit the rewriting quirks, and its
metric file must equal ``scorers.summarize``. ``inference.main`` runs with
the HTTP call replaced, and the prompts and parameters it would send must
equal the Inspect samples and ``PROTOCOL_CONFIG``. ``get_response`` runs
against a fake ``aiohttp`` and must agree with the solver's parsing.

``datasets.load_metric`` is replaced by a recorder (ROUGE and BERTScore need
downloads), so this compares the step texts both sides would score, not the
ROUGE and BERTScore numbers. ``Levenshtein`` is the real package when it is
installed and ``metrics.levenshtein_ratio`` otherwise.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import random
import sys
import types
import warnings
from pathlib import Path

import pytest

from agentic_evals.tasks.taskbench import dataset, metrics, prompts, scorers
from agentic_evals.tasks.taskbench.solver import PROTOCOL_CONFIG

pytestmark = pytest.mark.upstream

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "taskbench"
UPSTREAM = FIXTURE / "upstream"


class _Recorder:
    def __init__(self, calls, name):
        self.calls = calls
        self.name = name

    def compute(self, predictions, references, **kwargs):
        del kwargs
        self.calls.append((self.name, list(predictions), list(references)))
        return {}


def _load(name: str, monkeypatch, calls: list | None = None) -> dict:
    path = UPSTREAM / name
    if not path.is_file():
        pytest.skip(f"{path} missing")
    datasets_stub = types.ModuleType("datasets")
    datasets_stub.load_metric = lambda metric_name: _Recorder(calls if calls is not None else [], metric_name)
    monkeypatch.setitem(sys.modules, "datasets", datasets_stub)
    if importlib.util.find_spec("Levenshtein") is None:
        levenshtein_stub = types.ModuleType("Levenshtein")
        levenshtein_stub.ratio = metrics.levenshtein_ratio
        monkeypatch.setitem(sys.modules, "Levenshtein", levenshtein_stub)
    for module in ("aiohttp", "emoji"):
        if importlib.util.find_spec(module) is None:
            stub = types.ModuleType(module)
            stub.emojize = lambda text: text
            monkeypatch.setitem(sys.modules, module, stub)
    namespace: dict = {"__name__": f"taskbench_upstream_{path.stem}"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # upstream's "\\_" literals
        code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, namespace)  # noqa: S102 - the released module
    return namespace


def _copy_domain(tmp_path: Path, domain: str) -> Path:
    data_dir = tmp_path / f"data_{domain}"
    data_dir.mkdir()
    for name in ("data.json", "tool_desc.json"):
        (data_dir / name).write_text((FIXTURE / f"data_{domain}" / name).read_text(encoding="utf-8"), encoding="utf-8")
    return data_dir


class _IdOrderedSet(set):
    """A set whose ``intersection`` (evaluate's ``ids``) iterates in sorted order."""

    def intersection(self, *others):
        return sorted(set.intersection(set(self), *others))


# Synthetic predictions -------------------------------------------------------


def _resource_variants(label: dict, tools: list[str], rng: random.Random) -> dict:
    steps = list(label["task_steps"])
    nodes = copy.deepcopy(label["task_nodes"])
    kind = rng.randrange(14)
    if kind == 0 or not nodes:
        return {"task_steps": steps, "task_nodes": nodes}
    if kind == 1:
        return {"task_steps": steps[:-1], "task_nodes": nodes[:-1]}
    if kind == 2:
        nodes[0]["task"] = "Ghost Tool"
        return {"task_steps": [{"description": s} for s in steps], "task_nodes": nodes}
    if kind == 3:
        nodes[-1]["task"] = rng.choice(tools)
        return {"task_steps": [{"task": s} for s in steps], "task_nodes": nodes}
    if kind == 4:
        for node in nodes:
            node["arguments"] = [a + " changed" if isinstance(a, str) and "<node-" not in a else a for a in node["arguments"]]
        return {"task_steps": " ".join(steps), "task_nodes": nodes}
    if kind == 5:
        for node in nodes:
            node["task"] = node["task"].replace(" ", "_")
            node["arguments"] = [{"value": a} for a in node["arguments"]]
        return {"task_steps": steps, "task_nodes": nodes}
    if kind == 6:
        nodes[-1]["arguments"] = list(nodes[-1]["arguments"]) + ["<node-9>", "<node-x>", f"<node-{len(nodes) - 1}>", 7, None]
        return {"task_steps": [], "task_nodes": nodes}
    if kind == 7:
        return {"task_steps": steps}
    if kind == 8:
        del nodes[0]["task"]
        return {"task_steps": steps, "task_nodes": nodes}
    if kind == 9:
        return [{"task_steps": steps, "task_nodes": nodes}]
    if kind == 10:
        for node in nodes:
            node.pop("arguments", None)
        return {"task_steps": [{"id": s} for s in steps], "task_nodes": nodes}
    if kind == 11:
        rng.shuffle(nodes)
        return {"task_steps": [{"step_name": s} for s in steps], "task_nodes": nodes}
    if kind == 12:
        nodes.append({"task": rng.choice(tools), "arguments": ["<node-0>", "picture.png", ["a", "b"]]})
        return {"task_steps": [{"step": s} for s in steps], "task_nodes": nodes}
    return {"task_steps": steps, "task_nodes": nodes, "extra": 1}


def _temporal_variants(label: dict, tools: list[str], rng: random.Random) -> dict:
    steps = list(label["task_steps"])
    nodes = copy.deepcopy(label["task_nodes"])
    links = copy.deepcopy(label["task_links"])
    kind = rng.randrange(7)
    if kind == 0 or not nodes:
        return {"task_steps": steps, "task_nodes": nodes, "task_links": links}
    if kind == 1:
        return {"task_steps": steps, "task_nodes": nodes, "task_links": links[:-1]}
    if kind == 2:
        nodes[0]["task"] = rng.choice(tools)
        for argument in nodes[0]["arguments"]:
            argument["value"] = str(argument["value"]) + "!"
        return {"task_steps": steps, "task_nodes": nodes, "task_links": links + [{"source": "a", "target": "b"}]}
    if kind == 3:
        return {"task_steps": steps, "task_nodes": nodes}
    if kind == 4:
        nodes[0]["arguments"] = ["not a dict"]
        return {"task_steps": steps, "task_nodes": nodes, "task_links": links}
    if kind == 5:
        nodes[0]["task"] = 5
        return {"task_steps": steps, "task_nodes": nodes, "task_links": links}
    for node in nodes:
        node["arguments"] = node["arguments"][:1]
    return {"task_steps": [{"description": s} for s in steps], "task_nodes": nodes, "task_links": list(reversed(links))}


def _predictions(domain: str, dependency_type: str, seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    tools = dataset.tool_ids(domain, FIXTURE)
    labels: dict[str, dict] = {}
    for row in dataset.read_rows(domain, FIXTURE):
        labels[row["id"]] = row
    make = _temporal_variants if dependency_type == "temporal" else _resource_variants
    return {sample_id: make(row, tools, rng) for sample_id, row in sorted(labels.items())}


# evaluate.py -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("domain", "dependency_type", "seed"),
    [
        ("multimedia", "resource", 0),
        ("multimedia", "resource", 1),
        ("huggingface", "resource", 2),
        ("huggingface", "resource", 3),
        ("dailylifeapis", "temporal", 4),
        ("dailylifeapis", "temporal", 5),
    ],
)
def test_metrics_match_evaluate_py(tmp_path, monkeypatch, domain, dependency_type, seed):
    calls: list = []
    upstream = _load("evaluate.py", monkeypatch, calls)
    data_dir = _copy_domain(tmp_path, domain)
    predictions = _predictions(domain, dependency_type, seed)
    (data_dir / "predictions").mkdir()
    with (data_dir / "predictions" / "m.json").open("w", encoding="utf-8") as handle:
        for sample_id, result in predictions.items():
            handle.write(json.dumps({"id": sample_id, "result": result}) + "\n")

    # On a tiny group, scikit-learn rejects an empty flattened list and the
    # released evaluate stops; the port reports NaN for that metric instead.
    released_evaluate = upstream["evaluate"]
    crashed: set[str] = set()

    def evaluate(data_dir, prediction_dir, llm, split, n_tool, *args, **kwargs):
        try:
            released_evaluate(data_dir, prediction_dir, llm, split, n_tool, *args, **kwargs)
        except ValueError as exc:
            assert "empty input array" in str(exc)
            crashed.add(f"{split}_{n_tool}")

    upstream["evaluate"] = evaluate
    # evaluate.py walks a set of ids, so its order follows the hash seed and a
    # carried argument comes from an arbitrary previous sample. Walking the ids
    # in sorted order, as the port does, makes the two comparable exactly.
    upstream["set"] = _IdOrderedSet
    upstream["main"].callback(
        data_dir=str(data_dir),
        prediction_dir="predictions",
        save_dir="metrics",
        splits=["all"],
        n_tools=["all"],
        mode="add",
        metric=["all"],
        llm="m",
        dependency_type=dependency_type,
        alignment=None,
        prompting="cot",
    )
    released = json.loads((data_dir / "metrics" / "m.json").read_text(encoding="utf-8"))

    ds = dataset.taskbench_dataset(domain, dependency_type, data_dir=FIXTURE)
    output_types = dataset.tool_output_types(domain, FIXTURE) if dependency_type == "resource" else None
    rows = []
    for sample in ds:
        processed = metrics.process_sample(sample.metadata["label"], predictions[sample.id], dependency_type, output_types)
        rows.append({"id": sample.id, "type": sample.metadata["type"], "tool_count": sample.metadata["tool_count"], **processed})
    ours = scorers.summarize(rows, dataset.tool_ids(domain, FIXTURE), text_metrics=False)

    keys = {
        "n_f1": "node_micro_f1_no_matching",
        "e_f1": "link_binary_f1",
        "t_f1": "argument_task_argname_binary_f1_no_matching",
        "v_f1": "argument_task_argname_value_binary_f1_no_matching",
        "ned": "edit_distance",
        "samples": "all_samples",
        "node_supports": "node_supports",
        "step_supports": "step_supports",
    }
    compared = 0
    for group, values in released.items():
        split, n_tool = group.split("_")
        if split == "overall" and n_tool == "overall":
            prefix = ""
        elif n_tool == "overall":
            prefix = f"{split}_"
        else:
            prefix = f"tools_{n_tool}_"
        if values.get("all_samples", 0) == 0:
            assert f"{prefix}samples" not in ours
            continue
        for ours_key, upstream_key in keys.items():
            if upstream_key not in values:
                continue
            assert ours[f"{prefix}{ours_key}"] == pytest.approx(values[upstream_key], abs=1e-12), (group, ours_key)
            compared += 1
        if group in crashed:
            missing = [key for key, upstream_key in keys.items() if upstream_key not in values]
            assert missing and any(ours[f"{prefix}{key}"] != ours[f"{prefix}{key}"] for key in missing), group
    assert compared > 20

    # The step texts both sides would hand to ROUGE and BERTScore, overall group.
    overall_rouge = next(call for call in calls if call[0] == "rouge")
    released_pairs = sorted(zip(overall_rouge[1], overall_rouge[2]))
    our_pairs = sorted(tuple(row["steps"]) for row in rows if row["steps"] is not None)
    assert released_pairs == our_pairs
    assert any(row["graph"] is None for row in rows)


# inference.py ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("domain", "dependency_type", "use_demos"),
    [("multimedia", "resource", 2), ("huggingface", "resource", 2), ("dailylifeapis", "temporal", 2), ("multimedia", "resource", 0)],
)
def test_prompts_match_inference_py(tmp_path, monkeypatch, domain, dependency_type, use_demos):
    upstream = _load("inference.py", monkeypatch)
    data_dir = _copy_domain(tmp_path, domain)
    with (data_dir / "user_requests.json").open("w", encoding="utf-8") as handle:
        for row in dataset.read_rows(domain, FIXTURE):
            handle.write(json.dumps({"id": row["id"], "user_request": row["user_request"]}) + "\n")
    sent: dict[str, dict] = {}

    async def fake_get_response(url, header, payload, id, *args, **kwargs):
        del url, header, args, kwargs
        sent[id] = json.loads(payload)
        return {}

    upstream["get_response"] = fake_get_response
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        upstream["main"].callback(
            data_dir=str(data_dir),
            temperature=0.2,
            top_p=0.1,
            api_addr="localhost",
            api_key="unused",
            api_port=4000,
            multiworker=1,
            llm="m",
            use_demos=use_demos,
            reformat=True,
            reformat_by="self",
            tag=False,
            dependency_type=dependency_type,
            log_first_detail=True,
        )
    finally:
        asyncio.set_event_loop(None)

    ds = dataset.taskbench_dataset(domain, dependency_type, use_demos=use_demos, data_dir=FIXTURE)
    assert set(sent) == {sample.id for sample in ds}
    for sample in ds:
        payload = sent[sample.id]
        assert [message["role"] for message in payload["messages"]] == ["user"]
        assert payload["messages"][0]["content"] == sample.input
    payload = next(iter(sent.values()))
    assert payload["temperature"] == PROTOCOL_CONFIG.temperature
    assert payload["top_p"] == PROTOCOL_CONFIG.top_p
    assert payload["frequency_penalty"] == PROTOCOL_CONFIG.frequency_penalty
    assert payload["presence_penalty"] == PROTOCOL_CONFIG.presence_penalty
    assert payload["max_tokens"] == PROTOCOL_CONFIG.max_tokens


class _Response:
    status = 200

    def __init__(self, content: str):
        self._content = content

    async def json(self):
        return {"choices": [{"message": {"content": self._content}}]}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _fake_aiohttp(replies: list[str], posted: list[dict]):
    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def post(self, url, headers=None, data=None, timeout=None):
            del url, headers, timeout
            posted.append(json.loads(data))
            return _Response(replies.pop(0))

    module = types.ModuleType("aiohttp")
    module.ClientSession = Session
    return module


REPLIES = [
    ['# RESULT #: {"task_steps": ["a\\_b"], "task_nodes": []}'],
    ['{"task_steps": ["a"],\n"task_nodes": [{"task": "x", "arguments": ["C:\\\\file.png"]}]}'],
    ['here: [{"task_steps": ["a"]}, {"task_nodes": []}]', 'ok # STRICT JSON FORMAT #: {"task_steps": ["a"], "task_nodes": []}'],
    ["no json at all", "still none"],
    ['{"task_steps": [1,]}', '{"task_steps": ["fixed\\\\n"], "task_nodes": []}'],
    ['# RESULT #: {"task_steps": "x", "task_nodes": [] } trailing } brace', '{"task_steps": [], "task_nodes": []}'],
]


@pytest.mark.parametrize("replies", REPLIES)
@pytest.mark.parametrize("dependency_type", ["resource", "temporal"])
def test_parsing_matches_get_response(monkeypatch, replies, dependency_type):
    upstream = _load("inference.py", monkeypatch)
    posted: list[dict] = []
    upstream["aiohttp"] = _fake_aiohttp(list(replies), posted)
    payload = json.dumps({"model": "m", "messages": [{"role": "user", "content": "prompt"}], "temperature": 0.2})
    try:
        released = asyncio.run(upstream["get_response"]("url", {}, payload, "id", True, "self", dependency_type))
        released_error = None
    except Exception as exc:  # noqa: BLE001 - compare the failure kind
        released, released_error = None, type(exc).__name__

    try:
        ours = prompts.parse_reply(replies[0])
        our_error = None
        reformat_sent = None
    except json.JSONDecodeError:
        reformat_sent = prompts.reformat_prompt(replies[0], dependency_type)
        try:
            ours, our_error = prompts.parse_reformat_reply(replies[1]), None
        except json.JSONDecodeError:
            ours, our_error = None, "ContentFormatError"
    assert (ours, our_error) == (released, released_error)
    if reformat_sent is not None:
        assert posted[1]["messages"][0]["content"] == reformat_sent
