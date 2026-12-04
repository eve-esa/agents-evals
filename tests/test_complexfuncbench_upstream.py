"""Differential check against the released ComplexFuncBench evaluation code.

The pinned clone (``scripts/setup_benchmark.py complexfuncbench``, no license,
so not committed) supplies ``CompareFCBase``/``CompareFC``,
``ModelRunner``, ``GPTRunner`` and ``basic_metric``. They are exec'd with their
heavy imports stubbed: the embedder is the same trigram hash on both sides,
the RapidAPI call fails (no key), and the GPT-4o call judge is one shared
rule. Both loops are driven by the same scripted model turns: the golden
trajectory and perturbations of it (skipped, merged, reordered, duplicated or
extra steps, wrong, missing or extra arguments, unknown names, bad JSON).
The outcome, success turn, correct-call count and the whole generated
conversation, observations included, must agree.

Rows come from ``ComplexFuncBench.jsonl`` when it has been downloaded, else
from the three fixture rows.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import copy
import hashlib
import io
import json
import random
import re
import types
from pathlib import Path

import numpy as np
import pytest
from inspect_ai.model import ChatMessageAssistant, ModelOutput
from inspect_ai.model._model_output import ChatCompletionChoice
from inspect_ai.tool import ToolCall
from scipy.optimize import linear_sum_assignment

from agentic_evals import paths
from agentic_evals.tasks.complexfuncbench import dataset, metrics
from agentic_evals.tasks.complexfuncbench.compare import CallComparer
from agentic_evals.tasks.complexfuncbench.solver import (
    replace_invalid_chars,
    run_episode,
)

pytestmark = pytest.mark.upstream

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "complexfuncbench" / "sample.jsonl"
N_ROWS = 120


class HashEmbedder:
    def encode(self, texts):
        rows = []
        for text in texts:
            vector = np.zeros(256)
            for index in range(len(text) - 2):
                vector[int(hashlib.md5(text[index : index + 3].encode()).hexdigest(), 16) % 256] += 1
            rows.append(vector / (np.linalg.norm(vector) or 1.0))
        return np.vstack(rows)


def shared_judge(predict: dict, golden: dict) -> bool:
    """Stand-in for GPT-4o: equal when the names and argument keys agree and most values do."""
    if predict["name"] != golden["name"] or set(predict["arguments"]) != set(golden["arguments"]):
        return False
    same = sum(1 for key, value in golden["arguments"].items() if predict["arguments"].get(key) == value)
    return same * 2 >= len(golden["arguments"])


class _Logger:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _segments(path: Path, wanted: set[str]) -> list[str]:
    source = path.read_text(encoding="utf-8")
    return [
        ast.get_source_segment(source, node) or ""
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name in wanted
    ]


@pytest.fixture(scope="module")
def upstream_ns():
    root = paths.COMPLEXFUNCBENCH_UPSTREAM
    if not (root / "utils" / "compare_method.py").is_file():
        pytest.skip("ComplexFuncBench clone missing; run `uv run python scripts/setup_benchmark.py complexfuncbench --skip-data`")
    namespace: dict = {
        "json": json,
        "copy": copy,
        "re": re,
        "gc": types.SimpleNamespace(collect=lambda: None),
        "np": np,
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)),
        "linear_sum_assignment": linear_sum_assignment,
        "FlagModel": lambda *args, **kwargs: HashEmbedder(),
        "RapidAPICall": lambda **kwargs: types.SimpleNamespace(_call=lambda call: None),
        "system_prompt": "",
        "user_prompt": None,
        "Logger": _Logger,
    }

    class GPTModel:
        def __init__(self, name):
            del name

        def __call__(self, prefix, prompt, **kwargs):
            del prefix, prompt
            first, second = json.loads(kwargs["function_call_1"]), json.loads(kwargs["function_call_2"])
            return json.dumps({"is_equal": shared_judge(first, second)})

    namespace["GPTModel"] = GPTModel
    parts = _segments(root / "utils" / "utils.py", {"decode_json", "load_json"})
    parts += _segments(root / "utils" / "compare_method.py", {"CompareFCBase", "CompareFC"})
    parts += _segments(root / "runner" / "base_runner.py", {"ModelRunner"})
    parts += _segments(root / "runner" / "gpt_runner.py", {"GPTRunner"})
    parts += _segments(root / "print_results.py", {"basic_metric"})
    namespace["defaultdict"] = __import__("collections").defaultdict
    exec("\n\n".join(parts), namespace)  # noqa: S102 - the released code, isolated from its imports
    namespace["root"] = root
    return namespace


def _rows() -> list[dict]:
    full = dataset.data_file()
    if full.is_file():
        records = list(dataset.load_records(full).values())
        rng = random.Random(7)
        by_domain: dict[str, list[dict]] = {}
        for item in records:
            by_domain.setdefault(dataset.domain_of(item["id"]), []).append(item)
        share = N_ROWS // len(by_domain)
        return [item for items in by_domain.values() for item in rng.sample(items, share)]
    return list(dataset.load_records(SAMPLE).values())


# A turn is ("calls", [(name, arguments, bad_json)]) or ("final", text).
def _steps(item: dict) -> list[list[dict]]:
    return [turn["function_call"] for turn in item["conversations"] if "function_call" in turn]


def _calls(step: list[dict]) -> tuple:
    return ("calls", [(call["name"], copy.deepcopy(call["arguments"]), False) for call in step])


def _perturb_value(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if isinstance(value, str):
        return value + " x"
    return []


FREE = {"Location_to_Lat_Long", "Search_Hotel_Destination", "Search_Attraction_Location", "Search_Car_Location", "Search_Flight_Location", "Taxi_Search_Location"}


def scripts(item: dict) -> dict[str, list[tuple]]:
    rng = random.Random(item["id"])
    steps = _steps(item)
    replay = [_calls(step) for step in steps]
    final = [("final", "Here is everything you asked for.")]
    out = {
        "replay": replay + final,
        "replay_empty_final": replay + [("final", "")],
        "skip_free": [_calls(s) for s in steps if not {c["name"] for c in s} <= FREE] + final,
        "drop_last": replay[:-1] + final,
        "reorder": [("calls", list(reversed(turn[1]))) for turn in replay] + final,
        "split": [("calls", [call]) for turn in replay for call in turn[1]] + final,
        "duplicate": [turn for turn in replay for _ in (0, 1)] + final,
        "hallucinate_after": replay + [("calls", [("Location_to_Lat_Long", {"query": "Paris"}, False)])] + final,
    }
    if len(replay) > 1:
        merged = [("calls", replay[0][1] + replay[1][1])] + replay[2:]
        out["merge_first_two"] = merged + final
    target = rng.randrange(len(replay))
    call_index = rng.randrange(len(replay[target][1]))
    name, arguments, _ = replay[target][1][call_index]
    for variant in ("wrong_value", "missing_param", "extra_param", "unknown_fn", "bad_json"):
        script = copy.deepcopy(replay)
        calls = script[target][1]
        new_args = copy.deepcopy(arguments)
        new_name, bad = name, False
        if variant == "wrong_value" and new_args:
            key = rng.choice(sorted(new_args))
            new_args[key] = _perturb_value(new_args[key])
        elif variant == "missing_param" and new_args:
            new_args.pop(rng.choice(sorted(new_args)))
        elif variant == "extra_param":
            new_args["extra_param"] = "1"
        elif variant == "unknown_fn":
            new_name = "Not_A_Function"
        elif variant == "bad_json":
            bad = True
        calls[call_index] = (new_name, new_args, bad)
        out[variant] = script + final
    return out


class UpstreamModel:
    def __init__(self, script):
        self.script = list(script)
        self.messages = []

    def __call__(self, messages, tools=None):
        del tools
        self.messages = copy.deepcopy(messages) if not self.messages else self.messages
        kind, payload = self.script.pop(0) if self.script else ("final", "done")
        if kind == "final":
            return types.SimpleNamespace(tool_calls=None, content=payload)
        tool_calls = [
            types.SimpleNamespace(
                id=f"c{index}",
                function=types.SimpleNamespace(
                    name=replace_invalid_chars(name), arguments="{bad" if bad else json.dumps(arguments)
                ),
            )
            for index, (name, arguments, bad) in enumerate(payload)
        ]
        return types.SimpleNamespace(tool_calls=tool_calls, content=None)


class OurModel:
    def __init__(self, script):
        self.script = list(script)

    async def generate(self, messages, tools=None, tool_choice=None, config=None):
        del messages, tools, tool_choice, config
        kind, payload = self.script.pop(0) if self.script else ("final", "done")
        if kind == "final":
            return ModelOutput.from_content("scripted", payload)
        tool_calls = [
            ToolCall(
                id=f"c{index}",
                function=replace_invalid_chars(name),
                arguments={} if bad else copy.deepcopy(arguments),
                parse_error="bad json" if bad else None,
            )
            for index, (name, arguments, bad) in enumerate(payload)
        ]
        message = ChatMessageAssistant(content="", tool_calls=tool_calls)
        return ModelOutput(model="scripted", choices=[ChatCompletionChoice(message=message, stop_reason="tool_calls")])


def _run_upstream(ns, item, script, monkeypatch):
    monkeypatch.chdir(ns["root"])
    ns["FunctionCallGPT"] = lambda name: UpstreamModel(script)
    runner = ns["GPTRunner"](types.SimpleNamespace(model_name="scripted"), _Logger())
    return runner.run(copy.deepcopy(item))


def _run_ours(ns, item, script):
    exact = json.loads((ns["root"] / "utils" / "exact_match_values.json").read_text())

    async def judge(functions, history, predict, golden):
        del functions, history
        return shared_judge(predict, golden)

    comparer = CallComparer(exact, HashEmbedder(), judge)
    return asyncio.run(run_episode(copy.deepcopy(item), OurModel(script), comparer))


def _normal(message):
    if isinstance(message, dict) and message.get("error_type") == "decode_error":
        return {"error_type": "decode_error"}
    return message


def test_loop_matches_gpt_runner(upstream_ns, monkeypatch):
    compared = outcomes = 0
    seen: dict[str, int] = {}
    stages: dict[str, int] = {}
    for item in _rows():
        for name, script in scripts(item).items():
            convs, message, turn, correct = _run_upstream(upstream_ns, item, copy.deepcopy(script), monkeypatch)
            ours = _run_ours(upstream_ns, item, copy.deepcopy(script))
            label = f"{item['id']}:{name}"
            assert _normal(ours.message) == _normal(message), label
            assert ours.success_turn == turn, label
            assert ours.correct_calls == correct, label
            assert ours.gen_convs == convs, label
            compared += 1
            outcomes += ours.success
            key = "Success" if ours.success else str((ours.message if isinstance(ours.message, dict) else {"error_type": "list"}).get("error_type"))
            seen[key] = seen.get(key, 0) + 1
            for step in ours.trace:
                stages[step["stage"]] = stages.get(step["stage"], 0) + 1
    assert compared and outcomes
    assert {"Success", "stop_early", "decode_error"} <= set(seen)
    assert {"rule", "format_check"} <= set(stages)


def test_summarize_matches_basic_metric(upstream_ns, tmp_path):
    rng = random.Random(3)
    results = []
    rows = []
    for domain, size in dataset.DOMAIN_SIZES.items():
        for index in range(size):
            total = rng.randint(1, 8)
            correct = rng.randint(0, total)
            success = rng.random() < 0.4
            resp = None if rng.random() < 0.1 else {
                "complete": {"score": rng.choice([-2, -1, 0, 1, 2])},
                "correct": {"score": rng.choice([-1, 0, 1, 2])},
            }
            results.append(
                {
                    "id": f"{domain}-{index}",
                    "message": "Success." if success else {"error_type": "stop_early"},
                    "count_dict": {"success_turn_num": 0, "total_turn_num": 1, "correct_call_num": correct, "total_call_num": total},
                    "resp_eval": resp,
                }
            )
            rows.append(
                {
                    "domain": domain,
                    "success": 1.0 if success else 0.0,
                    "correct_calls": correct,
                    "total_calls": total,
                    "completeness": resp["complete"]["score"] if resp else None,
                    "correctness": resp["correct"]["score"] if resp else None,
                }
            )
    path = tmp_path / "result.jsonl"
    path.write_text("".join(json.dumps(result) + "\n" for result in results))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        upstream_ns["basic_metric"](str(path))
    lines = dict(line.split(": ", 1) for line in printed.getvalue().strip().splitlines())
    ours = metrics.summarize(rows)
    domain_success = ast.literal_eval(lines["Domain Success Rate"])
    domain_call = ast.literal_eval(lines["Domain Call Accuracy"])
    for domain in dataset.DOMAINS:
        assert ours[f"success/{domain}"] * 100 == pytest.approx(domain_success.get(domain, 0.0))
        assert ours[f"call_acc/{domain}"] * 100 == pytest.approx(domain_call[domain])
    assert ours["success"] * 100 == pytest.approx(float(lines["Overall Success Rate"]))
    assert ours["call_acc"] * 100 == pytest.approx(float(lines["Overall Call Accuracy"]))
    assert ours["completeness"] == pytest.approx(float(lines["Complete Score"]))
    assert ours["correctness"] == pytest.approx(float(lines["Correct Score"]))
