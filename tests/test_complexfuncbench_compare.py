"""Call matching, golden bookkeeping and judge parsing for ComplexFuncBench.

No model, network or upstream clone: the embedder is a trigram hash, the
judges are stubs, and the exact-match table is written here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from agentic_evals.tasks.complexfuncbench import compare, judges, runner
from agentic_evals.tasks.complexfuncbench.dataset import (
    complexfuncbench_dataset,
    golden_counts,
    load_records,
)
from agentic_evals.tasks.complexfuncbench.rapidapi import RapidAPI
from agentic_evals.tasks.complexfuncbench.solver import (
    replace_invalid_chars,
    tool_infos,
)
from agentic_evals.tasks.complexfuncbench.upstream import Template

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "complexfuncbench" / "sample.jsonl"


class HashEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vector = np.zeros(256)
            for index in range(len(text) - 2):
                vector[int(hashlib.md5(text[index : index + 3].encode()).hexdigest(), 16) % 256] += 1
            rows.append(vector / (np.linalg.norm(vector) or 1.0))
        return np.vstack(rows)


async def never(*args) -> bool:
    del args
    return False


FUNCTIONS = [
    {
        "name": "Search_Taxi",
        "description": "taxi",
        "parameters": {
            "type": "object",
            "properties": {
                "pick_up_place_id": {"type": "string", "description": ""},
                "pick_up_time": {"type": "string", "description": ""},
                "passengers": {"type": "number", "description": ""},
                "tags": {"type": "array", "description": "", "items": {"type": "string"}},
            },
            "required": ["pick_up_place_id"],
        },
    }
]


def test_fixture_rows_load():
    records = load_records(SAMPLE)
    assert set(records) == {"Cross-196", "Attraction-27", "Cross-179"}
    assert golden_counts(records["Cross-196"]["conversations"]) == (3, 4)
    dataset = complexfuncbench_dataset(domain="Cross", path=SAMPLE)
    assert {sample.id for sample in dataset} == {"Cross-196", "Cross-179"}
    assert dataset[0].metadata["domain"] == "Cross"
    with pytest.raises(ValueError):
        complexfuncbench_dataset(ids="Hotels-1", path=SAMPLE)


def test_format_check_messages():
    ok = {"name": "Search_Taxi", "arguments": {"pick_up_place_id": "x"}}
    assert compare.format_check(ok, FUNCTIONS) is True
    assert compare.format_check({"name": "Nope", "arguments": {}}, FUNCTIONS) == {
        "error": "Function Nope is not defined in the function list."
    }
    assert compare.format_check({"name": "Search_Taxi", "arguments": {}}, FUNCTIONS) == {
        "error": "Function Search_Taxi requires parameters ['pick_up_place_id'], but [] do not provide {'pick_up_place_id'}"
    }
    assert compare.format_check({"name": "Search_Taxi", "arguments": {"pick_up_place_id": "x", "z": 1}}, FUNCTIONS) == {
        "error": "Function Search_Taxi does not have parameters {'z'}"
    }
    assert compare.format_check({"name": "Search_Taxi", "arguments": {"pick_up_place_id": 3}}, FUNCTIONS) == {
        "error": "Parameter pick_up_place_id of function Search_Taxi should be a string, but <class 'int'> is provided."
    }
    assert compare.format_check({"name": "Search_Taxi", "arguments": {"pick_up_place_id": "x", "tags": "a"}}, FUNCTIONS) == {
        "error": "Parameter tags of function Search_Taxi should be an array, but <class 'str'> is provided."
    }
    assert compare.format_check({"name": "Search_Taxi", "arguments": {"pick_up_place_id": "x", "passengers": 2.5}}, FUNCTIONS) is True


def test_rule_and_value_checker():
    golden = {"name": "Search_Attractions", "arguments": {"id": "a", "categories_filter": "x, y", "page": "1"}}
    same_filter = {"name": "Search_Attractions", "arguments": {"id": "a", "categories_filter": "y,x", "page": "1"}}
    assert compare.rule_based(same_filter, golden)
    exact = {"Search_Attractions": ["id", "categories_filter"]}
    assert compare.value_checker(same_filter, golden, exact) == (True, "")
    wrong = {"name": "Search_Attractions", "arguments": {"id": "b", "categories_filter": "x,y"}}
    assert compare.value_checker(wrong, golden, exact)[1]["error_type"] == "value_error"
    missing = {"name": "Search_Attractions", "arguments": {"categories_filter": "x,y"}}
    assert compare.value_checker(missing, golden, exact)[1] == {
        "error_type": "param_missing",
        "content": "Missing parameter id in prediction.",
    }
    assert compare.value_checker({"name": "Other", "arguments": {}}, golden, exact)[1]["error_type"] == "func_error"
    # page is not an exact-match parameter: value_checker passes, get_error_message names it.
    off_page = {"name": "Search_Attractions", "arguments": {"id": "a", "categories_filter": "x, y", "page": "2"}}
    assert compare.value_checker(off_page, golden, exact) == (True, "")
    assert compare.error_message(off_page, golden)["content"] == "Parameter page value do not equal to golden."
    extra = {"name": "Search_Attractions", "arguments": {**golden["arguments"], "q": 1}}
    assert compare.error_message(extra, golden)["error_type"] == "param_hallucination"


def test_mapping_uses_free_functions_and_hungarian():
    rows = load_records(SAMPLE)
    convs = rows["Cross-196"]["conversations"]
    comparer = compare.CallComparer({}, HashEmbedder(), never)
    comparer.add_free_function(convs)
    assert len(comparer.free_functions) == 2
    taxi = convs[3]["function_call"][0]
    golden = [{"name": "Search_Taxi", "arguments": {"pick_up_place_id": "p", "pick_up_time": "11:00"}}]
    predict = [taxi, {"name": "Search_Taxi", "arguments": {"pick_up_time": "11:00", "pick_up_place_id": "q"}}]
    matches = asyncio.run(comparer.mapping_call(predict, golden, ["OBS"]))
    assert matches[0]["golden_obs"] == convs[4]["content"][0]
    assert comparer.free_functions[json.dumps(taxi)]["called"] is True
    assert matches[1]["golden_obs"] == "OBS" and matches[1]["idx"] == 1
    # Sorted in place, as upstream.
    assert list(golden[0]["arguments"]) == ["pick_up_place_id", "pick_up_time"]


def test_compare_turn_stages():
    exact = {"Search_Taxi": ["pick_up_place_id"]}

    async def yes(*args):
        del args
        return True

    golden = [{"name": "Search_Taxi", "arguments": {"pick_up_place_id": "p", "pick_up_time": "11:00"}}]
    for judge, expect in ((never, False), (yes, True)):
        comparer = compare.CallComparer(exact, HashEmbedder(), judge)
        predict = [{"name": "Search_Taxi", "arguments": {"pick_up_place_id": "p", "pick_up_time": "11 AM"}}]
        errors, success, matched, format_error = asyncio.run(
            comparer.compare_turn_prediction(FUNCTIONS, [], predict, [dict(golden[0])], ["OBS"])
        )
        assert bool(success) is expect
        assert comparer.trace[-1]["stage"] == ("llm" if expect else "none")
        if not expect:
            assert errors == [{"error_type": "value_error", "content": "Parameter pick_up_time value do not equal to golden."}]


def test_golden_tracker_quirks():
    convs = load_records(SAMPLE)["Cross-196"]["conversations"]
    tracker = runner.GoldenTracker(convs)
    assert tracker.turn_id == 0 and [c["name"] for c in tracker.golden_fcs] == ["Get_Popular_Attraction_Near_By"]
    tracker.process_matches([tracker.golden_fcs[0]], {})
    # Step 1 is two free lookups, so step 2 is appended at once.
    assert tracker.turn_id == 2
    assert [c["name"] for c in tracker.golden_fcs] == ["Taxi_Search_Location", "Taxi_Search_Location", "Search_Taxi"]
    tracker.process_matches([tracker.golden_fcs[2]], {})
    # Two optional lookups left: the drop loop removes one of them while iterating.
    message, turn = tracker.finish(None)
    assert message == {"error_type": "stop_early", "content": "Stop early."}
    assert turn == 1
    # The attraction lookup step is optional, so Attraction-27 starts with both steps.
    tracker = runner.GoldenTracker(load_records(SAMPLE)["Attraction-27"]["conversations"])
    assert tracker.turn_id == 1 and len(tracker.golden_fcs) == 2


def test_tool_names_round_trip():
    assert replace_invalid_chars("Get_Hotel_Reviews(Tips)_Sort_Option") == "Get_Hotel_Reviews-Tips-_Sort_Option"
    rows = load_records(SAMPLE)
    infos, back = tool_infos(rows["Cross-196"]["functions"])
    assert {info.name for info in infos} == set(back)
    assert all(back[name] == name for name in back)


def test_decode_json_matches_upstream_strip():
    assert judges.decode_json('```json\n{"is_equal": True}\n```') == {"is_equal": True}
    assert judges.decode_json('```JSON\n{"score": 2, "reason": "ok"}\n```') == {"score": 2, "reason": "ok"}
    assert judges.decode_json("no json") is None
    # strip removes characters, not a prefix: a bare "json" label goes too.
    assert judges.decode_json('json\n{"a": 1}') == {"a": 1}


def test_template_fill():
    template = Template(template="a [args1] b [args2] [args1]", args_order=("x", "y"))
    assert template.fill(x="1", y=2) == "a 1 b 2 1"


def test_rapidapi_matches_like_requests():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": True, "timestamp": 1, "data": {"id": request.url.params.get("id")}})

    info = {"host": "h", "path_params": [], "name_to_url": {"F": "https://h/api/f"}}

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            api = RapidAPI(info, "k", client=client)
            same = await api.responses_match(
                {"name": "F", "arguments": {"id": "1", "flag": True}}, {"name": "F", "arguments": {"id": "1"}}
            )
            different = await api.responses_match({"name": "F", "arguments": {"id": "1"}}, {"name": "F", "arguments": {"id": "2"}})
            return same, different

    assert asyncio.run(run()) == (True, False)
    assert seen[0].url.params.get("flag") == "True"
    assert seen[0].headers["X-RapidAPI-Key"] == "k"
