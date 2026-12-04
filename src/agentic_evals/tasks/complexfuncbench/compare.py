"""Multi-dimensional call matching, reimplemented from ``utils/compare_method.py``.

Zhong et al. 2025, arXiv:2501.10132, Section 3.1 and Appendix B.2. The
released code (zai-org/ComplexFuncBench at the pinned ``rev``, no license) is
reimplemented here, not copied. Behaviour follows that code, including the
parts that matter for the counts:

- Predicted and golden calls are mapped first by exact equality, then by the
  Hungarian assignment on bge-large-en-v1.5 similarities of
  ``json.dumps(call, ensure_ascii=False)``. A predicted free function
  (location lookups) that equals no golden call is accepted with its annotated
  response and marked called.
- Each mapped pair passes ``format_check`` against the function schema, then
  rule match, then ``value_checker`` on the exact-match parameters, then the
  response match (RapidAPI, optional), then the LLM match.
- ``mapping_call`` sorts the argument keys of the golden list in place, and
  ``remove_called_fc`` pops from it in place. The runner passes its own golden
  list, as upstream does.

The response match calls the live booking-com15 API on both calls and compares
the replies. Upstream reads ``RAPID_API_KEY``; without one every request fails
and that match is always false. ``response_matcher=None`` is that case.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

FREE_FUNCTIONS = (
    "Location_to_Lat_Long",
    "Search_Hotel_Destination",
    "Search_Attraction_Location",
    "Search_Car_Location",
    "Search_Flight_Location",
    "Taxi_Search_Location",
)

Call = dict[str, Any]


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


ResponseMatcher = Callable[[Call, Call], Awaitable[bool]]
CallJudge = Callable[[list[dict[str, Any]], list[dict[str, Any]], Call, Call], Awaitable[bool | None]]


def _type_error(param: str, function: str, kind: str, value: Any) -> dict[str, str]:
    article = "an" if kind == "array" else "a"
    return {"error": f"Parameter {param} of function {function} should be {article} {kind}, but {type(value)} is provided."}


def format_check(call: Call, functions: list[dict[str, Any]]) -> dict[str, str] | bool:
    """``True`` when the call fits its schema, else the error upstream returns to the model."""
    by_name = {function["name"]: function for function in functions}
    if call["name"] not in by_name:
        return {"error": f"Function {call['name']} is not defined in the function list."}
    function = by_name[call["name"]]
    name = function["name"]
    required = function["parameters"]["required"]
    properties = function["parameters"]["properties"]
    given = call["arguments"].keys()
    if not set(required).issubset(set(given)):
        missing = set(required) - set(given)
        return {"error": f"Function {name} requires parameters {required}, but {list(given)} do not provide {missing}"}
    if not set(given).issubset(set(properties.keys())):
        extra = set(given) - set(properties.keys())
        return {"error": f"Function {name} does not have parameters {extra}"}
    for param, value in call["arguments"].items():
        kind = properties[param]["type"]
        if kind == "string" and not isinstance(value, str):
            return _type_error(param, name, kind, value)
        if kind == "number" and not isinstance(value, int | float):
            return _type_error(param, name, kind, value)
        if kind == "boolean" and not isinstance(value, bool):
            return _type_error(param, name, kind, value)
        if kind == "array" and not isinstance(value, list):
            return _type_error(param, name, kind, value)
    return True


def _filter_set(value: str) -> set[str]:
    return {part.strip() for part in value.split(",")}


def rule_based(predict: Call, golden: Call) -> bool:
    if predict["name"] != golden["name"]:
        return False
    if sorted(predict["arguments"].keys()) != sorted(golden["arguments"].keys()):
        return False
    for key, value in predict["arguments"].items():
        if key == "categories_filter" and _filter_set(value) == _filter_set(golden["arguments"][key]):
            continue
        if value != golden["arguments"][key]:
            return False
    return True


def value_checker(predict: Call, golden: Call, exact_match: dict[str, list[str]]) -> tuple[bool, dict[str, str] | str]:
    if predict["name"] != golden["name"]:
        return False, {"error_type": "func_error", "content": "Do not call the correct function."}
    checked = exact_match[predict["name"]]
    for key, value in golden["arguments"].items():
        if key not in checked:
            continue
        if key not in predict["arguments"]:
            return False, {"error_type": "param_missing", "content": f"Missing parameter {key} in prediction."}
        if key != "categories_filter" and predict["arguments"][key] != value:
            return False, {"error_type": "value_error", "content": f"Parameter {key} value is not correct in prediction."}
        if key == "categories_filter" and _filter_set(value) != _filter_set(predict["arguments"][key]):
            return False, {"error_type": "value_error", "content": f"Parameter {key} value is not correct in prediction."}
    return True, ""


def error_message(predict: Call, golden: Call) -> dict[str, str] | None:
    """``get_error_message``: the first missing or unequal golden parameter, then a hallucinated one."""
    for key, value in golden["arguments"].items():
        if key not in predict["arguments"]:
            return {"error_type": "param_missing", "content": f"Missing parameter {key} in prediction."}
        if value != predict["arguments"][key]:
            return {"error_type": "value_error", "content": f"Parameter {key} value do not equal to golden."}
    for key in predict["arguments"]:
        if key not in golden["arguments"]:
            return {"error_type": "param_hallucination", "content": f"Parameter {key} is hallucinated."}
    return None


def _sort_arguments(calls: list[Call]) -> None:
    for call in calls:
        call["arguments"] = {key: call["arguments"][key] for key in sorted(call["arguments"])}


class CallComparer:
    """State and matching for one sample (upstream builds one ``CompareFC`` per example)."""

    def __init__(
        self,
        exact_match: dict[str, list[str]],
        embedder: Embedder,
        call_judge: CallJudge,
        response_matcher: ResponseMatcher | None = None,
    ) -> None:
        self.exact_match = exact_match
        self.embedder = embedder
        self.call_judge = call_judge
        self.response_matcher = response_matcher
        self.free_functions: dict[str, dict[str, Any]] = {}
        self.error_message: list[dict[str, str] | None] = []
        # Which stage accepted or rejected each mapped pair, for the log.
        self.trace: list[dict[str, Any]] = []

    def add_free_function(self, conversations: list[dict[str, Any]]) -> None:
        self.free_functions = {}
        for index, turn in enumerate(conversations):
            for position, call in enumerate(turn.get("function_call", [])):
                key = json.dumps(call)
                if call["name"] in FREE_FUNCTIONS and key not in self.free_functions:
                    self.free_functions[key] = {"called": False, "obs": conversations[index + 1]["content"][position]}

    def _called(self, call: Call) -> bool:
        entry = self.free_functions.get(json.dumps(call))
        return bool(entry and entry["called"] is True)

    def remove_called_fc(self, golden: list[Call], golden_obs: list[Any]) -> None:
        drop = [golden.index(call) for call in golden if self._called(call)]
        for index in sorted(drop, reverse=True):
            golden.pop(index)
            golden_obs.pop(index)

    async def _embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(await asyncio.to_thread(self.embedder.encode, texts))

    async def mapping_call(self, predict: list[Call], golden: list[Call], golden_obs: list[Any]) -> list[dict[str, Any]]:
        _sort_arguments(predict)
        _sort_arguments(golden)
        matches: list[dict[str, Any]] = []
        left_pred: list[tuple[int, Call]] = []
        used: set[int] = set()
        for p_index, p_call in enumerate(predict):
            found = False
            for g_index, g_call in enumerate(golden):
                if g_index in used:
                    continue
                if p_call == g_call:
                    matches.append({"idx": p_index, "pred_call": p_call, "golden_call": g_call, "golden_obs": golden_obs[g_index]})
                    used.add(g_index)
                    found = True
                    break
                key = json.dumps(p_call)
                if key in self.free_functions:
                    matches.append(
                        {"idx": p_index, "pred_call": p_call, "golden_call": p_call, "golden_obs": self.free_functions[key]["obs"]}
                    )
                    self.free_functions[key]["called"] = True
                    found = True
                    break
            if not found:
                left_pred.append((p_index, p_call))
        left_gold = [(g_index, g_call) for g_index, g_call in enumerate(golden) if g_index not in used]
        if not left_pred or not left_gold:
            return matches
        pred_embed = await self._embed([json.dumps(call, ensure_ascii=False) for _, call in left_pred])
        gold_embed = await self._embed([json.dumps(call, ensure_ascii=False) for _, call in left_gold])
        rows, cols = linear_sum_assignment(-(pred_embed @ gold_embed.T))
        for row, col in zip(rows, cols, strict=True):
            p_index, p_call = left_pred[row]
            g_index, g_call = left_gold[col]
            matches.append({"idx": p_index, "pred_call": p_call, "golden_call": g_call, "golden_obs": golden_obs[g_index]})
        return matches

    async def response_based(self, predict: Call, golden: Call) -> bool:
        if self.response_matcher is None:
            return False
        return await self.response_matcher(predict, golden)

    async def compare_single_call(
        self, functions: list[dict[str, Any]], history: list[dict[str, Any]], predict: Call, golden: Call
    ) -> tuple[bool, dict[str, str] | None, str]:
        """``(is_match, error, stage)``. Stage is rule, value_checker, response, llm or none."""
        if rule_based(predict, golden):
            return True, None, "rule"
        valid, message = value_checker(predict, golden, self.exact_match)
        if not valid:
            assert isinstance(message, dict)
            return False, message, "value_checker"
        if await self.response_based(predict, golden):
            return True, None, "response"
        if await self.call_judge(functions, history, predict, golden):
            return True, None, "llm"
        return False, None, "none"

    async def compare_turn_prediction(
        self,
        functions: list[dict[str, Any]],
        history: list[dict[str, Any]],
        predict: list[Call],
        golden: list[Call],
        golden_obs: list[Any],
    ) -> tuple[list[dict[str, str] | None], dict[int, Any], list[Call], dict[int, Any]]:
        """``(error_message, success_map, success_matched, format_error)`` for one model turn."""
        self.error_message = []
        self.remove_called_fc(golden, golden_obs)
        if not golden:
            # Upstream raises NotImplementedError here; the runner never reaches it
            # because it stops when the golden list is empty.
            raise RuntimeError("compare_turn_prediction called with no golden calls left")
        format_error: dict[int, Any] = {}
        success_map: dict[int, Any] = {}
        success_matched: list[Call] = []
        for item in await self.mapping_call(predict, golden, golden_obs):
            checked = format_check(item["pred_call"], functions)
            if checked is not True:
                format_error[item["idx"]] = checked
                self.trace.append({"pred": item["pred_call"], "golden": item["golden_call"], "stage": "format_check", "match": False})
                continue
            matched, message, stage = await self.compare_single_call(functions, history, item["pred_call"], item["golden_call"])
            self.trace.append({"pred": item["pred_call"], "golden": item["golden_call"], "stage": stage, "match": matched})
            if matched:
                success_map[item["idx"]] = item["golden_obs"]
                success_matched.append(item["golden_call"])
            else:
                self.error_message.append(message or error_message(item["pred_call"], item["golden_call"]))
        return self.error_message, success_map, success_matched, format_error
