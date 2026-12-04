"""Golden-call bookkeeping, reimplemented from ``runner/base_runner.py``.

Zhong et al. 2025, arXiv:2501.10132, Appendix B.2 (Algorithm 1). The golden
list starts as the first annotated step. Each matched call is removed with its
annotated response, and a step with any match appends the next annotated step.
A step made only of free functions (location lookups, or ``Search_Hotels``
with ``search_type == "hotel"``) is optional and the next step is appended
straight away. An empty list counts as all-free, so emptying it appends the
next step too.

``finish`` is ``return_result``: an error ends the sample with that error;
otherwise optional calls are dropped from what is left, and anything still
pending is ``stop_early``. The success turn is the first annotated step that
still holds a pending call. Upstream quirks are kept on purpose: the drop loop
removes while iterating, and an error list left by the last compared turn
fails the sample even when the final answer comes after a complete trajectory.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from agentic_evals.tasks.complexfuncbench.compare import FREE_FUNCTIONS

UNEXPECTED_CALL_RESPONSE = {
    "api_status": True,
    "content": "There is a problem with your api call, please double-check for possible problems.",
}
SUCCESS = "Success."
OPTIONAL_AT_END = (
    "Search_Hotel_Destination",
    "Search_Attraction_Location",
    "Search_Car_Location",
    "Search_Flight_Location",
    "Taxi_Search_Location",
)


def _hotel_search(call: dict[str, Any]) -> bool:
    return call["name"] == "Search_Hotels" and call["arguments"]["search_type"] == "hotel"


def only_free_function(calls: list[dict[str, Any]]) -> bool:
    if any(_hotel_search(call) for call in calls):
        return True
    return {call["name"] for call in calls}.issubset(set(FREE_FUNCTIONS))


class GoldenTracker:
    def __init__(self, conversations: list[dict[str, Any]]) -> None:
        self.fc_chain: list[list[dict[str, Any]]] = []
        self.obs_chain: list[list[Any]] = []
        for turn in conversations:
            if "function_call" in turn:
                self.fc_chain.append(turn["function_call"])
            elif turn["role"] == "observation":
                self.obs_chain.append(turn["content"])
        if len(self.fc_chain) != len(self.obs_chain):
            raise ValueError("function call and observation length mismatch.")
        self.turn_id = 0
        self.correct_count = 0
        self.golden_fcs = copy.deepcopy(self.fc_chain[0])
        self.golden_obs = copy.deepcopy(self.obs_chain[0])
        if only_free_function(self.golden_fcs):
            self.update_current_golden()

    def update_current_golden(self) -> None:
        self.turn_id += 1
        if self.turn_id < len(self.fc_chain):
            self.golden_fcs.extend(copy.deepcopy(self.fc_chain[self.turn_id]))
            self.golden_obs.extend(copy.deepcopy(self.obs_chain[self.turn_id]))

    def success_turn(self) -> int:
        pending = [index for index, step in enumerate(self.fc_chain) for call in self.golden_fcs if call in step]
        return min(pending) if pending else len(self.fc_chain)

    def finish(self, error: Any = None) -> tuple[Any, int]:
        """``(message, success_turn)``. The message is ``"Success."`` or the error."""
        if error:
            return error, self.success_turn()
        if self.golden_fcs:
            for call in self.golden_fcs:  # upstream removes while iterating; kept
                if _hotel_search(call):
                    self.golden_fcs.remove(call)
                if call["name"] in OPTIONAL_AT_END:
                    self.golden_fcs.remove(call)
        if self.turn_id < len(self.fc_chain) or self.golden_fcs:
            return self.finish({"error_type": "stop_early", "content": "Stop early."})
        return SUCCESS, len(self.fc_chain)

    def process_matches(self, matched: list[dict[str, Any]], free_functions: dict[str, dict[str, Any]]) -> None:
        for call in matched:
            if call in self.golden_fcs:
                self.golden_obs.pop(self.golden_fcs.index(call))
                self.golden_fcs.remove(call)
        if matched:
            self.update_current_golden()
        for key, entry in free_functions.items():
            call = json.loads(key)
            if entry["called"] == True and call in self.golden_fcs:
                self.golden_obs.pop(self.golden_fcs.index(call))
                self.golden_fcs.remove(call)
        if only_free_function(self.golden_fcs):
            self.update_current_golden()
