"""Upstream GeoNatureAgent agent loop as an Inspect solver.

Port of ``run_agent`` in ``api/agent/agent.py`` and of the message handling of
``LiteLLMClient`` in ``geoagentbench/llm_client.py``
(github.com/gabrielireland/GeoNatureAgent_Benchmark at
6576859ac424ff4bfe4b0588313f40becec4f76e, Apache-2.0; arXiv:2606.12821,
Section 3.2 "Agent Architecture" and Section 4.1 "Experimental Setup").
Model calls go through Inspect's ``generate``; the 16 tools run in process
through the vendored ``execute_tool`` dispatcher.

Kept from upstream:

- v3 system prompt; ``tools.json``; ``MAX_TOOL_ROUNDS`` 10. ``max_tokens``
  defaults to the paper's 4096; upstream ``agent.py`` passed 2048 to
  ``create_message``, so the published runs were capped at 2048 (PORTING.md).
- ``session_history`` prepended (the runner saves it in the session store,
  ``run_agent`` reads it back; ``_trim_messages`` keeps the last 8 user turns).
- ``sanitize_input`` on the question, ``detect_language`` for fallbacks,
  ``sanitize_output`` on the answer, the empty-answer summary and the
  exhausted-rounds fallback.
- lookups run first, one by one, and set the AOI; ``analyze_area`` gets the
  AOI injected exactly as upstream does; other tools run concurrently (at most
  4) when more than one is called; results keep call order.
- frontend actions (``show_province_boundary``, ``fly_to_bounds``,
  ``toggle_layer``, ``report``, ``crop_to_provinces``), ``chart_urls``,
  ``tools_used``, ``usage`` with ``rounds``.
- the LiteLLM client's response normalisation, used by every published model
  except Claude: ``tool_use`` when the reply has tool calls, otherwise
  ``end_turn`` (the ``max_tokens`` continuation branch of ``run_agent`` is not
  reachable on that client); tool calls written as text in
  ``<|python_start|>f(k=v)<|python_end|>`` or a Gemma ```` ```tool_code ````
  block are parsed; arguments that are not valid JSON make the case an error.
- the runner's per-case timeout (300 s) and its error record: a timeout or an
  exception gives ``answer`` None and ``error`` set, scored as ``agent_error``.

The output dict is stored in the sample store under ``AGENT_OUTPUT_KEY`` and
scored by ``scorers.py``.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    GenerateConfig,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall, ToolInfo, ToolParams
from inspect_ai.util import LimitExceededError

logger = logging.getLogger(__name__)

AGENT_OUTPUT_KEY = "geonatureagent:agent_output"

VENDOR = Path(__file__).resolve().parent / "vendor"
PROMPT_PATH = VENDOR / "agent" / "prompts" / "v3.md"
TOOLS_PATH = VENDOR / "agent" / "tools" / "tools.json"

# api/agent/agent.py
MAX_TOOL_ROUNDS = 10
# arXiv:2606.12821 Section 4.1 and the experiment YAMLs. agent.py sent 2048.
MAX_TOKENS = 4096
# geoagentbench/runner.py run_single_case
CASE_TIMEOUT_SEC = 300
# Experiment YAMLs (sampling.seeds) and arXiv:2606.12821 Section 4.2.
PAPER_SEEDS = (42, 1337, 2024)
# api/agent/session.py
SESSION_MAX_TURNS = 8
# agent.py: ThreadPoolExecutor(max_workers=4) for independent tools.
PARALLEL_WORKERS = 4

# pyplot is not thread safe; upstream ran one case per process.
_CHART_LOCK = threading.Lock()


def load_system_prompt() -> str:
    """``_load_prompt('v3')``: the file contents, stripped."""
    return PROMPT_PATH.read_text(encoding="utf-8").strip()


def load_tool_schemas() -> list[dict[str, Any]]:
    return json.loads(TOOLS_PATH.read_text(encoding="utf-8"))


def tool_infos(schemas: Sequence[dict[str, Any]] | None = None) -> list[ToolInfo]:
    """``tools.json`` as Inspect tool definitions.

    ``ToolParams`` defaults ``additionalProperties`` to false; upstream's
    schemas leave it out, which JSON Schema reads as true.
    """
    infos = []
    for tool in schemas or load_tool_schemas():
        params = ToolParams.model_validate({**tool.get("input_schema", {}), "additionalProperties": True})
        infos.append(ToolInfo(name=tool["name"], description=tool.get("description", ""), parameters=params))
    return infos


# ---------------------------------------------------------------------------
# geoagentbench/llm_client.py (LiteLLMClient), ported
# ---------------------------------------------------------------------------

_TOOL_NAMES = {
    "list_layers", "get_legend", "analyze_area", "get_layer_bounds",
    "lookup_province", "lookup_municipality", "compare_areas", "find_top_n",
    "generate_chart", "analyze_multi_layer", "toggle_layer", "query_erosion_stats",
    "create_buffer", "select_features_by_spatial_relationship", "get_centroids",
    "reject_task",
}
_TOOL_ALIASES = {
    "analysis": "analyze_area", "analyze": "analyze_area",
    "analyze_raster": "analyze_area", "analyze_layer": "analyze_area",
    "province_lookup": "lookup_province", "lookup_province_by_name": "lookup_province",
    "municipality_lookup": "lookup_municipality",
    "compare": "compare_areas", "compare_area": "compare_areas",
    "top_n": "find_top_n", "rank": "find_top_n", "ranking": "find_top_n",
    "chart": "generate_chart", "legend": "get_legend", "layers": "list_layers",
    "reject": "reject_task",
}


def _canonical_tool(raw_name: str) -> str | None:
    """Map a model-emitted call name to a real tool name, or None if unknown."""
    n = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    n = re.sub(r"[^a-z0-9_]", "", n)
    if n in _TOOL_NAMES:
        return n
    return _TOOL_ALIASES.get(n)


def parse_tool_code_calls(text: str) -> list[dict[str, Any]]:
    """Tool calls from Gemma-style ```tool_code ... ``` blocks (keyword args only)."""
    parsed = []
    for block in re.findall(r"```tool_code(.*?)```", text, re.DOTALL):
        for m in re.finditer(r"([A-Za-z][A-Za-z0-9_ .\-]*?)\s*\(([^()]*)\)", block, re.DOTALL):
            canon = _canonical_tool(m.group(1))
            if not canon:
                continue
            args_str = m.group(2).strip()
            try:
                tree = ast.parse(f"_f({args_str})", mode="eval")
                args = {kw.arg: ast.literal_eval(kw.value) for kw in tree.body.keywords if kw.arg}  # type: ignore[attr-defined]
            except Exception:
                args = {}
            parsed.append({"name": canon, "input": args})
    return parsed


def parse_python_tool_calls(text: str) -> list[dict[str, Any]]:
    """Tool calls from ``<|python_start|>func(k=v, ...)<|python_end|>`` (Llama 4)."""
    pattern = r"<\|python_start\|>\s*(.+?)\s*<\|python_end\|>"
    parsed = []
    for match in re.findall(pattern, text, re.DOTALL):
        call_match = re.match(r"(\w+)\s*\((.+)\)\s*$", match.strip(), re.DOTALL)
        if not call_match:
            continue
        func_name = call_match.group(1)
        args_str = call_match.group(2)
        try:
            tree = ast.parse(f"_f({args_str})", mode="eval")
            args = {kw.arg: ast.literal_eval(kw.value) for kw in tree.body.keywords}  # type: ignore[attr-defined]
        except Exception:
            args = {}
        parsed.append({"name": func_name, "input": args})
    return parsed


def normalize_response(output: ModelOutput) -> tuple[list[dict[str, Any]], str, int, int]:
    """``LiteLLMClient._normalize_response`` on an Inspect ``ModelOutput``.

    Returns Anthropic-style content blocks, the stop reason (``tool_use`` or
    ``end_turn``), input tokens and output tokens. Input tokens are the
    provider's ``prompt_tokens``: Inspect subtracts cached prompt tokens from
    ``input_tokens``, so they are added back.
    """
    message = output.message
    text = message.text
    content: list[dict[str, Any]] = []
    stop_reason = "end_turn"
    if text:
        content.append({"type": "text", "text": text})
    if message.tool_calls:
        stop_reason = "tool_use"
        for tc in message.tool_calls:
            if tc.parse_error:
                # upstream: json.loads(tc.function.arguments) raises -> case error
                raise ValueError(f"Invalid JSON arguments for tool '{tc.function}': {tc.parse_error}")
            content.append({"type": "tool_use", "id": tc.id, "name": tc.function, "input": tc.arguments})
    elif text and ("<|python_start|>" in text or "```tool_code" in text):
        parsed_calls = parse_python_tool_calls(text)
        if "```tool_code" in text:
            parsed_calls = parsed_calls + parse_tool_code_calls(text)
        if parsed_calls:
            stop_reason = "tool_use"
            for pc in parsed_calls:
                content.append(
                    {"type": "tool_use", "id": f"call_{uuid.uuid4().hex[:12]}", "name": pc["name"], "input": pc["input"]}
                )
    usage = output.usage
    input_tokens = output_tokens = 0
    if usage is not None:
        input_tokens = (usage.input_tokens or 0) + (usage.input_tokens_cache_read or 0) + (usage.input_tokens_cache_write or 0)
        output_tokens = usage.output_tokens or 0
    return content, stop_reason, input_tokens, output_tokens


def convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``LiteLLMClient._convert_messages``: Anthropic format to OpenAI format."""
    converted: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            converted.append(msg)
        elif isinstance(content, list):
            text_parts, tool_calls, tool_results = [], [], []
            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block["text"])
                elif btype == "tool_use":
                    tool_calls.append(block)
                elif btype == "tool_result":
                    tool_results.append(block)
                else:
                    text_parts.append(str(block))
            if tool_results:
                for tr in tool_results:
                    converted.append(
                        {"role": "tool", "tool_call_id": tr.get("tool_use_id", ""), "content": tr.get("content", "")}
                    )
            elif tool_calls:
                converted.append(
                    {
                        "role": "assistant",
                        "content": " ".join(text_parts) if text_parts else None,
                        "tool_calls": [
                            {
                                "id": tc.get("id", ""),
                                "type": "function",
                                "function": {"name": tc.get("name", ""), "arguments": json.dumps(tc.get("input", {}))},
                            }
                            for tc in tool_calls
                        ],
                    }
                )
            else:
                converted.append({"role": msg["role"], "content": " ".join(text_parts) if text_parts else ""})
        else:
            converted.append(msg)
    return converted


def to_inspect_messages(system: str, messages: list[dict[str, Any]]) -> list[ChatMessage]:
    """System prompt plus ``convert_messages(messages)`` as Inspect messages."""
    out: list[ChatMessage] = [ChatMessageSystem(content=system)]
    names: dict[str, str] = {}
    for m in convert_messages(messages):
        role = m.get("role")
        if role == "user":
            out.append(ChatMessageUser(content=m.get("content") or ""))
        elif role == "assistant":
            calls = []
            for tc in m.get("tool_calls") or []:
                names[tc["id"]] = tc["function"]["name"]
                calls.append(
                    ToolCall(id=tc["id"], function=tc["function"]["name"], arguments=json.loads(tc["function"]["arguments"]))
                )
            out.append(ChatMessageAssistant(content=m.get("content") or "", tool_calls=calls or None))
        elif role == "tool":
            content = m.get("content", "")
            out.append(
                ChatMessageTool(
                    content=content if isinstance(content, str) else json.dumps(content),
                    tool_call_id=m.get("tool_call_id", ""),
                    function=names.get(m.get("tool_call_id", "")),
                )
            )
        else:
            raise ValueError(f"unexpected message role {role!r}")
    return out


def trim_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``SessionStore._trim_messages``: keep the last 8 user-initiated turns."""
    user_turn_indices = [
        i for i, msg in enumerate(messages) if msg.get("role") == "user" and isinstance(msg.get("content"), str)
    ]
    if len(user_turn_indices) <= SESSION_MAX_TURNS:
        return messages
    return messages[user_turn_indices[-SESSION_MAX_TURNS]:]


# ---------------------------------------------------------------------------
# api/agent/agent.py, ported
# ---------------------------------------------------------------------------


def _process_tool_result(
    name: str,
    tool_input: dict[str, Any],
    result_str: str,
    analysis_results: list[dict[str, Any]],
    actions: list[dict[str, Any]],
    tools_used: list[dict[str, Any]],
    current_province_name: str | None,
    last_analyzed_layer_ref: list[Any],
    chart_urls: list[str],
) -> None:
    if name == "generate_chart":
        try:
            parsed = json.loads(result_str)
            if "gcs_uri" in parsed:
                chart_urls.append(parsed["gcs_uri"])
        except (json.JSONDecodeError, TypeError):
            pass

    if name == "analyze_area":
        try:
            parsed = json.loads(result_str)
            label = tool_input.get("_province_name") or current_province_name or f"Area {len(analysis_results) + 1}"
            analysis_results.append(
                {
                    "label": label,
                    "result": parsed,
                    "tool_input": {
                        "indicator": tool_input.get("indicator", ""),
                        "year": tool_input.get("year", ""),
                        "season": tool_input.get("season", ""),
                    },
                }
            )
        except (json.JSONDecodeError, TypeError):
            pass
        analyzed_indicator = tool_input.get("indicator", "")
        if analyzed_indicator:
            last_analyzed_layer_ref[0] = {
                "indicator": analyzed_indicator,
                "year": tool_input.get("year", ""),
                "season": tool_input.get("season", ""),
            }

    if name == "toggle_layer":
        try:
            parsed = json.loads(result_str)
            if "error" not in parsed:
                actions.append(
                    {
                        "type": "toggle_layer",
                        "indicator": parsed["indicator"],
                        "year": parsed.get("year", ""),
                        "season": parsed.get("season", ""),
                        "visible": parsed.get("visible", True),
                        "display_name": parsed.get("display_name", ""),
                        "bounds": parsed.get("bounds"),
                    }
                )
        except (json.JSONDecodeError, TypeError):
            pass

    tools_used.append({"tool": name, "input": tool_input})


class ToolRuntime:
    """The vendored tool layer: dispatcher, layer catalog and lookups."""

    def __init__(self, data_root: Path | None = None) -> None:
        from agentic_evals.paths import GEONATUREAGENT_DATA
        from agentic_evals.tasks.geonatureagent.vendor import admin_manager
        from agentic_evals.tasks.geonatureagent.vendor.agent import (
            charts,
            provinces,
            security,
        )
        from agentic_evals.tasks.geonatureagent.vendor.agent.tools import (
            execute_tool,
            executors,
        )
        from agentic_evals.tasks.geonatureagent.vendor.cache_manager import LayerCatalog

        self.cache_manager = LayerCatalog(config_dir=VENDOR, local_dev_root=data_root or GEONATUREAGENT_DATA)
        self._execute_tool = execute_tool
        self.executors = executors
        self.provinces = provinces
        self.admin_manager = admin_manager
        self.security = security
        self.charts = charts

    def execute(self, name: str, tool_input: dict[str, Any]) -> str:
        if name == "generate_chart":
            with _CHART_LOCK:
                return self._execute_tool(name, tool_input, self.cache_manager, None)
        return self._execute_tool(name, tool_input, self.cache_manager, None)


def error_output(error: str) -> dict[str, Any]:
    """``run_single_case``'s record for a case that timed out or raised."""
    return {
        "error": error,
        "answer": None,
        "full_answer": "",
        "tools_used": [],
        "actions": [],
        "usage": {},
        "chart_urls": [],
        "conversation_trace": [],
        "analysis_results": [],
    }


def compact_record(output: dict[str, Any]) -> dict[str, Any]:
    """The agent output as stored in the sample store.

    Scoring reads tool names, action types, ``chart_urls``, ``usage``, the
    answer and the error. Geometries (an injected ``aoi``, action ``geojson``)
    are replaced by their type, and the conversation is left to
    ``state.messages``, so the ``.eval`` log does not carry province polygons.
    """
    record = {k: v for k, v in output.items() if k != "conversation_trace"}
    record["tools_used"] = [
        {**t, "input": {k: ({"type": v.get("type")} if k == "aoi" and isinstance(v, dict) else v) for k, v in t["input"].items()}}
        for t in output.get("tools_used", [])
    ]
    record["actions"] = [{k: v for k, v in a.items() if k != "geojson"} for a in output.get("actions", [])]
    return record


def _combined_bounds(province_geometries: list[dict[str, Any]]) -> list[list[float]]:
    all_w = min(p["bounds"][0] for p in province_geometries)
    all_s = min(p["bounds"][1] for p in province_geometries)
    all_e = max(p["bounds"][2] for p in province_geometries)
    all_n = max(p["bounds"][3] for p in province_geometries)
    return [[all_w, all_s], [all_e, all_n]]


async def run_agent(
    question: str,
    session_history: list[dict[str, Any]] | None,
    model: Model,
    config: GenerateConfig,
    runtime: ToolRuntime,
    tools: list[ToolInfo],
    system_prompt: str,
    aoi: dict[str, Any] | None = None,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_tokens: int = MAX_TOKENS,
    parallel_tools: bool = True,
) -> dict[str, Any]:
    """``run_agent`` with ``llm_client`` replaced by Inspect ``generate``."""
    security = runtime.security

    drawn_aois: list[dict[str, Any]] = []
    user_content = question
    if aoi:
        aoi_type = (aoi.get("type") or "").lower()
        if aoi_type == "featurecollection":
            for i, feat in enumerate(aoi.get("features", [])):
                label = (feat.get("properties") or {}).get("label", f"Area {i + 1}")
                drawn_aois.append({"label": label, "geometry": feat.get("geometry", feat)})
            user_content += (
                f"\n\n[The user has drawn {len(drawn_aois)} areas on the map. "
                f"To compare them, call analyze_area once for each area with aoi={{}}. "
                f"The system will inject each polygon in sequence. "
                f"Area labels: {', '.join(d['label'] for d in drawn_aois)}]"
            )
        else:
            aoi_name = (aoi.get("properties") or {}).get("name", "") if isinstance(aoi, dict) else ""
            user_content += (
                f"\n\n[The user has selected an area on the map"
                f"{' (' + aoi_name + ')' if aoi_name else ''}. "
                f"Call analyze_area with aoi={{}} -- the system injects the geometry automatically.]"
            )

    total_input_tokens = 0
    total_output_tokens = 0
    user_content = security.sanitize_input(user_content)
    user_lang = security.detect_language(question)

    history = trim_messages(list(session_history)) if session_history else []
    messages: list[dict[str, Any]] = history + [{"role": "user", "content": user_content}]
    tools_used: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    chart_urls: list[str] = []
    last_analyzed_layer_ref: list[Any] = [None]
    province_aoi: dict[str, Any] | None = None
    province_geometries: list[dict[str, Any]] = []
    analysis_results: list[dict[str, Any]] = []
    current_province_name: str | None = None
    drawn_aoi_idx = 0
    call_config = config.merge(GenerateConfig(max_tokens=max_tokens))

    for _round in range(max_tool_rounds):
        output = await model.generate(
            input=to_inspect_messages(system_prompt, messages),
            tools=tools,
            tool_choice="auto",
            config=call_config,
        )
        content, stop_reason, in_tok, out_tok = normalize_response(output)
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        if stop_reason == "tool_use":
            tool_results: list[dict[str, Any]] = []
            sequential_blocks = [b for b in content if b["type"] == "tool_use" and b["name"] in ("lookup_province", "lookup_municipality")]
            parallel_blocks = [b for b in content if b["type"] == "tool_use" and b["name"] not in ("lookup_province", "lookup_municipality")]

            # Phase 1: state-setting lookups, one by one.
            round_lookups: list[dict[str, Any]] = []
            for block in sequential_blocks:
                tool_input = block["input"]
                if block["name"] == "lookup_province":
                    prov = await asyncio.to_thread(runtime.provinces.lookup_province, tool_input.get("name", ""))
                    if prov:
                        province_aoi = prov["geometry"]
                        current_province_name = prov["name"]
                        round_lookups.append({"name": prov["name"], "aoi": prov["geometry"]})
                        province_geometries.append({"name": prov["name"], "geometry": prov["geometry"], "bounds": prov["bounds"]})
                        actions.append(
                            {
                                "type": "show_province_boundary",
                                "geojson": {"type": "Feature", "geometry": prov["geometry"], "properties": {"name": prov["name"]}},
                            }
                        )
                    else:
                        pt = await asyncio.to_thread(runtime.executors._lookup_portugal_district, tool_input.get("name", ""))
                        if pt and pt.get("found"):
                            bounds = pt["bounds"]
                            bbox_geom = {
                                "type": "Polygon",
                                "coordinates": [[
                                    [bounds[0], bounds[1]],
                                    [bounds[2], bounds[1]],
                                    [bounds[2], bounds[3]],
                                    [bounds[0], bounds[3]],
                                    [bounds[0], bounds[1]],
                                ]],
                            }
                            province_aoi = {"type": "Feature", "geometry": bbox_geom, "properties": {"name": pt["name"], "district": pt["name"]}}
                            current_province_name = pt["name"]
                            round_lookups.append({"name": pt["name"], "aoi": province_aoi})
                            province_geometries.append({"name": pt["name"], "geometry": bbox_geom, "bounds": bounds})
                            actions.append({"type": "fly_to_bounds", "bounds": bounds})

                if block["name"] == "lookup_municipality":
                    mgr = runtime.admin_manager.get_admin_manager()
                    muni_res = await asyncio.to_thread(
                        runtime.executors.exec_lookup_municipality, tool_input.get("name", ""), tool_input.get("province", "")
                    )
                    if muni_res.get("found") and muni_res.get("code"):
                        muni_feat = await asyncio.to_thread(mgr.get_geometry, "municipality", muni_res["code"])
                        if muni_feat and muni_feat.get("geometry"):
                            province_aoi = muni_feat["geometry"]
                            current_province_name = muni_res.get("name", "")
                            round_lookups.append({"name": muni_res.get("name", ""), "aoi": muni_feat["geometry"]})
                            province_geometries.append(
                                {
                                    "name": muni_res.get("name", ""),
                                    "geometry": muni_feat["geometry"],
                                    "bounds": muni_res.get("bounds", [-180, -90, 180, 90]),
                                }
                            )
                            actions.append(
                                {
                                    "type": "show_province_boundary",
                                    "geojson": {
                                        "type": "Feature",
                                        "geometry": muni_feat["geometry"],
                                        "properties": {"name": muni_res.get("name", "")},
                                    },
                                }
                            )

                result_str = await asyncio.to_thread(runtime.execute, block["name"], tool_input)
                _process_tool_result(
                    block["name"], tool_input, result_str, analysis_results, actions, tools_used,
                    current_province_name, last_analyzed_layer_ref, chart_urls,
                )
                tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": result_str})

            # Phase 2: independent tools, AOI injected into analyze_area.
            parallel_inputs: list[tuple[dict[str, Any], dict[str, Any]]] = []
            analyze_idx = 0
            for block in parallel_blocks:
                tool_input = dict(block["input"])
                if block["name"] == "analyze_area":
                    if len(round_lookups) > 1 and analyze_idx < len(round_lookups):
                        tool_input["aoi"] = round_lookups[analyze_idx]["aoi"]
                        tool_input["_province_name"] = round_lookups[analyze_idx]["name"]
                        analyze_idx += 1
                    elif province_aoi:
                        tool_input["aoi"] = province_aoi
                        tool_input["_province_name"] = current_province_name
                    elif drawn_aois and drawn_aoi_idx < len(drawn_aois):
                        tool_input["aoi"] = drawn_aois[drawn_aoi_idx]["geometry"]
                        tool_input["_province_name"] = drawn_aois[drawn_aoi_idx]["label"]
                        drawn_aoi_idx += 1
                    elif aoi:
                        tool_input["aoi"] = aoi
                        tool_input["_province_name"] = current_province_name
                parallel_inputs.append((block, tool_input))

            def _exec_input(tool_input: dict[str, Any]) -> dict[str, Any]:
                return {k: v for k, v in tool_input.items() if not k.startswith("_")}

            if parallel_inputs and parallel_tools and len(parallel_inputs) > 1:
                semaphore = asyncio.Semaphore(PARALLEL_WORKERS)

                async def _run(block: dict[str, Any], tool_input: dict[str, Any]) -> str:
                    async with semaphore:
                        try:
                            return await asyncio.to_thread(runtime.execute, block["name"], _exec_input(tool_input))
                        except Exception as exc:
                            return json.dumps({"error": str(exc)})

                ordered_results = await asyncio.gather(*(_run(b, ti) for b, ti in parallel_inputs))
            else:
                ordered_results = [
                    await asyncio.to_thread(runtime.execute, b["name"], _exec_input(ti)) for b, ti in parallel_inputs
                ]
            for (block, tool_input), result_str in zip(parallel_inputs, ordered_results, strict=True):
                _process_tool_result(
                    block["name"], tool_input, result_str, analysis_results, actions, tools_used,
                    current_province_name, last_analyzed_layer_ref, chart_urls,
                )
                tool_results.append({"type": "tool_result", "tool_use_id": block["id"], "content": result_str})

            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": tool_results})
            continue

        # Final text response (end_turn).
        text_parts = [b["text"] for b in content if b["type"] == "text"]
        answer = security.sanitize_output("\n".join(text_parts))

        if not answer.strip() and analysis_results:
            parts = []
            for ar in analysis_results:
                label = ar["label"]
                res = ar["result"]
                if res.get("type") == "categorical" and "breakdown" in res:
                    summary = ", ".join(f"{e['label']}: {e['percentage']:.1f}%" for e in res["breakdown"][:4])
                    parts.append(f"**{label}**: {summary}")
                elif res.get("type") == "continuous" and "statistics" in res:
                    stats = res["statistics"]
                    parts.append(f"**{label}**: mean {stats.get('mean', 0):.1f}{stats.get('unit', '')}")
            if parts:
                prefix = "Estos son los resultados:" if user_lang == "es" else "Here are the results:"
                answer = f"{prefix}\n\n" + "\n\n".join(parts)

        last_analyzed_layer = last_analyzed_layer_ref[0]
        if last_analyzed_layer:
            actions.append(
                {
                    "type": "toggle_layer",
                    "indicator": last_analyzed_layer["indicator"],
                    "year": last_analyzed_layer["year"],
                    "season": last_analyzed_layer["season"],
                    "visible": True,
                    "display_name": last_analyzed_layer["indicator"].replace("_", " ").title(),
                    "bounds": None,
                }
            )

        co2_analyzed = any(
            r.get("tool_input", {}).get("indicator") == "co2_spain_legislation"
            for r in analysis_results
            if "error" not in r.get("result", {})
        )
        if co2_analyzed:
            actions.append(
                {"type": "toggle_layer", "indicator": "burnt_areas", "year": "2024", "season": "annual",
                 "visible": True, "display_name": "Burnt Areas (EFFIS) 2000-2024", "bounds": None}
            )
            actions.append(
                {"type": "toggle_layer", "indicator": "mfe", "year": "2024", "season": "annual",
                 "visible": True, "display_name": "Spanish Forest Map (MFE)", "bounds": None}
            )

        if analysis_results:
            report_action = runtime.charts.build_report(analysis_results, lang=user_lang)
            if report_action:
                actions.append(report_action)

        if not province_geometries and analysis_results and aoi:
            bounds_of = runtime.provinces._compute_bounds
            if drawn_aois:
                for da in drawn_aois:
                    geom = da["geometry"]
                    province_geometries.append({"name": da["label"], "geometry": geom, "bounds": bounds_of(geom)})
                    actions.append(
                        {"type": "show_province_boundary",
                         "geojson": {"type": "Feature", "geometry": geom, "properties": {"name": da["label"]}}}
                    )
            else:
                geom = aoi
                name = "Selected area"
                if aoi.get("type") == "Feature":
                    geom = aoi.get("geometry", aoi)
                    name = (aoi.get("properties") or {}).get("name", name)
                province_geometries.append({"name": name, "geometry": geom, "bounds": bounds_of(geom)})
                actions.append(
                    {"type": "show_province_boundary",
                     "geojson": {"type": "Feature", "geometry": geom, "properties": {"name": name}}}
                )

        if province_geometries:
            actions.append({"type": "fly_to_bounds", "bounds": _combined_bounds(province_geometries)})
            actions.append(
                {
                    "type": "crop_to_provinces",
                    "geojson": {
                        "type": "FeatureCollection",
                        "features": [
                            {"type": "Feature", "geometry": p["geometry"], "properties": {"name": p["name"]}}
                            for p in province_geometries
                        ],
                    },
                }
            )

        messages.append({"role": "assistant", "content": content})
        return {
            "answer": answer,
            "full_answer": answer,
            "tools_used": tools_used,
            "actions": actions,
            "usage": {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_input_tokens + total_output_tokens,
                "rounds": _round + 1,
            },
            "chart_urls": chart_urls,
            "conversation_trace": messages,
            "analysis_results": analysis_results,
        }

    # Exhausted rounds: language-aware fallback.
    if user_lang == "es":
        fallback_parts = ["No pude completar el analisis dentro de los pasos permitidos."]
    else:
        fallback_parts = ["I wasn't able to fully complete the analysis within the allowed steps."]
    if analysis_results:
        n = len(analysis_results)
        if user_lang == "es":
            fallback_parts.append(f"Esto es lo que encontre ({n} area(s) analizada(s)):")
        else:
            fallback_parts.append(f"Here's what I found so far ({n} area(s) analyzed):")
        for ar in analysis_results:
            label = ar["label"]
            res = ar["result"]
            if res.get("type") == "categorical" and "breakdown" in res:
                summary = ", ".join(f"{e['label']}: {e['percentage']}%" for e in res["breakdown"][:4])
                fallback_parts.append(f"- **{label}**: {summary}")
            elif "error" not in res:
                stats = res.get("statistics", {})
                fallback_parts.append(f"- **{label}**: mean {stats.get('mean', 0):.1f}{stats.get('unit', '')}")
    if province_geometries:
        names = [p["name"] for p in province_geometries]
        if user_lang == "es":
            fallback_parts.append(f"Provincias localizadas: {', '.join(names)}.")
        else:
            fallback_parts.append(f"Provinces located: {', '.join(names)}.")
    if user_lang == "es":
        fallback_parts.append("Intenta hacer una pregunta mas especifica o dividirla en pasos mas pequenos.")
    else:
        fallback_parts.append("Try asking a more specific question or break it into smaller steps.")
    fallback_answer = security.sanitize_output("\n".join(fallback_parts))

    if analysis_results:
        report_action = runtime.charts.build_report(analysis_results, lang=user_lang)
        if report_action:
            actions.append(report_action)
    if province_geometries:
        actions.append({"type": "fly_to_bounds", "bounds": _combined_bounds(province_geometries)})

    return {
        "answer": fallback_answer,
        "full_answer": fallback_answer,
        "tools_used": tools_used,
        "actions": actions,
        "usage": {
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            "rounds": max_tool_rounds,
        },
        "chart_urls": chart_urls,
        "conversation_trace": messages,
        "analysis_results": analysis_results,
    }


def seed_for_epoch(epoch: int, seeds: Sequence[int]) -> int:
    """Epoch 1 uses ``seeds[0]``, epoch 2 ``seeds[1]``, and so on."""
    if epoch < 1 or epoch > len(seeds):
        raise ValueError(f"epoch {epoch} has no seed; seeds={list(seeds)} (set one seed per epoch)")
    return seeds[epoch - 1]


@solver
def geonatureagent_agent(
    seeds: Sequence[int] = PAPER_SEEDS,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_tokens: int = MAX_TOKENS,
    case_timeout: float = CASE_TIMEOUT_SEC,
) -> Solver:
    """Run the upstream agent loop on one case; epoch ``e`` samples with ``seeds[e-1]``."""
    system_prompt = load_system_prompt()
    tools = tool_infos()
    runtime_holder: list[ToolRuntime] = []
    parallel_tools = os.getenv("AGENT_PARALLEL_TOOLS", "true").lower() == "true"

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if not runtime_holder:
            runtime_holder.append(ToolRuntime())
        case = state.metadata["case"]
        seed = seed_for_epoch(state.epoch, seeds)
        model = get_model()
        started = time.monotonic()
        try:
            async with asyncio.timeout(case_timeout):
                output = await run_agent(
                    question=case["question"],
                    session_history=case.get("session_history"),
                    model=model,
                    config=GenerateConfig(seed=seed),
                    runtime=runtime_holder[0],
                    tools=tools,
                    system_prompt=system_prompt,
                    aoi=case.get("aoi"),
                    max_tool_rounds=max_tool_rounds,
                    max_tokens=max_tokens,
                    parallel_tools=parallel_tools,
                )
        except TimeoutError:
            output = error_output(f"Case timed out after {case_timeout:g}s")
        except LimitExceededError:
            raise
        except Exception as exc:  # noqa: BLE001 - upstream records any case exception
            logger.warning("GeoNatureAgent case %s raised: %s", case["id"], exc)
            output = error_output(str(exc))
        output["_duration_ms"] = int((time.monotonic() - started) * 1000)
        output["seed"] = seed
        state.store.set(AGENT_OUTPUT_KEY, compact_record(output))
        trace = output.get("conversation_trace") or []
        state.messages = to_inspect_messages(system_prompt, trace) if trace else state.messages
        state.output = ModelOutput.from_content(model=str(model), content=output.get("answer") or "")
        state.completed = True
        return state

    return solve
