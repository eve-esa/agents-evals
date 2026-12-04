"""TaskBench prompts and reply parsing, from ``taskbench/inference.py`` (microsoft/JARVIS, MIT).

Shen et al., arXiv:2311.18760, Section 4 and Appendix (prompt templates).
The strings below are copied from ``inference`` and ``get_response`` at the
revision pinned in ``upstream.lock.toml``. ``parse_reply`` and
``parse_reformat_reply`` repeat ``get_response``'s cleaning, slicing and
``json.loads``.
"""

from __future__ import annotations

import json
from typing import Any

RESOURCE_GOAL = """\n# GOAL #: Based on the above tools, I want you generate task steps and task nodes to solve the # USER REQUEST #. The format must in a strict JSON format, like: {"task_steps": [ step description of one or more steps ], "task_nodes": [{"task": "tool name must be from # TOOL LIST #", "arguments": [ a concise list of arguments for the tool. Either original text, or user-mentioned filename, or tag '<node-j>' (start from 0) to refer to the output of the j-th node. ]}]} """
RESOURCE_REQUIREMENTS = """\n\n# REQUIREMENTS #: \n1. the generated task steps and task nodes can resolve the given user request # USER REQUEST # perfectly. Task name must be selected from # TASK LIST #; \n2. the task steps should strictly aligned with the task nodes, and the number of task steps should be same with the task nodes; \n3. the dependencies among task steps should align with the argument dependencies of the task nodes; \n4. the tool arguments should be align with the input-type field of # TASK LIST #;"""

TEMPORAL_GOAL = """\n# GOAL #:\nBased on the above tools, I want you generate task steps and task nodes to solve the # USER REQUEST #. The format must in a strict JSON format, like: {"task_steps": [ "concrete steps, format as Step x: Call xxx tool with xxx: 'xxx' and xxx: 'xxx'" ], "task_nodes": [{"task": "task name must be from # TASK LIST #", "arguments": [ {"name": "parameter name", "value": "parameter value, either user-specified text or the specific name of the tool whose result is required by this node"} ]}], "task_links": [{"source": "task name i", "target": "task name j"}]}"""
TEMPORAL_REQUIREMENTS = """\n\n# REQUIREMENTS #: \n1. the generated task steps and task nodes can resolve the given user request # USER REQUEST # perfectly. Task name must be selected from # TASK LIST #; \n2. the task steps should strictly aligned with the task nodes, and the number of task steps should be same with the task nodes; \n3. The task links (task_links) should reflect the temporal dependencies among task nodes, i.e. the order in which the APIs are invoked;"""

REQUEST_SUFFIX = """\n\n# USER REQUEST #: {{user_request}}\nnow please generate your result in a strict JSON format:\n# RESULT #:"""

RESOURCE_REFORMAT = """Please format the result # RESULT # to a strict JSON format # STRICT JSON FORMAT #. \nRequirements:\n1. Do not change the meaning of task steps and task nodes;\n2. Don't tolerate any possible irregular formatting to ensure that the generated content can be converted by json.loads();\n3. You must output the result in this schema: {"task_steps": [ step description of one or more steps ], "task_nodes": [{"task": "tool name must be from # TOOL LIST #", "arguments": [ a concise list of arguments for the tool. Either original text, or user-mentioned filename, or tag '<node-j>' (start from 0) to refer to the output of the j-th node. ]}]}\n# RESULT #:{{illegal_result}}\n# STRICT JSON FORMAT #:"""
TEMPORAL_REFORMAT = """Please format the result # RESULT # to a strict JSON format # STRICT JSON FORMAT #. \nRequirements:\n1. Do not change the meaning of task steps, task nodes and task links;\n2. Don't tolerate any possible irregular formatting to ensure that the generated content can be converted by json.loads();\n3. Pay attention to the matching of brackets. Write in a compact format and avoid using too many space formatting controls;\n4. You must output the result in this schema: {"task_steps": [ "concrete steps, format as Step x: Call xxx tool with xxx: 'xxx' and xxx: 'xxx'" ], "task_nodes": [{"task": "task name must be from # TASK LIST #", "arguments": [ {"name": "parameter name", "value": "parameter value, either user-specified text or the specific name of the tool whose result is required by this node"} ]}], "task_links": [{"source": "task name i", "target": "task name j"}]}\n# RESULT #:{{illegal_result}}\n# STRICT JSON FORMAT #:"""


def tool_string(tools: list[dict], dependency_type: str) -> str:
    """``# TASK LIST #`` block: one ``json.dumps`` line per tool.

    For temporal dependencies, each tool's ``parameters`` is reduced to the
    list of parameter names, as ``inference.main`` does.
    """
    out = "# TASK LIST #:\n"
    for tool in tools:
        if dependency_type == "temporal":
            tool = {**tool, "parameters": [parameter["name"] for parameter in tool["parameters"]]}
        out += json.dumps(tool) + "\n"
    return out


def build_prompt(user_request: str, tools_block: str, demos: list[dict], dependency_type: str) -> str:
    """The single user message ``inference.inference`` sends."""
    if dependency_type == "resource":
        prompt = RESOURCE_GOAL + RESOURCE_REQUIREMENTS
    else:
        prompt = TEMPORAL_GOAL + TEMPORAL_REQUIREMENTS
    if len(demos) > 0:
        prompt += "\n"
        for demo in demos:
            prompt += f"""\n# EXAMPLE #:\n# USER REQUEST #: {demo["user_request"]}\n# RESULT #: {json.dumps(demo["result"])}"""
    prompt += REQUEST_SUFFIX
    return tools_block + prompt.replace("{{user_request}}", user_request)


def clean_reply(text: str) -> str:
    """``oring_content``: newlines removed and ``\\_`` turned into ``_``."""
    return text.replace("\n", "").replace("\\_", "_")


def parse_reply(text: str) -> Any:
    """First-attempt parse from ``get_response``.

    Raises ``json.JSONDecodeError`` when the slice between the first ``{``
    and the last ``}`` after ``RESULT #:`` is not JSON. A JSON list is merged
    as upstream does, which can raise other errors, but the unmerged value is
    returned (upstream returns ``content``, not ``merge_content``).
    """
    content = clean_reply(text).replace("\\", "")
    start_pos = content.find("RESULT #:")
    if start_pos != -1:
        content = content[start_pos + len("RESULT #:") :]
    content = content[content.find("{") : content.rfind("}") + 1]
    parsed = json.loads(content)
    if isinstance(parsed, list) and len(parsed):
        merge_content: dict = {}
        for c in parsed:
            for k, v in c.items():
                merge_content[k].extend(v) if k in merge_content else merge_content.update({k: v})
    return parsed


def reformat_prompt(text: str, dependency_type: str) -> str:
    """The reformat request, built from the cleaned first reply."""
    template = RESOURCE_REFORMAT if dependency_type == "resource" else TEMPORAL_REFORMAT
    return template.replace("{{illegal_result}}", clean_reply(text))


def parse_reformat_reply(text: str) -> Any:
    """Second-attempt parse. Backslashes are kept here, as upstream."""
    content = clean_reply(text)
    start_pos = content.find("STRICT JSON FORMAT #:")
    if start_pos != -1:
        content = content[start_pos + len("STRICT JSON FORMAT #:") :]
    content = content[content.find("{") : content.rfind("}") + 1]
    return json.loads(content)
