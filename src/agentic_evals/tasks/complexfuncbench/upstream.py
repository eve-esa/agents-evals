"""Judge prompts and lookup tables, read from the cloned evaluation repository.

github.com/zai-org/ComplexFuncBench has no LICENSE file, so this package does
not copy its prompts or tables. ``scripts/setup_benchmark.py complexfuncbench``
clones the revision pinned in ``upstream.lock.toml`` into
``COMPLEXFUNCBENCH_UPSTREAM`` (``data/complexfuncbench/upstream``), and this
module reads them from that checkout at run time:

- ``prompts/compare.py``: ``system_prompt`` and ``user_prompt`` for the
  LLM-based call match (paper Appendix B.3).
- ``prompts/response.py``: the completeness and correctness prompts
  (Appendix B.4).
- ``utils/exact_match_values.json``: the parameters ``value_checker`` compares
  exactly before the response and LLM matches run (Section 3.1).
- ``utils/tool_info.json``: the RapidAPI ``booking-com15`` endpoints for the
  response-based match.

The prompt modules import ``SimpleTemplatePrompt``, so they are parsed with
``ast`` rather than imported. A template is filled the way
``SimpleTemplatePrompt.__call__`` fills it: the n-th argument in
``args_order`` replaces ``[argsN]``.
"""

from __future__ import annotations

import ast
import json
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from agentic_evals import paths

GITHUB_URL = "https://github.com/zai-org/ComplexFuncBench.git"


@dataclass(frozen=True)
class Template:
    template: str
    args_order: tuple[str, ...]

    def fill(self, **kwargs: Any) -> str:
        text = self.template
        for index, name in enumerate(self.args_order):
            value = kwargs[name]
            if isinstance(value, int):
                value = str(value)
            text = text.replace(f"[args{index + 1}]", value)
        return text


def lock() -> dict[str, str]:
    return tomllib.loads(paths.UPSTREAM_LOCK.read_text())["complexfuncbench"]


def root() -> Path:
    return paths.COMPLEXFUNCBENCH_UPSTREAM


def _require(relative: str, base: Path | None = None) -> Path:
    path = (base or root()) / relative
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Clone the ComplexFuncBench evaluation code with "
            "`uv run python scripts/setup_benchmark.py complexfuncbench --skip-data`."
        )
    return path


def _string(node: ast.AST) -> str:
    value = ast.literal_eval(node)
    if not isinstance(value, str):
        raise ValueError("expected a string literal")
    return value


def _template(call: ast.Call) -> Template:
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    template = _string(keywords["template"])
    order = ast.literal_eval(keywords["args_order"])
    return Template(template=template, args_order=tuple(order))


@cache
def _prompt_module(relative: str, base: Path | None = None) -> dict[str, str | Template]:
    tree = ast.parse(_require(relative, base).read_text(encoding="utf-8"))
    found: dict[str, str | Template] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "SimpleTemplatePrompt":
            found[target.id] = _template(node.value)
        elif isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            found[target.id] = node.value.value
    return found


def compare_prompts(base: Path | None = None) -> tuple[str, Template]:
    """System prompt and user template of the LLM-based call match.

    The system prompt starts with a stray ``"``: upstream opens it with four
    quotes. It is kept, because that is the text the published runs sent.
    """
    module = _prompt_module("prompts/compare.py", base)
    system, user = module["system_prompt"], module["user_prompt"]
    assert isinstance(system, str) and isinstance(user, Template)
    return system, user


def response_prompts(base: Path | None = None) -> dict[str, tuple[str, Template]]:
    """``{"complete": (system, template), "correct": (system, template)}``."""
    module = _prompt_module("prompts/response.py", base)
    out: dict[str, tuple[str, Template]] = {}
    for key in ("complete", "correct"):
        system, user = module[f"{key}_system_prompt"], module[f"{key}_user_prompt"]
        assert isinstance(system, str) and isinstance(user, Template)
        out[key] = (system, user)
    return out


@cache
def exact_match_values(base: Path | None = None) -> dict[str, list[str]]:
    return json.loads(_require("utils/exact_match_values.json", base).read_text(encoding="utf-8"))


@cache
def tool_info(base: Path | None = None) -> dict[str, Any]:
    return json.loads(_require("utils/tool_info.json", base).read_text(encoding="utf-8"))["booking-com15"]


def checked_out_rev(base: Path | None = None) -> str | None:
    """HEAD of the clone, read from ``.git`` without running git."""
    git = (base or root()) / ".git"
    head = git / "HEAD"
    if not head.is_file():
        return None
    text = head.read_text().strip()
    if not text.startswith("ref: "):
        return text
    ref = git / text[5:]
    if ref.is_file():
        return ref.read_text().strip()
    packed = git / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if line.endswith(text[5:]):
                return line.split()[0]
    return None


def require_pinned_clone(base: Path | None = None) -> str:
    """Fail unless the clone is at the pinned revision. Returns that revision."""
    want = lock()["rev"]
    have = checked_out_rev(base)
    if have != want:
        raise RuntimeError(
            f"ComplexFuncBench clone at {base or root()} is at {have}, expected {want}. "
            "Run `uv run python scripts/setup_benchmark.py complexfuncbench --skip-data`."
        )
    return want
