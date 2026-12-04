"""GPT-4o judges of ComplexFuncBench (Sections 3.1 and 3.2, Appendix B.3 and B.4).

- Call equivalence (LLM-based match): ``gpt-4o-2024-05-13`` at temperature 0
  in ``CompareFCBase``. Bound to the ``compare`` model role.
- Completeness and correctness of the final answer, 0 to 2:
  ``gpt-4o-2024-08-06`` at temperature 0 in ``runner/response_runner.py``.
  Bound to the ``grader`` model role.

Both are part of the paper's protocol. Prompts are read from the clone
(``upstream.py``). Replies are parsed with ``decode_json`` exactly as upstream
does, including its character-set ``strip`` calls. A response score is
retried up to 10 times until it parses and is 0, 1 or 2; a failed score is
-1 and an empty final answer is -2, as in ``FunctionCallGPT.run``.
"""

from __future__ import annotations

import json
from typing import Any

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, Model

from agentic_evals.tasks.complexfuncbench.upstream import Template

JUDGE_CONFIG = GenerateConfig(temperature=0.0)
SCORE_ATTEMPTS = 10
VALID_SCORES = (0, 1, 2)


def decode_json(text: str) -> Any:
    """``utils.utils.decode_json``. ``str.strip`` removes characters, not a prefix."""
    text = text.strip("```JSON\n").strip("```json\n").strip("\n```")
    text = text.replace("\n", "").replace("False", "false").replace("True", "true")
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001 - upstream returns None on any parse error
        return None


async def ask(model: Model, system: str, user: str) -> str:
    output = await model.generate(
        [ChatMessageSystem(content=system), ChatMessageUser(content=user)],
        config=JUDGE_CONFIG,
    )
    return output.completion


class LLMCallJudge:
    """``CompareFCBase.llm_based``: ``True``, ``False`` or ``None`` (unparseable)."""

    def __init__(self, model: Model, system: str, template: Template) -> None:
        self.model = model
        self.system = system
        self.template = template

    async def __call__(
        self,
        functions: list[dict[str, Any]],
        history: list[dict[str, Any]],
        predict: dict[str, Any],
        golden: dict[str, Any],
    ) -> bool | None:
        user = self.template.fill(
            functions=json.dumps(functions, ensure_ascii=False),
            history=json.dumps(history, ensure_ascii=False),
            function_call_1=json.dumps(predict, ensure_ascii=False),
            function_call_2=json.dumps(golden, ensure_ascii=False),
        )
        decoded = decode_json(await ask(self.model, self.system, user))
        # Upstream indexes ['is_equal'] and would raise on a reply without it.
        if isinstance(decoded, dict):
            return decoded.get("is_equal")
        return None


async def _score(model: Model, system: str, template: Template, **kwargs: Any) -> dict[str, Any] | None:
    user = template.fill(**kwargs)
    for _ in range(SCORE_ATTEMPTS):
        decoded = decode_json(await ask(model, system, user))
        if isinstance(decoded, dict) and "score" in decoded and decoded["score"] in VALID_SCORES:
            return decoded
    return None


async def response_eval(
    model: Model,
    prompts: dict[str, tuple[str, Template]],
    golden_conversations: list[dict[str, Any]],
    gen_response: str,
) -> dict[str, dict[str, Any]]:
    """``FunctionCallGPT.run``. Correctness sees the golden history, not the model's."""
    if gen_response == "":
        failed = {"score": -2, "reason": "Do not generate response successfully."}
        return {"complete": dict(failed), "correct": dict(failed)}
    complete = await _score(
        model, *prompts["complete"], query=golden_conversations[0]["content"], gen_response=gen_response
    )
    correct = await _score(
        model,
        *prompts["correct"],
        history=json.dumps(golden_conversations[:-1], ensure_ascii=False),
        gen_response=gen_response,
    )
    return {
        "complete": (
            {"score": complete["score"], "reason": complete.get("reason")}
            if complete
            else {"score": -1, "reason": "Completeness Eval failed."}
        ),
        "correct": (
            {"score": correct["score"], "reason": correct.get("reason")}
            if correct
            else {"score": -1, "reason": "Correctness Eval failed."}
        ),
    }
