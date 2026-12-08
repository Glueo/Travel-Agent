"""Stage 7.6: cross-family review (Cat Café lesson 12, F088; rule LL-003).

In Cat Café one cat writes and a cat from another model family reviews, because a
model shares its own blind spots ("写代码的模型有相同的盲区"). Two rules keep the
review honest: every finding takes a clear stance ("禁止说修不修都行", LL-003), and
review is bound to the original vision (lesson 09, 愿景守护: re-read the user's words).

Here the driver (glm in travel.toml) writes the plan and the steward's model
(deepseek) reviews it against the user's own words and the requirement card. Code
then keeps the model honest:
  - a finding must quote a piece of the user's words verbatim (`evidence`); one whose
    quote is not in the words is dropped and logged, so the reviewer cannot invent a
    requirement (the same idea as candidate grounding in 3.4)
  - stance must be must_fix; the parser rejects anything softer, and the tool loop's
    self-healing asks the model again
  - the reviewer sees no hidden constraint and no check result, so nothing leaks
Surviving findings join the issue list with their owner, exactly like the
program's own issues. Off by default (`--cross-review`).
"""

from __future__ import annotations

import json
from functools import partial
from typing import Any, Callable

from . import llm
from .agents import NoTools
from .contracts import AgentTask
from .extract import ExtractionError, extract_json_object
from .itinerary import render_itinerary
from .prompts import load_prompt
from .provider import ChatProvider, LoopLimits
from .review import Issue

OWNERS = ("driver", "guide")
MIN_EVIDENCE_CHARS = 2


def render_review_task(task: AgentTask) -> str:
    materials = task.materials
    return "\n".join([
        f"用户原话：{task.request.nature_language}", "",
        "需求卡：", "```json", json.dumps(materials["card"], ensure_ascii=False, indent=1), "```", "",
        f"司机排的第 {task.base_version} 版行程：", "", materials["itinerary"], "",
        "请按系统说明做交叉审查，只输出一个 json 代码块。",
    ])


def parse_review(text: str | None) -> dict[str, Any]:
    data = extract_json_object(text)
    verdict = data.get("verdict")
    if verdict not in ("approve", "request_changes"):
        raise ExtractionError("verdict must be approve or request_changes")
    findings = data.get("findings")
    if not isinstance(findings, list):
        raise ExtractionError("findings must be a list")
    for item in findings:
        if not isinstance(item, dict):
            raise ExtractionError("every finding must be an object")
        if item.get("stance") != "must_fix":
            raise ExtractionError("every finding needs stance must_fix; drop findings you would not insist on")
        if item.get("owner") not in OWNERS:
            raise ExtractionError("owner must be driver or guide")
        for key in ("evidence", "problem"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ExtractionError(f"every finding needs a nonempty {key}")
    if verdict == "approve" and findings:
        raise ExtractionError("approve means no findings; use request_changes when you list findings")
    return {"verdict": verdict, "findings": findings}


def _squash(text: str) -> str:
    return "".join(text.split()).strip("「」\"'“”‘’。，,.")


def ground_findings(review: dict[str, Any], user_words: str) -> tuple[list[Issue], list[dict[str, Any]]]:
    """Keep findings whose evidence is really in the user's words; return issues and the dropped ones."""
    words = _squash(user_words)
    kept: list[Issue] = []
    dropped: list[dict[str, Any]] = []
    for item in review.get("findings", []):
        evidence = _squash(item["evidence"])
        if len(evidence) < MIN_EVIDENCE_CHARS or evidence not in words:
            dropped.append({**item, "reason": "evidence is not a quote of the user's words"})
            continue
        kept.append(Issue(item["owner"], "review",
                          f"【交叉审查】用户原话「{item['evidence'].strip()}」：{item['problem'].strip()}"))
    return kept, dropped


def make_cross_reviewer(model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
                        limits: LoopLimits = LoopLimits(max_model_calls=3, max_tool_calls=0)) -> ChatProvider:
    return ChatProvider(model, system_prompt=load_prompt("reviewer"),
                        chat=chat if chat is not None else partial(llm.chat, max_tokens=2048),
                        render_task=render_review_task, parse_output=parse_review, limits=limits)


def review_task(request: Any, version: int, card: dict[str, Any], plan: dict[str, Any]) -> AgentTask:
    return AgentTask(role="steward", request=request, base_version=version,
                     materials={"card": card, "itinerary": render_itinerary(plan)})


TOOLS = NoTools()
