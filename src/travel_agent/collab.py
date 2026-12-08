"""Stage 6.1-6.2: let the driver check its own plan and ask the other roles.

Stage 3 is a fixed pipeline: steward -> guide -> driver -> official check. The driver
cannot ask anyone anything and hands over its plan without looking at it again. Cat
Café (clowder-ai) solves the same problem in a chat room: a cat calls MCP tools to
check its work before speaking, @mentions another cat to pull it in, and a
WorklistRegistry plus depth and ping-pong limits keep the conversation from running
away. This module is the same idea at the size of this project, as two extra tools
on the driver's tool list:

  check_plan(plan)        the visible checks the repair loop would report (schema,
                          eight commonsense checks, requirement card, candidates
                          only); hidden constraints are never evaluated here
  ask(role, question)     one question to the guide or the steward, answered in a
                          fresh short conversation; the guide's new candidates
                          are grounded and merged into the candidate list

Limits, all per driver invocation (Cat Café's WorklistRegistry / depth / ping-pong):
  max_checks   self-checks allowed
  max_asks     questions allowed
  depth 1      the role being asked gets its usual tools only, so it cannot ask back
  dedupe       the same question to the same role returns the earlier answer for free
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable

ASK_ROLES = ("guide", "steward")
MAX_QUESTION_CHARS = 500

CHECK_TOOL = {
    "name": "check_plan",
    "description": ("把一份完整行程交给程序自查，返回格式、八项常识检查、需求卡和候选规则下的可见问题。"
                    "交出最终行程前先调用；有问题就改，改完可以再查。"),
    "inputSchema": {"type": "object", "properties": {
        "plan": {"type": "object", "description": "完整行程 JSON，和最终输出的格式完全相同"},
    }, "required": ["plan"]},
    "paging": False,
}
ASK_TOOL = {
    "name": "ask",
    "description": ("向队友提一个问题。guide（导游）：候选里缺合适的地点时请他查询补充，例如"
                    "「第 2 天晚上需要一家 17:00 后营业的餐厅」，他补充的候选会自动并入候选清单；"
                    "steward（管家）：不确定用户需求的意思时问他。一次只问一件事。"),
    "inputSchema": {"type": "object", "properties": {
        "role": {"type": "string", "enum": list(ASK_ROLES), "description": "问谁：guide 或 steward"},
        "question": {"type": "string", "description": "具体的问题，一两句话"},
    }, "required": ["role", "question"]},
    "paging": False,
}

ASK_TEAM_TOOL = {
    "name": "ask_team",
    "description": ("同一个问题同时问导游和管家（两人并行回答，比分两次 ask 快）。适合既要补候选、又要确认用户意思的问题。"
                    "两人都回答或到时限就返回；到时限还没回答的会列在 missing 里。每问一人算一次提问。"),
    "inputSchema": {"type": "object", "properties": {
        "roles": {"type": "array", "items": {"type": "string", "enum": list(ASK_ROLES)}, "minItems": 1,
                  "maxItems": len(ASK_ROLES), "description": "问谁，例如 [\"guide\", \"steward\"]"},
        "question": {"type": "string", "description": "具体的问题，一两句话"},
    }, "required": ["roles", "question"]},
    "paging": False,
}

PlanCheck = Callable[[dict[str, Any]], dict[str, Any]]
AskRole = Callable[[str, str], dict[str, Any]]
AskTeam = Callable[[list[str], str], dict[str, Any]]


@dataclass(frozen=True)
class CollabLimits:
    max_checks: int = 3
    max_asks: int = 3


def _normalise(question: str) -> str:
    return "".join(question.split()).rstrip("？?。.")


class DriverDesk:
    """The driver's ToolService plus check_plan and (optionally) ask.

    Same interface as ToolService (catalog / call), so the tool loop does not change.
    One desk per driver invocation: its counters are that invocation's budget.
    """

    def __init__(self, base: Any, *, check: PlanCheck, ask: AskRole | None = None,
                 limits: CollabLimits = CollabLimits(), ask_team: AskTeam | None = None):
        self.base = base
        self.role = getattr(base, "role", "driver")
        self.check = check
        self.ask_role = ask
        self.limits = limits
        self.checks_used = 0
        self.asks_used = 0
        self.answers: dict[tuple[str, str], dict[str, Any]] = {}
        self.ask_team_fn = ask_team  # stage 7.1: several roles at once, answered in parallel

    @property
    def local_tools(self) -> list[dict[str, Any]]:
        return ([CHECK_TOOL] + ([ASK_TOOL] if self.ask_role is not None else [])
                + ([ASK_TEAM_TOOL] if self.ask_team_fn is not None else []))

    def catalog(self) -> dict[str, Any]:
        result = self.base.catalog()
        if result.get("status") != "ok":
            return result
        return {**result, "tools": [*result["tools"], *self.local_tools]}

    def call(self, name: str, arguments: dict, **paging: Any) -> dict[str, Any]:
        if name == "check_plan":
            return self._check(arguments)
        if name == "ask" and self.ask_role is not None:
            return self._ask(arguments)
        if name == "ask_team" and self.ask_team_fn is not None:
            return self._ask_team(arguments)
        return self.base.call(name, arguments, **paging)

    # -- check_plan ------------------------------------------------------------
    def _check(self, arguments: dict) -> dict[str, Any]:
        plan = arguments.get("plan")
        if isinstance(plan, str):
            try:
                plan = json.loads(plan)
            except json.JSONDecodeError as exc:
                return {"status": "invalid_input", "error": f"plan 不是合法 JSON：{exc.msg}"}
        if not isinstance(plan, dict):
            return {"status": "invalid_input", "error": "plan 必须是完整行程的 JSON 对象"}
        if self.checks_used >= self.limits.max_checks:
            return {"status": "limit_reached",
                    "error": f"自查次数已用完（{self.limits.max_checks} 次），请直接输出最终行程"}
        self.checks_used += 1
        result = self.check(plan)
        return {"status": "ok", "passed": bool(result.get("passed")), "problems": list(result.get("problems", [])),
                "remaining": self.limits.max_checks - self.checks_used}

    # -- ask -------------------------------------------------------------------
    def _ask(self, arguments: dict) -> dict[str, Any]:
        role, question = arguments.get("role"), arguments.get("question")
        if role not in ASK_ROLES:
            return {"status": "invalid_input", "error": f"role 只能是 {' 或 '.join(ASK_ROLES)}"}
        if not isinstance(question, str) or not question.strip():
            return {"status": "invalid_input", "error": "question 不能为空"}
        if len(question) > MAX_QUESTION_CHARS:
            return {"status": "invalid_input", "error": f"问题太长，请控制在 {MAX_QUESTION_CHARS} 字以内"}
        key = (role, _normalise(question))
        if key in self.answers:  # dedupe: same question, same answer, no new call
            return {**self.answers[key], "repeated": True, "note": "这个问题已经问过，以下是上次的回答"}
        if self.asks_used >= self.limits.max_asks:
            return {"status": "limit_reached",
                    "error": f"提问次数已用完（{self.limits.max_asks} 次），请用现有候选完成行程"}
        self.asks_used += 1
        answer = self.ask_role(role, question.strip())
        if answer.get("status") == "ok":
            self.answers[key] = answer
        return {**answer, "remaining": self.limits.max_asks - self.asks_used}


    # -- ask_team (stage 7.1) ------------------------------------------------------
    def _ask_team(self, arguments: dict) -> dict[str, Any]:
        roles, question = arguments.get("roles"), arguments.get("question")
        if isinstance(roles, str):
            roles = [roles]
        if not isinstance(roles, list) or not roles or any(role not in ASK_ROLES for role in roles):
            return {"status": "invalid_input", "error": f"roles 是非空列表，元素只能是 {' 或 '.join(ASK_ROLES)}"}
        if not isinstance(question, str) or not question.strip():
            return {"status": "invalid_input", "error": "question 不能为空"}
        if len(question) > MAX_QUESTION_CHARS:
            return {"status": "invalid_input", "error": f"问题太长，请控制在 {MAX_QUESTION_CHARS} 字以内"}
        roles = list(dict.fromkeys(roles))
        normal = _normalise(question)
        cached = {role: self.answers[(role, normal)] for role in roles if (role, normal) in self.answers}
        fresh = [role for role in roles if role not in cached]
        if len(fresh) > self.limits.max_asks - self.asks_used:
            return {"status": "limit_reached",
                    "error": f"提问次数不够（还剩 {self.limits.max_asks - self.asks_used} 次，这次要问 {len(fresh)} 人）"}
        result: dict[str, Any] = {"status": "ok", "answers": {role: {**answer, "repeated": True}
                                                              for role, answer in cached.items()}}
        if fresh:
            self.asks_used += len(fresh)
            reply = self.ask_team_fn(fresh, question.strip())
            for role, answer in reply.get("answers", {}).items():
                result["answers"][role] = answer
                if answer.get("status") == "ok":
                    self.answers[(role, normal)] = answer
            result.update(status=reply.get("status", "ok"), missing=reply.get("missing", []),
                          request=reply.get("request"))
        result["remaining"] = self.limits.max_asks - self.asks_used
        return result


def merge_candidates(candidates: dict[str, Any], added: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list]]:
    """Add grounded new candidates by name; return the merged list and what was really new."""
    merged = {key: (list(value) if isinstance(value, list) else value) for key, value in candidates.items()}
    new: dict[str, list] = {}
    for group in ("attractions", "restaurants", "hotels"):
        names = {item.get("name") for item in merged.get(group, [])}
        fresh = []
        for item in added.get(group, []):
            if item.get("name") not in names:
                names.add(item.get("name"))
                fresh.append(item)
        merged[group] = merged.get(group, []) + fresh
        new[group] = fresh
    return merged, new
