"""Stage 8: the callback interface behind the group chat's tools (Cat Café MCP callbacks).

In Cat Café a cat is a CLI process; when it wants to ask other cats, post a vote or
read the thread, its MCP tools call back into the API server over HTTP, carrying the
`invocationId` + `callbackToken` it was started with. The server checks both, so a
finished (or timed-out) invocation can no longer speak for the cat.

Here the roles run in-process, so the "HTTP call" is a method call, but the shape is
the same:

  CallbackHub.issue(role)        a fresh invocation id + one-time token per turn
  CallbackHub.call(id, token, …) every chat tool goes through here; a revoked or
                                 unknown credential is refused ("stale_invocation")
  CallbackHub.revoke(id)         the turn is over; late tool calls from its thread fail
  ChatDesk                       the role's ToolService plus the chat tools, same
                                 catalog()/call() interface, so the tool loop is unchanged

The second kind of @ — asking during work — is `ask`, and it works like Cat Café's
multi_mention: it does NOT wait. It registers a group question (one MultiAsk state
machine: pending -> running -> partial -> done / timeout), queues one work item per
target and returns a request id at once. When every target has answered, or the
deadline passes, the room posts a summary and queues it for the asker. Nobody holds
a desk while waiting, so two roles asking each other can never deadlock.

Ask limits (on top of the mailbox's):
  - 1-2 targets, never yourself
  - chain depth <= 2: driver asks guide, the guide may ask the steward, the steward
    may not ask further
  - no loops: a role already on the chain cannot be asked again in it
  - idempotent: the same question from the same role to the same targets returns the
    first request id (Cat Café idempotencyKey)
  - at most `max_asks_per_role` questions per role per run
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import secrets
import threading
import time
from typing import Any, Protocol

from .division import DIVISION_TOOL_NAMES, DIVISION_TOOLS
from .parallel import DONE, TERMINAL, MultiAsk

ROLES = ("steward", "guide", "driver")
MAX_QUESTION_CHARS = 500
MAX_ASK_TARGETS = 2
MAX_ASK_DEPTH = 2

ASK_TOOL = {
    "name": "ask",
    "description": ("向一到两位队友提问（不等待）。工具会立刻返回请求号 request_id；被问的人各自回答，"
                    "答齐或到时限后，程序把「结果汇总」作为新消息发给你。问完可以继续做别的，或先结束这次发言。"
                    "适合：需要别人查资料、确认事实、给意见。只是告诉别人一件事，直接在回复行首写 @ 即可。"),
    "inputSchema": {"type": "object", "properties": {
        "to": {"type": "array", "items": {"type": "string", "enum": list(ROLES)}, "minItems": 1,
               "maxItems": MAX_ASK_TARGETS, "description": "问谁：steward（管家）/ guide（导游）/ driver（司机）"},
        "question": {"type": "string", "description": "具体的问题，一两句话"},
        "private": {"type": "boolean", "description": "私聊：只有你和被问的人能看到这次提问和汇总（默认 false）"},
    }, "required": ["to", "question"]},
    "paging": False,
}
PROPOSE_TOOL = {
    "name": "propose_plan",
    "description": ("把一版完整行程贴到群里，作为新的提案版本。你自己算同意这一版；"
                    "其他两人会被请来表态。三人都同意同一版，程序才会拿去判定。提交前最好先 check_plan。"),
    "inputSchema": {"type": "object", "properties": {
        "plan": {"type": "object", "description": ("完整行程 JSON，和最终格式完全相同（含 itinerary 列表）；"
                                                   "用过 fill_routes 的可以省略，直接提交那份草稿")},
        "summary": {"type": "string", "description": "一句话说明这一版和上一版比改了什么"},
    }},
    "paging": False,
}
VOTE_TOOL = {
    "name": "vote",
    "description": ("对群里最新一版行程表态。agree 表示你认可这一版可以交给程序判定；"
                    "object 表示反对，必须在 reason 里写清楚哪里不行、希望怎么改。只能对最新一版表态。"),
    "inputSchema": {"type": "object", "properties": {
        "version": {"type": "integer", "description": "要表态的版本号"},
        "decision": {"type": "string", "enum": ["agree", "object"]},
        "reason": {"type": "string", "description": "理由；反对时必填"},
        "basis": {"type": "string", "enum": ["user", "card", "check", "candidates"],
                  "description": "反对的依据：用户原话 / 需求卡 / 自查结果 / 候选清单"},
        "quote": {"type": "string", "description": "反对时引用依据里的原文（例如用户原话里的一句）"},
    }, "required": ["version", "decision"]},
    "paging": False,
}
CHECK_TOOL = {
    "name": "check_plan",
    "description": ("把一份完整行程交给程序自查，返回格式、八项常识检查、需求卡和候选规则下的可见问题。"
                    "不会改动群里的任何东西。"),
    "inputSchema": {"type": "object", "properties": {
        "plan": {"type": "object", "description": "完整行程 JSON；用过 fill_routes 的可以省略，直接查那份草稿"},
    }},
    "paging": False,
}
_ITEM = {"type": "object", "properties": {
    "name": {"type": "string"}, "query_id": {"type": "string"}, "info": {"type": "object"},
    "reason": {"type": "string"}}, "required": ["name", "query_id"]}
SHARE_TOOL = {
    "name": "share_candidates",
    "description": ("把查到的景点、餐厅、住宿加入全组共用的候选清单（只增不减，同名不重复）。"
                    "每一项都要带上它来自哪一次查询的 query_id，名字一字不差；"
                    "名字不在那次查询结果里的会被程序删掉。info 照抄工具结果里这一行的字段。"),
    "inputSchema": {"type": "object", "properties": {
        "attractions": {"type": "array", "items": _ITEM}, "restaurants": {"type": "array", "items": _ITEM},
        "hotels": {"type": "array", "items": _ITEM},
    }},
    "paging": False,
}
CARD_TOOL = {
    "name": "write_card",
    "description": ("把用户需求整理成需求卡，全组都会看到。可以多次调用，后一次覆盖前一次。"
                    "只写用户明确说过的硬要求，偏好写进 preferences。"),
    "inputSchema": {"type": "object", "properties": {
        "card": {"type": "object", "description": (
            "需求卡：start_city、target_city、days、people_number、"
            "hard{budget, must_visit, attraction_types, must_eat, cuisines, hotel_features, intercity_transport, "
            "innercity_transport, other}、preferences{pace, notes}。取值：budget 是数字（元，全部人合计）或 null；"
            "must_visit / attraction_types / must_eat / cuisines / hotel_features / other / notes 都是字符串列表；"
            "intercity_transport 只能是 \"train\"、\"airplane\" 或 null；innercity_transport 只能是 \"walk\"、"
            "\"metro\"、\"taxi\" 或 null；pace 只能是 \"relaxed\"、\"normal\"、\"intense\" 或 null。"
            "用户没说的一律写 null 或空列表，不要写中文说明。")},
    }, "required": ["card"]},
    "paging": False,
}
# -- stage 9 tools (chatkit.py / memory.py; Cat Café F167, F225, F236, F102, F287) --------------
HOLD_TOOL = {
    "name": "hold_ball",
    "description": ("持球：事情还在你手上，但要等一个条件（等几秒、等某版表态齐、等新提案、等候选更新）。"
                    "程序在条件满足或到时限时叫醒你，并提醒你醒来要做什么。每人每次运行最多 3 次，"
                    "新的持球会替换你上一次的。不要用它代替 @ 或 ask：需要别人做事就直接找人。"),
    "inputSchema": {"type": "object", "properties": {
        "reason": {"type": "string", "description": "在等什么"},
        "next_step": {"type": "string", "description": "醒来后第一件事做什么"},
        "wait_for": {"type": "string", "enum": ["seconds", "votes", "plan", "candidates"]},
        "seconds": {"type": "integer", "minimum": 5, "maximum": 180, "description": "wait_for=seconds 时等几秒"},
        "version": {"type": "integer", "description": "wait_for=votes 时等哪一版的表态"},
    }, "required": ["reason", "next_step", "wait_for"]},
    "paging": False,
}
HANDOFF_TOOL = {
    "name": "handoff",
    "description": ("把事情交给一位队友（和回复里行首写 @名字 效果相同，同一轮只会叫一次）。"
                    "message 写清楚要对方做什么。"),
    "inputSchema": {"type": "object", "properties": {
        "to": {"type": "string", "enum": list(ROLES)},
        "message": {"type": "string", "description": "要对方做什么，一两句话"},
    }, "required": ["to", "message"]},
    "paging": False,
}
NOTE_TOOL = {
    "name": "write_handoff",
    "description": ("给下一段会话的自己写交接说明（五段）。你的对话太长时程序会封存它、下次从头开始，"
                    "那时你只能看到这份说明和群里的记录。被提醒时请写。"),
    "inputSchema": {"type": "object", "properties": {
        "done": {"type": "string", "description": "已经做了什么"},
        "state": {"type": "string", "description": "现在的状态（版本、表态、缺什么）"},
        "open_questions": {"type": "string", "description": "还没解决的问题"},
        "next_step": {"type": "string", "description": "下一步做什么"},
        "pitfalls": {"type": "string", "description": "要避开的坑"},
    }, "required": ["done", "state", "next_step"]},
    "paging": False,
}
READ_TOOL = {
    "name": "read_messages",
    "description": "按编号读取群聊消息的全文（群聊记录里只显示摘要或最近的消息时用）。",
    "inputSchema": {"type": "object", "properties": {
        "seqs": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 10},
    }, "required": ["seqs"]},
    "paging": False,
}
SEARCH_THREAD_TOOL = {
    "name": "search_thread",
    "description": "在本次群聊的全部消息里按文字搜索，返回编号和片段；不确定之前谁说过什么时先搜，不要猜。",
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 10},
    }, "required": ["query"]},
    "paging": False,
}
REVIEW_TOOL = {
    "name": "review_verdict",
    "description": ("交付前审查的结论。pass：这一版可以交给程序判定；block：有违背用户原话的地方，"
                    "quote 必须一字不差地引用用户原话里被违背的那句。"),
    "inputSchema": {"type": "object", "properties": {
        "version": {"type": "integer"}, "verdict": {"type": "string", "enum": ["pass", "block"]},
        "quote": {"type": "string"}, "reason": {"type": "string"},
    }, "required": ["version", "verdict"]},
    "paging": False,
}
EVIDENCE_TOOL = {
    "name": "search_evidence",
    "description": "在以前开发样本的运行记录里搜索相似问题和做法（只返回片段和出处）。",
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 8},
    }, "required": ["query"]},
    "paging": False,
}
WRITE_NOTE_TOOL = {
    "name": "write_note",
    "description": "往你自己的笔记本里记一条以后用得上的经验（一两句，具体到做法）。",
    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    "paging": False,
}
LESSON_TOOL = {
    "name": "read_lesson",
    "description": "读取一条经验提示的全文（坑 / 根因 / 触发条件 / 修复 / 防护 / 来源 / 原理）。",
    "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    "paging": False,
}
# -- strict roles (approach G): the steward owns the money ------------------------------------
BUDGET_CATEGORIES = {"intercity": "城际交通", "hotel": "住宿", "food": "餐饮", "attractions": "门票",
                     "local": "市内交通"}
BUDGET_TOOL = {
    "name": "set_budget",
    "description": ("（管家专用）把总预算拆成五类上限并贴到群里：intercity 城际交通、hotel 住宿、food 餐饮、"
                    "attractions 门票、local 市内交通（单位元，全部人数合计）。用户没给预算就按常理估一个并说明。"
                    "导游和司机会按这个分配选东西；可以多次调用，后一次覆盖前一次。"),
    "inputSchema": {"type": "object", "properties": {
        **{key: {"type": "number", "minimum": 0, "description": f"{label}上限（元）"}
           for key, label in BUDGET_CATEGORIES.items()},
        "note": {"type": "string", "description": "一句话说明怎么分的"},
    }, "required": list(BUDGET_CATEGORIES)},
    "paging": False,
}
COST_TOOL = {
    "name": "cost_breakdown",
    "description": ("（管家专用）按五类算一版行程的实际花费，和预算分配、总预算对比，列出超支的类别。"
                    "不传 plan 就算群里最新一版提案。别人问「钱够不够」「这家酒店贵不贵」时用它回答。"),
    "inputSchema": {"type": "object", "properties": {
        "plan": {"type": "object", "description": "完整行程 JSON（可省略：用最新提案）"},
    }},
    "paging": False,
}
BUDGET_TOOLS = (BUDGET_TOOL, COST_TOOL)
# who to ask instead, when a strict role reaches for a tool that is not theirs
TOOL_HINTS = {"propose_plan": ("driver", "排行程和提交方案是司机的事"),
              "share_candidates": ("guide", "查地点、加候选是导游的事"),
              "write_card": ("steward", "需求卡由管家维护"),
              "set_budget": ("steward", "预算由管家分配"), "cost_breakdown": ("steward", "算钱是管家的事"),
              "choose_hotel": ("steward", "住宿由管家按预算选定"), "share_day_outline": ("guide", "每天的游览骨架由导游排"),
              "fill_routes": ("driver", "补路线和费用是司机的事")}
ROLE_LABEL = {"steward": "管家", "guide": "导游", "driver": "司机"}
STAGE9_TOOLS = (HOLD_TOOL, HANDOFF_TOOL, NOTE_TOOL, READ_TOOL, SEARCH_THREAD_TOOL)
OPTIONAL_TOOLS = {"review": REVIEW_TOOL, "evidence": EVIDENCE_TOOL, "notebook": WRITE_NOTE_TOOL,
                  "cues": LESSON_TOOL}

COMMON_TOOLS = (ASK_TOOL, PROPOSE_TOOL, VOTE_TOOL, CHECK_TOOL)
ROLE_EXTRA_TOOLS = {"steward": (CARD_TOOL,), "guide": (SHARE_TOOL,), "driver": ()}
CHAT_TOOL_NAMES = frozenset(tool["name"] for tool in (*COMMON_TOOLS, SHARE_TOOL, CARD_TOOL, *STAGE9_TOOLS,
                                                      *OPTIONAL_TOOLS.values(), *BUDGET_TOOLS)) | DIVISION_TOOL_NAMES


def boundary_hint(role: str, name: str) -> str:
    """Strict roles: the refusal tells the role whom to ask instead of just saying no."""
    from .roles import TOOL_OWNER
    owner, why = TOOL_HINTS.get(name, (TOOL_OWNER.get(name), None))
    if owner is None or owner == role:
        return f"{ROLE_LABEL.get(role, role)}不能使用 {name}"
    why = why or {"guide": "景点、餐厅、住宿的查询（含营业时间、坐标、价格）归导游",
                  "driver": "城际交通和路线归司机"}[owner]
    return (f"越权：{ROLE_LABEL.get(role, role)}不能使用 {name}（{why}）。"
            f"请用 ask 问 @{ROLE_LABEL[owner]}，或在回复里单独一行 @{ROLE_LABEL[owner]} 请 TA 处理。")


def tools_for(role: str, options: frozenset[str] | set[str] = frozenset(), *, stage9: bool = True) -> list[dict]:
    """The chat tools one role may call; `options` switches on the optional ones."""
    tools = [*COMMON_TOOLS, *ROLE_EXTRA_TOOLS[role]]
    if "strict" in options:  # approach G: only the driver proposes; the steward owns the budget tools
        tools = [tool for tool in tools if tool["name"] != "propose_plan" or role == "driver"]
        if role == "steward":
            tools += BUDGET_TOOLS
        tools += DIVISION_TOOLS[role]  # the guide outlines days, the steward picks the hotel, code fills routes
    if stage9:
        tools += STAGE9_TOOLS
    tools += [OPTIONAL_TOOLS[name] for name in ("review", "evidence", "notebook", "cues") if name in options]
    return tools


class Room(Protocol):
    """What the hub needs from the chat room (chatroom.Room implements it)."""
    def tool_ask(self, invocation: "Invocation", targets: list[str], question: str) -> dict[str, Any]: ...
    def tool_propose(self, invocation: "Invocation", plan: dict[str, Any], summary: str) -> dict[str, Any]: ...
    def tool_vote(self, invocation: "Invocation", version: int, decision: str, reason: str) -> dict[str, Any]: ...
    def tool_check(self, invocation: "Invocation", plan: dict[str, Any]) -> dict[str, Any]: ...
    def tool_share(self, invocation: "Invocation", items: dict[str, Any], evidence: list[dict]) -> dict[str, Any]: ...
    def tool_card(self, invocation: "Invocation", card: dict[str, Any]) -> dict[str, Any]: ...


@dataclass
class Invocation:
    """One turn of one role: who it is, its credentials, and what it did through the hub."""
    id: str
    token: str
    role: str
    chain: tuple[str, ...] = ()          # ask chain this turn is answering (empty: not answering)
    asked: set[str] = field(default_factory=set)   # roles this turn asked (cross-path @ dedupe)
    worked: bool = False                 # real work happened (breaks ping-pong streaks)
    seen: int = 0                        # last chat message seq this turn has read (freshness gate)
    routed: bool = False                 # asked, voted, proposed, held or handed off (false-finish guard)
    view: dict = field(default_factory=dict)  # what this turn was shown (session bookkeeping)
    stop: threading.Event = field(default_factory=threading.Event)
    active: bool = True


class CallbackHub:
    """Credentials + dispatch for the chat tools (Cat Café callback routes)."""

    EXTRA = frozenset(tool["name"] for tool in (*STAGE9_TOOLS, *OPTIONAL_TOOLS.values(), *BUDGET_TOOLS)) \
        | DIVISION_TOOL_NAMES

    def __init__(self, room: Room, *, options: frozenset[str] | set[str] = frozenset(), stage9: bool = True):
        self.room = room
        self.options = frozenset(options)
        self.stage9 = stage9
        self._lock = threading.Lock()
        self._live: dict[str, Invocation] = {}
        self._count = 0
        self.refused = 0
        self.usage: dict[tuple[str, str], int] = {}   # E3: (role, tool) -> calls

    def tools(self, role: str) -> list[dict]:
        return tools_for(role, self.options, stage9=self.stage9)

    def find(self, invocation_id: str) -> Invocation | None:
        with self._lock:
            return self._live.get(invocation_id)

    def issue(self, role: str, *, chain: tuple[str, ...] = ()) -> Invocation:
        with self._lock:
            self._count += 1
            invocation = Invocation(f"inv-{self._count:03d}-{role}", secrets.token_hex(8), role, tuple(chain))
            self._live[invocation.id] = invocation
            return invocation

    def revoke(self, invocation: Invocation) -> None:
        with self._lock:
            invocation.active = False
            self._live.pop(invocation.id, None)

    def live(self) -> list[Invocation]:
        with self._lock:
            return list(self._live.values())

    def call(self, invocation_id: str, token: str, name: str, arguments: dict[str, Any],
             evidence: list[dict] | None = None) -> dict[str, Any]:
        with self._lock:
            invocation = self._live.get(invocation_id)
            valid = invocation is not None and secrets.compare_digest(invocation.token, token)
            if not valid:
                self.refused += 1
        if not valid:
            return {"status": "forbidden", "error": "stale_invocation：这次发言已经结束或凭证无效，工具调用被拒绝"}
        allowed = {tool["name"] for tool in self.tools(invocation.role)}
        if name not in allowed:
            if "strict" in self.options:
                return self.room.boundary_refused(invocation, name)
            return {"status": "forbidden", "error": f"{invocation.role} 不能使用 {name}"}
        with self._lock:
            key = (invocation.role, name)
            self.usage[key] = self.usage.get(key, 0) + 1
        if name in self.EXTRA:
            return self.room.call_tool(invocation, name, arguments)
        if name == "ask":
            targets = arguments.get("to")
            if isinstance(targets, str):
                targets = [targets]
            question = arguments.get("question")
            if not isinstance(targets, list) or not targets or any(t not in ROLES for t in targets):
                return {"status": "invalid_input", "error": "to 是非空列表，元素只能是 steward / guide / driver"}
            if not isinstance(question, str) or not question.strip():
                return {"status": "invalid_input", "error": "question 不能为空"}
            if len(question) > MAX_QUESTION_CHARS:
                return {"status": "invalid_input", "error": f"问题太长，请控制在 {MAX_QUESTION_CHARS} 字以内"}
            private = bool(arguments.get("private"))
            if private:
                return self.room.tool_ask(invocation, list(dict.fromkeys(targets)), question.strip(), private=True)
            return self.room.tool_ask(invocation, list(dict.fromkeys(targets)), question.strip())
        if name == "vote":
            version, decision = arguments.get("version"), arguments.get("decision")
            reason = arguments.get("reason") or ""
            if type(version) is not int or decision not in ("agree", "object") or not isinstance(reason, str):
                return {"status": "invalid_input", "error": "version 是整数，decision 是 agree 或 object"}
            if decision == "object" and not reason.strip():
                return {"status": "invalid_input", "error": "反对时必须写 reason：哪里不行、希望怎么改"}
            basis, quote = arguments.get("basis"), arguments.get("quote")
            if basis is not None or quote is not None:
                return self.room.tool_vote(invocation, version, decision, reason.strip(),
                                           basis=basis if isinstance(basis, str) else None,
                                           quote=quote.strip() if isinstance(quote, str) else None)
            return self.room.tool_vote(invocation, version, decision, reason.strip())
        if name == "share_candidates":
            return self.room.tool_share(invocation, arguments, evidence or [])
        if name == "write_card":
            card = _object(arguments.get("card"))
            if card is None:
                return {"status": "invalid_input", "error": "card 必须是 JSON 对象"}
            return self.room.tool_card(invocation, card)
        plan = _object(arguments.get("plan"))
        if plan is None and arguments.get("plan") is None:  # no plan given: the role's fill_routes draft
            draft = getattr(self.room, "draft_for", None)
            plan = draft(invocation) if callable(draft) else None
        if plan is None or not isinstance(plan.get("itinerary"), list):
            return {"status": "invalid_input", "error": "plan 必须是完整行程的 JSON 对象（含 itinerary 列表）"}
        if name == "propose_plan":
            summary = arguments.get("summary") if isinstance(arguments.get("summary"), str) else ""
            return self.room.tool_propose(invocation, plan, summary.strip())
        return self.room.tool_check(invocation, plan)


def _object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


class ChatDesk:
    """A role's inventory tools plus the chat tools; ToolService's interface (catalog / call).

    Inventory results are kept (as `evidence`) so share_candidates can check that every
    shared name really appeared in the query it cites, the same grounding rule as the
    team mode's candidate lists.
    """

    def __init__(self, base: Any, hub: CallbackHub, invocation: Invocation):
        self.base = base
        self.hub = hub
        self.invocation = invocation
        self.role = invocation.role
        self.evidence: list[dict[str, str]] = []

    def catalog(self) -> dict[str, Any]:
        result = self.base.catalog()
        if result.get("status") != "ok":
            return result
        return {**result, "tools": [*result["tools"], *self.hub.tools(self.role)]}

    def interrupts(self) -> str | None:
        """Stage 9 B6: news for this role that arrived during its turn (None: nothing)."""
        hook = getattr(self.hub.room, "interrupts", None)
        return hook(self.invocation) if callable(hook) else None

    def call(self, name: str, arguments: dict, **paging: Any) -> dict[str, Any]:
        if name in CHAT_TOOL_NAMES:
            return self.hub.call(self.invocation.id, self.invocation.token, name, arguments, self.evidence)
        result = self.base.call(name, arguments, **paging)
        if result.get("status") == "forbidden" and "strict" in self.hub.options:
            return self.hub.room.boundary_refused(self.invocation, name)
        with self.hub._lock:
            key = (self.role, name)
            self.hub.usage[key] = self.hub.usage.get(key, 0) + 1
        if result.get("status") == "ok":
            self.invocation.worked = True
            self.evidence.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
        return result


# -- group questions (Cat Café MultiMentionOrchestrator) ----------------------------------

@dataclass
class AskRequest:
    id: str
    asker: str
    question: str
    state: MultiAsk
    chain: tuple[str, ...]
    deadline: float
    delivered: bool = False

    def summary(self) -> dict[str, Any]:
        return {"request_id": self.id, "asker": self.asker, "chain": list(self.chain),
                **self.state.summary(),
                "answers": {role: answer.get("text") for role, answer in self.state.answers.items()}}


class AskBook:
    """All group questions of one run; thread-safe."""

    def __init__(self, *, timeout: float, max_per_role: int = 4, clock: Any = time.monotonic):
        self.timeout = timeout
        self.max_per_role = max_per_role
        self.clock = clock
        self._lock = threading.Lock()
        self.requests: dict[str, AskRequest] = {}
        self._keys: dict[tuple, str] = {}
        self.used = {role: 0 for role in ROLES}

    def check(self, invocation: Invocation, targets: list[str]) -> str | None:
        """Why this ask may not go out, or None."""
        if invocation.role in targets:
            return "不能问自己"
        if len(targets) > MAX_ASK_TARGETS:
            return f"一次最多问 {MAX_ASK_TARGETS} 人"
        chain = (*invocation.chain, invocation.role) if invocation.chain else (invocation.role,)
        if len(chain) > MAX_ASK_DEPTH:
            return (f"问链已到 {MAX_ASK_DEPTH} 层（{' → '.join(chain)}），不能再往下问；"
                    "请直接把你知道的写进回答，不确定的就说明")
        looped = [role for role in targets if role in chain]
        if looped:
            return (f"{'、'.join(looped)} 正在等你的回答（问链 {' → '.join(chain)}），不要反问；"
                    "要说的直接写在回答里")
        with self._lock:
            if self.used[invocation.role] >= self.max_per_role:
                return f"提问次数已用完（每人每次运行 {self.max_per_role} 次），请用现有信息继续"
        return None

    def open(self, invocation: Invocation, targets: list[str], question: str) -> tuple[AskRequest, bool]:
        """Register a question; returns (request, is_new). The same question again is not new."""
        key = (invocation.role, tuple(sorted(targets)), "".join(question.split()).rstrip("？?。."))
        chain = (*invocation.chain, invocation.role) if invocation.chain else (invocation.role,)
        with self._lock:
            if key in self._keys:
                return self.requests[self._keys[key]], False
            self.used[invocation.role] += 1
            request = AskRequest(f"ask-{len(self.requests) + 1:03d}", invocation.role, question,
                                 MultiAsk(tuple(targets), question), chain, self.clock() + self.timeout)
            request.state.start()
            self.requests[request.id] = request
            self._keys[key] = request.id
            return request, True

    def record(self, request_id: str, role: str, answer: dict[str, Any]) -> bool:
        """True when the answer counted; False when it was late, duplicate or not asked."""
        request = self.requests.get(request_id)
        return request is not None and request.state.record(role, answer)

    def due(self) -> list[AskRequest]:
        """Requests that just reached an end (all answered, or past the deadline), once each."""
        now = self.clock()
        ready = []
        with self._lock:
            for request in self.requests.values():
                if request.delivered:
                    continue
                if request.state.status not in TERMINAL and now >= request.deadline:
                    request.state.expire()
                if request.state.status in TERMINAL:
                    request.delivered = True
                    ready.append(request)
        return ready

    def expire_all(self) -> None:
        with self._lock:
            for request in self.requests.values():
                if request.state.status not in TERMINAL:
                    request.state.expire()

    def open_requests(self) -> list[AskRequest]:
        with self._lock:
            return [request for request in self.requests.values() if not request.delivered]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            statuses: dict[str, int] = {}
            for request in self.requests.values():
                statuses[request.state.status] = statuses.get(request.state.status, 0) + 1
            return {"asks": len(self.requests), "by_status": statuses, "per_role": dict(self.used),
                    "late_answers": sum(len(request.state.late) for request in self.requests.values()),
                    "complete": sum(request.state.status == DONE for request in self.requests.values())}


# -- E1: the same callbacks over HTTP (Cat Café /api/callbacks/*) ---------------------------------

class CallbackServer:
    """POST /api/callbacks/<tool> with {"invocationId", "callbackToken", "arguments"}.

    This is how a role that runs as a separate process (a CLI agent with an MCP client,
    as every cat is in Cat Café) reaches the room: `travel mcp --callback URL` turns the
    chat tools into MCP tools whose calls are forwarded here, with the credentials the
    turn was started with (environment TRAVEL_INVOCATION_ID / TRAVEL_CALLBACK_TOKEN).
    GET /api/callbacks lists the tools of a live invocation. Bound to 127.0.0.1 only."""

    def __init__(self, hub: CallbackHub, *, port: int = 0):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # quiet
                return

            def _reply(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                ident = self.headers.get("X-Invocation-Id", "")
                invocation = hub.find(ident)
                if invocation is None or not secrets.compare_digest(invocation.token,
                                                                     self.headers.get("X-Callback-Token", "")):
                    self._reply(403, {"status": "forbidden", "error": "stale_invocation"})
                    return
                self._reply(200, {"status": "ok", "role": invocation.role, "tools": hub.tools(invocation.role)})

            def do_POST(self) -> None:  # noqa: N802
                prefix = "/api/callbacks/"
                if not self.path.startswith(prefix):
                    self._reply(404, {"status": "not_found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                except (ValueError, json.JSONDecodeError):
                    self._reply(400, {"status": "invalid_input", "error": "body must be JSON"})
                    return
                name = self.path[len(prefix):]
                if name not in CHAT_TOOL_NAMES:
                    self._reply(404, {"status": "not_found", "error": f"no chat tool {name}"})
                    return
                result = hub.call(str(body.get("invocationId", "")), str(body.get("callbackToken", "")), name,
                                  body.get("arguments") if isinstance(body.get("arguments"), dict) else {})
                server.calls += 1
                self._reply(403 if result.get("status") == "forbidden" else 200, result)

        self.calls = 0
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="travel-callbacks", daemon=True)

    def start(self) -> "CallbackServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def forward(url: str, invocation_id: str, token: str, name: str, arguments: dict[str, Any],
            timeout: float = 30.0) -> dict[str, Any]:
    """Client side of CallbackServer (used by the MCP bridge)."""
    import urllib.error
    import urllib.request

    data = json.dumps({"invocationId": invocation_id, "callbackToken": token, "arguments": arguments},
                      ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(f"{url.rstrip('/')}/api/callbacks/{name}", data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read() or b"{}")
        except json.JSONDecodeError:
            return {"status": "error", "error": f"HTTP {exc.code}"}
    except OSError as exc:
        return {"status": "error", "error": f"callback unreachable: {exc}"}
