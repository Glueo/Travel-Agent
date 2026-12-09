"""Stage 9: the Cat Café pieces the group chat was still missing (see docs/chat-mechanisms.md).

Everything here is plain bookkeeping that chatroom.Room wires in; no model calls.

  SessionBook     B1/B2  a role keeps its own conversation across turns (Cat Café F065/F024
                         session chain): the first turn is "cold" (full briefing), later turns
                         are "hot" (only what changed since the role last spoke). Old tool
                         results are folded to stubs; past `max_chars` the session is sealed
                         and the next turn starts cold again, carrying the role's handoff note
                         (B3, Cat Café F225 five-part handoff).
  HoldBook        A1     hold_ball (Cat Café F167 C1): "the ball stays with me, wake me when
                         X". At most `max_per_role` holds per run; a new hold replaces the
                         role's previous one; every hold has a fallback deadline, so a hold
                         can never stall the room.
  false_finish    A2     a reply that sounds like it hands work on (or claims a result) but
                         routes nobody: no @, no ask, no vote, no proposal, no hold (Cat Café
                         F167 C2 "forced pass / false finish" guard).
  text_tool_calls E4     a tool call written as text instead of called ("propose_plan({...})",
                         "<tool_call>"), which silently does nothing.
  ROSTER          A3     each role's duty and restrictions as data (Cat Café F167 Phase E: the
                         restrictions are injected for both the speaker and the target).
  STATE TABLES    H3     the hold and session lifecycles as explicit transition tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import threading
import time
from typing import Any, Callable

from .context import stub

ROLES = ("steward", "guide", "driver")

# -- A3: who does what (rendered into every cold briefing, with the model behind each role) ----

ROSTER: dict[str, dict[str, Any]] = {
    "steward": {"duty": "读懂用户原话，写需求卡（write_card），审行程有没有违背用户原话",
                "cannot": ["查询库存（没有库存工具）", "替司机排行程细节"],
                "ask_me": "用户某句话是什么意思、哪些是硬要求"},
    "guide": {"duty": "查景点、餐厅、住宿，用 share_candidates 加进全组候选清单",
              "cannot": ["查交通（没有交通工具）", "把清单以外的地点写进行程"],
              "ask_me": "某类地点有没有、营业时间、人均价"},
    "driver": {"duty": "查城际和市内交通，把候选排成完整行程，用 propose_plan 提交",
               "cannot": ["使用候选清单以外的景点、餐厅、住宿", "改写交通查询结果"],
               "ask_me": "交通怎么走、时间排不排得开"},
}

# Approach G (strict roles): narrower duties; what a role cannot do it must ask the owner for
STRICT_ROSTER: dict[str, dict[str, Any]] = {
    "steward": {"duty": "写需求卡（write_card），用 set_budget 把预算拆成五类，用 choose_hotel 从候选里按预算选住宿，"
                        "用 cost_breakdown 算每版花费、哪类超支；审行程有没有违背用户原话",
                "cannot": ["查询库存", "排行程或提交方案（只有司机能 propose_plan）"],
                "ask_me": "用户某句话是什么意思、预算怎么分、住哪家、这一版超没超支"},
    "guide": {"duty": "查景点、餐厅、住宿（含营业时间、坐标、价格），用 share_candidates 加进候选清单，"
                      "用 share_day_outline 排好每天的游览骨架（顺序和大致时段）",
              "cannot": ["查交通", "排具体路线或提交方案", "算总花费（问管家）"],
              "ask_me": "某地点几点开门、在哪、多少钱，每天怎么安排顺序"},
    "driver": {"duty": "查城际交通，按导游的骨架和管家选的住宿写出行程（只写顺序和时间），用 fill_routes 让程序补全部路线和费用，"
                       "check_plan 后用 propose_plan 提交",
               "cannot": ["查营业时间、坐标、价格（问导游）", "判断钱够不够（问管家）", "使用候选清单以外的地点"],
               "ask_me": "交通怎么走、几点到几点走、时间排不排得开"},
}


def render_roster(models: dict[str, str | None], names: dict[str, str], roster: dict[str, dict] = ROSTER) -> list[str]:
    lines = ["群成员（职责与限制）："]
    for role in ROLES:
        item = roster[role]
        model = models.get(role) or "?"
        lines.append(f"- {names[role]}（{role}，模型 {model}）：{item['duty']}；不能：{'、'.join(item['cannot'])}；"
                     f"可以问 TA：{item['ask_me']}")
    return lines


# -- H3: lifecycles as tables ---------------------------------------------------------------

HOLD_TRANSITIONS: dict[str, frozenset[str]] = {
    "holding": frozenset({"woken", "replaced", "expired", "cancelled"}),
    "woken": frozenset(), "replaced": frozenset(), "expired": frozenset(), "cancelled": frozenset(),
}
SESSION_TRANSITIONS: dict[str, frozenset[str]] = {
    "cold": frozenset({"hot", "cold", "sealed"}),  # a failed first turn stays cold
    "hot": frozenset({"hot", "sealed"}),
    "sealed": frozenset({"cold"}),             # after a seal the next turn starts cold (bootstrap)
}


class InvalidTransition(ValueError):
    pass


def _move(table: dict[str, frozenset[str]], current: str, target: str) -> str:
    if target not in table.get(current, frozenset()):
        raise InvalidTransition(f"{current} -> {target}")
    return target


# -- B1/B2/B3: per-role session continuity --------------------------------------------------

HANDOFF_PARTS = ("done", "state", "open_questions", "next_step", "pitfalls")
HANDOFF_TITLES = {"done": "已经做了", "state": "现在的状态", "open_questions": "还没解决的问题",
                  "next_step": "下一步", "pitfalls": "要避开的坑"}


def _size(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, ensure_ascii=False))


@dataclass
class RoleSession:
    history: list[dict[str, Any]] = field(default_factory=list)  # messages after the system prompt
    status: str = "cold"
    generation: int = 1
    seen_seq: int = 0                 # last chat message this role has been shown
    card_key: str | None = None       # what it last saw of the card / candidates / plan
    candidates_version: int = -1
    plan_key: str | None = None
    note: dict[str, str] | None = None
    sealed_sizes: list[int] = field(default_factory=list)
    turns: int = 0


FOLD_ARGUMENT_CHARS = 1200  # a finished tool call whose arguments are longer is kept as a one-line stub


def fold_arguments(message: dict[str, Any]) -> dict[str, Any]:
    """A finished turn's big tool-call arguments (whole plans sent to check_plan / propose_plan, candidate
    lists) are resent with every later call; keep a stub that says what it was and where the full text is."""
    calls = message.get("tool_calls") if message.get("role") == "assistant" else None
    if not calls:
        return message
    changed, folded = False, []
    for call in calls:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str) and len(arguments) > FOLD_ARGUMENT_CHARS and '"folded": true' not in arguments:
            try:
                data = json.loads(arguments)
            except ValueError:
                data = {}
            plan = data.get("plan") if isinstance(data, dict) else None
            days = len(plan.get("itinerary") or []) if isinstance(plan, dict) else None
            stub = {"folded": True, "chars": len(arguments),
                    "note": (f"已折叠：{function.get('name')} 的完整参数（{days} 天行程）" if days is not None
                             else f"已折叠：{function.get('name')} 的完整参数") +
                            "；原文在群里的提案 / 运行记录里，需要时用 read_messages 查"}
            if isinstance(data, dict) and isinstance(data.get("summary"), str):
                stub["summary"] = data["summary"][:200]
            call = {**call, "function": {**function, "arguments": json.dumps(stub, ensure_ascii=False)}}
            changed = True
        folded.append(call)
    return {**message, "tool_calls": folded} if changed else message


class SessionBook:
    """mode 'continue' (Cat Café default) or 'fresh' (every turn cold, the stage-8 behaviour)."""

    def __init__(self, mode: str = "continue", *, max_chars: int = 60000, warn_ratio: float = 0.85,
                 keep_recent_tools: int = 4, role_modes: dict[str, str] | None = None,
                 role_chars: dict[str, int] | None = None):
        """role_modes / role_chars: per-role strategy and seal size (Cat Café F33: each breed its own recipe,
        e.g. a reviewer that only judges the current state needs no memory, a planner needs continuity)."""
        modes = {role: (role_modes or {}).get(role, mode) for role in ROLES}
        if any(value not in ("continue", "fresh") for value in modes.values()):
            raise ValueError("session mode must be continue or fresh")
        self.mode = mode
        self.modes = modes
        self.max_chars = max_chars
        self.role_chars = {role: (role_chars or {}).get(role, max_chars) for role in ROLES}
        self.warn_ratio = warn_ratio
        self.keep_recent_tools = keep_recent_tools
        self._lock = threading.Lock()
        self.sessions = {role: RoleSession() for role in ROLES}
        self.seals = 0
        self.folded = 0

    def get(self, role: str) -> RoleSession:
        return self.sessions[role]

    def prepare(self, role: str) -> tuple[list[dict[str, Any]], bool]:
        """(history to put before the new turn, whether this turn is cold)."""
        with self._lock:
            session = self.sessions[role]
            if session.status == "sealed":
                session.status = _move(SESSION_TRANSITIONS, "sealed", "cold")
            if self.modes[role] == "fresh" or session.status != "hot":
                return [], True
            return list(session.history), False

    def near_limit(self, role: str) -> bool:
        with self._lock:
            session = self.sessions[role]
            return (self.modes[role] == "continue"
                    and _size(session.history) >= self.role_chars[role] * self.warn_ratio)

    def absorb(self, role: str, messages: list[dict[str, Any]], carried: int) -> dict[str, Any] | None:
        """A turn completed. `messages` is the loop transcript ([system, *carried, user, ...]).
        Returns a seal record when the session was sealed."""
        if self.modes[role] == "fresh":
            with self._lock:
                self.sessions[role].turns += 1
            return None
        with self._lock:
            session = self.sessions[role]
            new = [message for message in messages[1 + carried:] if message.get("role") != "system"]
            history = session.history[:carried] + new if carried else new
            history = self._fold(history)
            session.turns += 1
            if not new:
                return None
            if _size(history) > self.role_chars[role]:
                size = _size(history)
                session.status = _move(SESSION_TRANSITIONS, session.status, "sealed")
                session.sealed_sizes.append(size)
                session.history = []
                session.generation += 1
                self.seals += 1
                return {"role": role, "generation": session.generation, "chars": size}
            session.history = history
            session.status = _move(SESSION_TRANSITIONS, session.status, "hot")
            return None

    def _fold(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tool_positions = [index for index, message in enumerate(history) if message.get("role") == "tool"]
        old = tool_positions[:-self.keep_recent_tools] if self.keep_recent_tools else tool_positions
        result = [fold_arguments(message) for message in history]
        self.folded += sum(1 for a, b in zip(history, result) if a is not b)
        for index in old:
            content = result[index].get("content")
            if isinstance(content, str) and '"folded": true' not in content:
                result[index] = {**result[index], "content": stub(content)}
                self.folded += 1
        return result

    def write_note(self, role: str, note: dict[str, str]) -> dict[str, str]:
        with self._lock:
            self.sessions[role].note = dict(note)
            return self.sessions[role].note

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"mode": self.mode, "modes": dict(self.modes), "seal_chars": dict(self.role_chars), "seals": self.seals, "folded_tool_results": self.folded,
                    "generations": {role: s.generation for role, s in self.sessions.items()},
                    "history_chars": {role: _size(s.history) for role, s in self.sessions.items()},
                    "handoff_notes": sum(s.note is not None for s in self.sessions.values())}


def render_note(note: dict[str, str] | None) -> list[str]:
    if not note:
        return []
    return ["你上一段会话留下的交接说明："] + [f"- {HANDOFF_TITLES[key]}：{note.get(key) or '（无）'}"
                                              for key in HANDOFF_PARTS]


# -- A1: hold_ball ----------------------------------------------------------------------------

HOLD_KINDS = ("seconds", "votes", "plan", "candidates")


@dataclass
class Hold:
    id: str
    role: str
    reason: str
    next_step: str
    kind: str
    target: Any
    placed_at: float
    deadline: float
    snapshot: dict[str, int]
    status: str = "holding"
    history: list[str] = field(default_factory=lambda: ["holding"])

    def move(self, target: str) -> None:
        self.status = _move(HOLD_TRANSITIONS, self.status, target)
        self.history.append(target)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "role": self.role, "reason": self.reason, "next_step": self.next_step,
                "kind": self.kind, "target": self.target, "status": self.status, "history": list(self.history)}


class HoldBook:
    """At most one live hold per role; `max_per_role` holds per role per run (Cat Café: 3)."""

    def __init__(self, *, max_per_role: int = 3, max_wait: float = 180.0, clock: Callable[[], float] = time.monotonic):
        self.max_per_role = max_per_role
        self.max_wait = max_wait
        self.clock = clock
        self._lock = threading.Lock()
        self.holds: list[Hold] = []
        self.used = {role: 0 for role in ROLES}

    def place(self, role: str, reason: str, next_step: str, kind: str, target: Any,
              snapshot: dict[str, int]) -> tuple[Hold | None, str | None, Hold | None]:
        """(hold, refusal, replaced hold)."""
        if kind not in HOLD_KINDS:
            return None, f"wait_for 只能是 {'/'.join(HOLD_KINDS)}", None
        if not reason.strip() or not next_step.strip():
            return None, "持球要写清 reason（在等什么）和 next_step（醒来后做什么）", None
        now = self.clock()
        wait = self.max_wait
        if kind == "seconds":
            if not isinstance(target, (int, float)) or not 5 <= target <= self.max_wait:
                return None, f"seconds 要在 5–{int(self.max_wait)} 之间", None
            wait = float(target)
        with self._lock:
            if self.used[role] >= self.max_per_role:
                return None, f"持球次数已用完（每人每次运行 {self.max_per_role} 次），请直接推进或交给别人", None
            replaced = None
            for hold in self.holds:
                if hold.role == role and hold.status == "holding":
                    hold.move("replaced")
                    replaced = hold
            self.used[role] += 1
            hold = Hold(f"hold-{len(self.holds) + 1:03d}", role, reason.strip(), next_step.strip(), kind, target,
                        now, now + wait, dict(snapshot))
            self.holds.append(hold)
            return hold, None, replaced

    def due(self, probe: Callable[[Hold], bool]) -> list[Hold]:
        """Holds whose condition is met (woken) or whose deadline passed (expired, also woken up)."""
        now = self.clock()
        ready = []
        with self._lock:
            for hold in self.holds:
                if hold.status != "holding":
                    continue
                if hold.kind != "seconds" and probe(hold):
                    hold.move("woken")
                    ready.append(hold)
                elif now >= hold.deadline:
                    hold.move("woken" if hold.kind == "seconds" else "expired")
                    ready.append(hold)
        return ready

    def cancel_all(self) -> None:
        with self._lock:
            for hold in self.holds:
                if hold.status == "holding":
                    hold.move("cancelled")

    def live(self) -> list[Hold]:
        with self._lock:
            return [hold for hold in self.holds if hold.status == "holding"]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            by_status: dict[str, int] = {}
            for hold in self.holds:
                by_status[hold.status] = by_status.get(hold.status, 0) + 1
            return {"holds": len(self.holds), "by_status": by_status, "per_role": dict(self.used)}


# -- A2: false finish / E4: tool calls written as text ----------------------------------------

_PASS_WORDS = re.compile(r"(请|需要|等|由|交给|麻烦|让)(管家|导游|司机)|下一步|接下来|该你了|你们看")
_DONE_WORDS = re.compile(r"(改好了|已完成|完成了|搞定|排好了|查好了|写好了|可以提交|可以排了|准备提交|已提交|提交了)")
_TEXT_CALL = re.compile(r"<tool_call>|<function_call>|\b(propose_plan|vote|ask|check_plan|share_candidates|"
                        r"write_card|hold_ball|handoff|read_messages|search_thread)\s*\(\s*[\{\[\"']")
_JSON_CALL = re.compile(r'"(name|tool|function)"\s*:\s*"(propose_plan|vote|ask|check_plan|share_candidates|'
                        r'write_card|hold_ball|handoff)"')


def false_finish(text: str, *, routed: bool, mentioned: bool, answering_only: bool) -> str | None:
    """Why this reply looks like a pass that went nowhere, or None."""
    if routed or mentioned or answering_only:
        return None
    if _PASS_WORDS.search(text):
        return "pass"
    if _DONE_WORDS.search(text):
        return "done"
    return None


def text_tool_calls(text: str) -> list[str]:
    names = [match.group(1) for match in _TEXT_CALL.finditer(text) if match.group(1)]
    names += [match.group(2) for match in _JSON_CALL.finditer(text)]
    if "<tool_call>" in text or "<function_call>" in text:
        names.append("<tool_call>")
    return list(dict.fromkeys(names))
