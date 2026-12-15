"""Stage 8: the peer group chat behind `travel run --mode chat` (Agentic without narrow roles).

Stages 3-7 are a pipeline written in code: steward -> guide -> driver -> check -> repair.
Here nobody is told when to speak. The three roles share one chat thread; a role
speaks when a work item for it reaches the front of the mailbox, and work items come
only from the roles themselves (an @ at the start of a line, an `ask`, a vote) or from
the program's two non-talking members:

  moderator  keeps the rules: the mailbox limits, nudges when the room goes quiet,
             ends the run when the budget is spent; it never assigns work
  judge      runs the official checks, but only on a version all three roles agreed on

    user message -> opening item for all three (they answer in parallel, blind to each
    other, like Cat Café's route-parallel ideate) -> free discussion through @ and ask
    -> propose_plan vN -> votes -> unanimous -> judge -> passed, or the visible problems
    are posted back and the discussion goes on

Scheduling (Cat Café QueueProcessor): one desk per role, `workers` roles at most at
the same time; the same role never runs twice at once; with workers=1 the order is
fixed (steward, guide, driver), which is Agentic with a fixed speaking order.

Every message, push, refusal and turn is written to events.jsonl with its order, so a
run can be replayed exactly as it happened; the thread itself is saved as chat/thread.json.
Hidden constraints are evaluated only by the judge, and only the visible problems are
ever posted to the group.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import contextvars
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from threading import Event
from typing import Any, Callable

from .agents import NoTools, enforce_basics, ground_candidates, chat_for
from .artifacts import RunArtifacts
from .callbacks import AskBook, CallbackHub, CallbackServer, ChatDesk, Invocation
from .callbacks import BUDGET_CATEGORIES, boundary_hint
from . import division
from .chatkit import (HANDOFF_PARTS, HoldBook, ROSTER, STRICT_ROSTER, SessionBook, false_finish, render_note, render_roster,
                      text_tool_calls)
from .live import emit
from . import lessons as lesson_store
from .memory import EXCLUDED_SPLITS, Cues, EvidenceStore, Notebook, RecallLog
from .telemetry import Tracer, friction
from .collab import merge_candidates
from .config import Config
from .contracts import AgentResult, AgentTask, Provider, RequirementCard
from .data import BenchmarkCase
from .diagnostics import doctor
from .experiment import render_report
from .extract import ExtractionError
from .feedback import visible_passed
from .itinerary import render_itinerary
from .mailbox import Envelope, MailLimits, Mailbox
from .mentions import ROLE_NAMES, inline_handoffs, parse_mentions
from .official import validate_plan
from .parallel import RoleSlots
from .prompts import load_prompt
from .provider import ChatProvider, LoopLimits
from .review import Issue, render_issues, review
from .tools import ToolService
from .workflow import USAGE_KEYS, add_usage, render_no_plan, report_flags

ROLES = ("steward", "guide", "driver")
GROUPS = ("attractions", "restaurants", "hotels")
THREAD_WINDOW = 40          # chat messages a role sees in full each turn (older ones are counted)
RETRY_STATUSES = frozenset({"failed", "error"})  # a turn that broke (not cancelled, not out of rounds)
HELD_PREVIEWS = 5            # new messages shown when a call is held by the freshness gate
QUIET_KINDS = frozenset({"error", "refused", "hint"})  # program notes that do not hold a call
MESSAGE_CHARS = 800         # one chat message as shown to a role


@dataclass(frozen=True)
class ChatSettings:
    workers: int = 3                 # roles that may speak at the same time (1 = Agentic with a fixed speaking order)
    ask_timeout: float = 240.0       # seconds before a group question is summarised with what arrived
    max_asks_per_role: int = 4
    max_submissions: int = 2         # times the judge may be called (= 1 + repairs, like Workflow)
    max_nudges: int = 2              # moderator reminders when the room goes quiet
    token_budget: int | None = 800_000
    limits: MailLimits = MailLimits()
    poll_seconds: float = 0.2
    # -- stage 9 (Cat Café alignment, docs/chat-mechanisms.md) --
    session: str = "continue"        # B1/B2 continue: a role keeps its conversation; fresh: every turn cold
    session_chars: int = 60000       # seal a role's session past this size (then a cold turn + handoff note)
    opening: str = "ideate"          # A7 ideate: all three start at once; execute: the steward starts alone
    inject: bool = True              # B6 show important news to a role in the middle of its turn
    max_holds: int = 2               # A1 hold_ball per role per run (3 invited idle waiting turns)
    hold_wait: float = 180.0         # A1 longest a hold may wait before it wakes the role anyway
    strict_objections: bool = False  # D2 an objection must cite the user's words / the card
    gate: bool = False               # D3 pre-judge gate: the agreed plan must have passed check_plan
    review: bool = False             # D1 fresh-context review by a non-author before the judge
    turn_timeout: float | None = 600.0  # H1 watchdog: a turn running longer is stopped and retried once
    snapshot: bool = True            # H2 chat/state.json after every change (for --chat-resume)
    evidence: bool = False           # C1 search_evidence over earlier development runs
    notebook: bool = False           # C4 per-role notebooks (write_note; shown in cold briefings)
    reflect: bool = False            # C2 each role writes a short reflection after the run
    lessons: str | None = None       # C3 a frozen lessons file: cues before votes / proposals
    telemetry: bool = True           # G1 spans to chat/trace.jsonl
    otel: bool = False               # G1 also send spans to the opentelemetry API (if installed)
    callback_port: int | None = None  # E1 serve the chat tools over HTTP (0 = any free port)
    session_roles: dict | None = None      # F33 per-role session strategy, e.g. {"steward": "fresh"}
    session_chars_roles: dict | None = None  # F33 per-role seal size (chars of carried history)
    thread_chars: int = 9000         # ContextAssembler-style budget for the thread a turn is shown
    steer_after: float | None = None  # experiment: the user changes a requirement this many seconds in
    steer_text: str | None = None     # ... with these words (sent like an interjection from the page)
    strict_roles: bool = False       # Agentic: narrow tools per role; crossing a line is refused with
                                     # "ask @X instead"; only the driver proposes; the steward owns the budget

    def role_sessions(self) -> dict[str, str]:
        """Agentic's recipe unless set: the steward judges the current state and needs no memory (fresh,
        like Cat Café's Maine Coon run as one-shot `codex exec`); guide and driver keep their sessions."""
        if self.session_roles is not None:
            return dict(self.session_roles)
        return {"steward": "fresh"} if self.strict_roles and self.session == "continue" else {}

    def role_session_chars(self) -> dict[str, int]:
        if self.session_chars_roles is not None:
            return dict(self.session_chars_roles)
        return {"guide": 30000, "driver": 40000} if self.strict_roles else {}

    def __post_init__(self) -> None:
        if not 1 <= self.workers <= 3:
            raise ValueError("chat workers must be 1-3")
        if self.session not in ("continue", "fresh") or self.opening not in ("ideate", "execute"):
            raise ValueError("session is continue|fresh and opening is ideate|execute")
        if self.max_submissions < 1 or self.ask_timeout <= 0:
            raise ValueError("max_submissions >= 1 and ask_timeout > 0 required")


# -- what a role sees each turn -----------------------------------------------------

def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _squash(text: str) -> str:
    return "".join((text or "").split())


def plan_key(plan: dict[str, Any]) -> str:
    return json.dumps(plan, ensure_ascii=False, sort_keys=True)


def _brief(text: str | None, limit: int = MESSAGE_CHARS) -> str:
    """Cat Café ContextAssembler truncateHeadTail: keep 40% head and 60% tail (requests and conclusions
    usually sit at the end of a message)."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    head = int(limit * 0.4)
    tail = limit - head
    return f"{text[:head]}…（中间省略 {len(text) - limit} 字，用 read_messages 看全文）…{text[-tail:]}"


def _budget_thread(items: list[dict[str, Any]], budget: int) -> tuple[list[dict[str, Any]], int]:
    """Cat Café ContextAssembler: fill a character budget from the newest message backward."""
    kept, used = [], 0
    for item in reversed(items):
        size = len(item["text"]) + 12
        if kept and used + size > budget:
            break
        kept.append(item)
        used += size
    kept.reverse()
    return kept, len(items) - len(kept)


PRICE_KEYS = ("price", "numbed")


def _candidate_lines(candidates: dict[str, Any], compact: bool = False) -> list[str]:
    """compact: names and prices only (the steward judges money, not opening hours or coordinates)."""
    lines = ["全组候选清单（司机只能从这里选景点、餐厅、住宿）："]
    for group, title in (("attractions", "景点"), ("restaurants", "餐厅"), ("hotels", "住宿")):
        items = candidates.get(group, [])

        def show(item: dict[str, Any]) -> str:
            info = item.get("info", {}) or {}
            if compact:
                info = {key: info[key] for key in PRICE_KEYS if key in info}
            return f"{item['name']} {_json(info)}" if info else item["name"]
        lines.append(f"- {title} {len(items)} 个：" + ("；".join(show(item) for item in items) if items else "（无）"))
    return lines


def render_reflection(task: AgentTask) -> str:
    m = task.materials
    lines = [f"你是{ROLE_NAMES[task.role]}。本次群聊已经结束，结果：{m.get('result')}。",
             f"用户原话：{task.request.nature_language}", "", "群聊最后的记录："]
    lines += [f"[{item['seq']}] {item['who']}：{item['text']}" for item in m.get("thread", [])]
    lines += ["", "请复盘你自己在这次协作里的表现，按五段写，每段一两句、具体到做法：",
              "坑：哪里出了问题或差点出问题", "根因：为什么", "触发条件：什么情况下会再遇到",
              "修复：这次是怎么解决的（没解决就写应该怎么做）", "防护：下次用什么动作提前避免（工具、检查、找谁）",
              "", "只写对以后同类任务有用的经验，不要写客套话，不要输出 JSON。"]
    return "\n".join(lines)


def render_chat_task(task: AgentTask) -> str:
    m = task.materials
    if m.get("reflect"):
        return render_reflection(task)
    if not m.get("cold", True):
        return render_hot_task(task)
    request = task.request
    role = task.role
    lines = [f"你是{ROLE_NAMES[role]}（{role}）。", ""]
    if m.get("generation", 1) > 1:
        lines += [f"这是你的第 {m['generation']} 段会话：上一段对话太长已封存，下面是完整的现状；"
                  "之前谁说过什么，用 read_messages / search_thread 查，不要凭印象。", ""]
    lines += [*render_note(m.get("note")), ""] if m.get("note") else []
    lines += [*m.get("roster", []), ""] if m.get("roster") else []
    lines += [f"用户原话：{request.nature_language}",
              f"出发城市：{request.start_city}；目的城市：{request.target_city}；天数：{request.days}；"
              f"人数：{request.people_number}", ""]
    if m.get("notebook"):
        lines += ["你的笔记本（以前别的样本里记下的经验，只作参考）："]
        lines += [f"- {item}" for item in m["notebook"]] + [""]
    lines += ["需求卡：" + (_json(m["card"]) if m.get("card") else "（管家还没写）"), ""]
    candidates = m.get("candidates") or {}
    if any(candidates.get(group) for group in GROUPS):
        lines += _candidate_lines(candidates, compact=role == "steward" and bool(m.get("progress")))
    else:
        lines.append("全组候选清单：（还是空的）")
    lines.append("")
    plan = m.get("latest_plan")
    if plan:
        lines += [f"群里最新一版行程：第 {plan['version']} 版（{ROLE_NAMES.get(plan['author'], plan['author'])}提交）；"
                  f"表态：{plan['votes_text']}", "```json", _json(plan["plan"]), "```", ""]
    thread = m.get("thread", [])
    if m.get("older"):
        lines.append(f"（更早的 {m['older']} 条消息省略）")
    lines.append("群聊记录：" if thread else "群聊记录：（无）")
    lines += [f"[{item['seq']}] {item['who']}：{item['text']}" for item in thread]
    return "\n".join(lines + _turn_tail(m))


def _turn_tail(m: dict[str, Any]) -> list[str]:
    lines = ["", *m["progress"]] if m.get("progress") else []
    lines += ["", "给你的新消息："]
    lines += [f"- {item}" for item in m.get("inbox", [])] or ["- （无）"]
    if m.get("cues"):
        lines += ["", "可能相关的经验提示（只是提醒；要看全文用 read_lesson）："]
        lines += [f"- {cue['id']}（{cue.get('family')}）：{cue['cue']}" for cue in m["cues"]]
    for warning in (m.get("warning"), m.get("session_warning")):
        if warning:
            lines += ["", warning]
    lines += ["", f"本次运行你还能被叫 {m.get('turns_left', '?')} 次，还能发起 {m.get('asks_left', '?')} 次提问。",
              "处理完给你的消息后，写出你这次的发言（纯文字，不要输出 JSON）。需要谁接手，就单独起一行、行首写 @ 名字；"
              "要等某件事再继续，就用 hold_ball，不要只说「等一下」。"]
    return lines


def render_hot_task(task: AgentTask) -> str:
    """A later turn of a continuing session: only what changed since this role last spoke."""
    m = task.materials
    lines = [f"（接着上次）你是{ROLE_NAMES[task.role]}。下面只列出你上次发言之后的变化；"
             "更早的内容在你自己的对话记录里，需要原文用 read_messages / search_thread。", ""]
    lines.append("需求卡更新了：" + _json(m["card"]) if m.get("card") else "需求卡：没有变化")
    candidates = m.get("candidates")
    lines += (_candidate_lines(candidates, compact=task.role == "steward" and bool(m.get("progress")))
              if candidates is not None else ["候选清单：没有变化"])
    plan = m.get("latest_plan")
    if plan and plan.get("plan") is not None:
        lines += [f"新的一版行程：第 {plan['version']} 版（{ROLE_NAMES.get(plan['author'], plan['author'])}提交）；"
                  f"表态：{plan['votes_text']}", "```json", _json(plan["plan"]), "```"]
    elif plan:
        lines.append(f"最新行程仍是第 {plan['version']} 版；表态变成：{plan['votes_text']}")
    else:
        lines.append("最新行程：没有变化")
    thread = m.get("thread", [])
    lines += ["", f"你上次发言之后群里的新消息（{len(thread) + m.get('older', 0)} 条）：" if thread else
              "你上次发言之后群里没有新消息。"]
    if m.get("older"):
        lines.append(f"（更早的 {m['older']} 条省略，用 read_messages 查）")
    lines += [f"[{item['seq']}] {item['who']}：{item['text']}" for item in thread]
    return "\n".join(lines + _turn_tail(m))


def parse_chat_reply(text: str | None) -> dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ExtractionError("发言不能为空：请用几句话说明你做了什么、需要谁做什么")
    return {"text": text}


def chat_prompt(role: str) -> str:
    """Group rules for everyone, plus what this role must know to do its own job."""
    prompt = load_prompt("chat")
    if role == "driver":
        planner = load_prompt("planner")
        prompt += "\n\n# 行程格式与规则（司机提交 propose_plan 时必须遵守）\n\n" + planner[planner.index("# 规则"):]
    elif role == "guide":
        guide = load_prompt("guide")
        prompt += ("\n\n# 导游的查询方法（share_candidates 的每一项照这里的字段写）\n\n"
                   + guide[guide.index("# 工作顺序"):].replace("只输出一个 json 代码块，不要写其他文字。",
                                                              "用 share_candidates 提交，每项的字段如下。"))
    return prompt


CHAT_LIMITS = {"steward": LoopLimits(max_model_calls=10, max_tool_calls=20),  # card + budget + cost checks
               "guide": LoopLimits(max_model_calls=10, max_tool_calls=40),
               "driver": LoopLimits(max_model_calls=14, max_tool_calls=50)}


def make_chat_role(role: str, model: str, *, chat: Callable[..., dict[str, Any]] | None = None,
                   limits: LoopLimits | None = None, **options: Any) -> ChatProvider:
    return ChatProvider(model, system_prompt=chat_prompt(role), chat=chat or chat_for(role),
                        render_task=render_chat_task, parse_output=parse_chat_reply,
                        limits=limits or CHAT_LIMITS[role], **options)


def chat_roles(config: Any, *, stream: bool = False, fallback: bool = False) -> dict[str, Provider]:
    return {role: make_chat_role(role, config.model_for(role),
                                 chat=chat_for(role, stream=stream,
                                               fallbacks=config.fallbacks_for(role) if fallback else None),
                                 stream=stream)
            for role in ROLES}


# Agentic: what each role starts on at the same moment (three things in parallel, nobody waits)
STRICT_OPENING = {
    "steward": "用户提出了新需求。请马上写需求卡（write_card），再用 set_budget 把预算拆成五类贴到群里；"
               "导游贴出酒店候选后，用 choose_hotel 按住宿预算选定住宿（候选还没有就用 hold_ball 等 candidates）。",
    "guide": "用户提出了新需求。请马上按用户原话查景点、餐厅、住宿，用 share_candidates 加进候选清单；"
             "然后用 share_day_outline 按营业时间排好每天的骨架（景点、三餐、住宿的顺序和大致时段），"
             "第一天从司机定的到达时间之后开始、最后一天在返程前结束。价格对照管家的预算分配。",
    "driver": "用户提出了新需求。请马上查去程和返程的城际交通，定下到达和离开的时间并在群里说一声。"
              "导游正在同时查候选、排每日骨架，不用催，用 hold_ball 等 candidates；骨架和住宿到了以后，"
              "按骨架写活动（type、position、start_time、end_time、price；火车写 TrainID/start/end），"
              "用 fill_routes 让程序补路线和费用，再 check_plan、propose_plan（都可以省略 plan，直接用草稿）。",
}


class HiddenTools:
    """An inventory with some tools taken off the model's list (they stay usable by the program).

    Agentic: in a real run the driver still called goto 17 times by hand and then fill_routes,
    paying for every route twice. Hiding goto leaves fill_routes as the one way to get routes."""

    def __init__(self, base: Any, hidden: set[str]):
        self.base, self.hidden = base, frozenset(hidden)
        self.role = getattr(base, "role", None)

    def catalog(self) -> dict[str, Any]:
        result = self.base.catalog()
        if result.get("status") == "ok":
            result = {**result, "tools": [tool for tool in result["tools"] if tool.get("name") not in self.hidden]}
        return result

    def call(self, name: str, arguments: dict, **paging: Any) -> dict[str, Any]:
        if name in self.hidden:
            return {"status": "invalid_input", "error": f"{name} 不直接开放：写好顺序和时间后调用 fill_routes，程序会统一补路线"}
        return self.base.call(name, arguments, **paging)


def cost_by_category(plan: dict[str, Any]) -> dict[str, float]:
    """Agentic: a plan's cost in the steward's five budget categories (same sums as the budget check)."""
    spent = {key: 0.0 for key in BUDGET_CATEGORIES}
    kind = {"train": "intercity", "airplane": "intercity", "accommodation": "hotel", "breakfast": "food",
            "lunch": "food", "dinner": "food", "attraction": "attractions"}

    def number(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    for day in plan.get("itinerary") or []:
        for activity in (day.get("activities") or []) if isinstance(day, dict) else []:
            if not isinstance(activity, dict):
                continue
            spent[kind.get(activity.get("type"), "attractions")] += number(activity.get("cost"))
            for segment in activity.get("transports") or []:
                if isinstance(segment, dict):
                    spent["local"] += number(segment.get("cost"))
    return {key: round(value, 2) for key, value in spent.items()}


CARD_ENUMS = {("hard", "intercity_transport"): ("train", "airplane"),
              ("hard", "innercity_transport"): ("walk", "metro", "taxi"),
              ("preferences", "pace"): ("relaxed", "normal", "intense")}
CARD_LISTS = {"hard": ("must_visit", "attraction_types", "must_eat", "cuisines", "hotel_features", "other"),
              "preferences": ("notes",)}


def tidy_card(card: Any) -> tuple[Any, list[str]]:
    """Fix the slips models make in a card (a budget written as "1500元", a word where null belongs, a string
    where a list belongs) instead of bouncing the whole card back one field at a time."""
    if not isinstance(card, dict):
        return card, []
    card = json.loads(json.dumps(card, ensure_ascii=False))
    fixed: list[str] = []
    hard = card.get("hard") if isinstance(card.get("hard"), dict) else None
    if hard is not None and isinstance(hard.get("budget"), str):
        text = hard["budget"]
        digits = "".join(ch for ch in text if ch.isdigit() or ch == ".")
        try:
            value = float(digits) if digits else None
        except ValueError:
            value = None
        if value is not None and "万" in text:  # "1万" / "1.5万元" is ten thousands, not 1 yuan
            value *= 10000
        if value is not None:  # "一万元" and other words stay as they are: the card is refused, not guessed
            hard["budget"] = value
            fixed.append(f"hard.budget 改成数字 {value:g}")
    for (part, key), allowed in CARD_ENUMS.items():
        section = card.get(part)
        if isinstance(section, dict) and section.get(key) is not None and section.get(key) not in allowed:
            fixed.append(f"{part}.{key} 的「{section[key]}」不是 {'/'.join(allowed)}，改成 null")
            section[key] = None
    for part, keys in CARD_LISTS.items():
        section = card.get(part)
        if not isinstance(section, dict):
            continue
        for key in keys:
            value = section.get(key)
            if isinstance(value, str):
                section[key] = [value] if value.strip() else []
                fixed.append(f"{part}.{key} 改成列表")
            elif isinstance(value, list):
                section[key] = [str(item) for item in value if str(item).strip()]
            elif value is not None and not isinstance(value, list):
                section[key] = []
    return card, fixed


# -- the room ----------------------------------------------------------------------

class Room:
    """Shared state of one chat run; every method is safe to call from any thread."""

    def __init__(self, config: Config, case: BenchmarkCase, run: RunArtifacts, settings: ChatSettings,
                 validate: Callable[..., dict[str, Any]], *, models: dict[str, str | None] | None = None,
                 roster: dict[str, dict] = ROSTER):
        self.config = config
        self.case = case
        self.request = case.planner
        self.run = run
        self.settings = settings
        self.validate = validate
        self.lock = threading.RLock()
        self.messages: list[dict[str, Any]] = []
        self.card: RequirementCard | None = None
        self.candidates: dict[str, Any] = {group: [] for group in GROUPS}
        self.candidate_versions = 0
        self.plans: list[dict[str, Any]] = []        # proposals: version, author, plan, votes
        self.pending_judge: int | None = None
        self.judged: set[int] = set()                # proposal versions the judge already ruled on
        self.self_checks = 0
        self.held_calls = 0
        self.warnings: dict[str, str] = {}
        limits = settings.limits
        if settings.strict_roles and limits == MailLimits():  # more roles hand work around: more room to do it
            limits = MailLimits(max_hops=30, max_turns_per_role=10)
        self.mailbox = Mailbox(limits, on_event=self._mailbox_event)
        self.asks = AskBook(timeout=settings.ask_timeout, max_per_role=settings.max_asks_per_role)
        # -- stage 9 --
        self.models = models or {}
        self.roster = roster
        self.sessions = SessionBook(settings.session, max_chars=settings.session_chars,
                                    role_modes=settings.role_sessions(), role_chars=settings.role_session_chars())
        self.holds = HoldBook(max_per_role=settings.max_holds, max_wait=settings.hold_wait)
        self.private_asks: set[str] = set()
        self.check_results: dict[str, bool] = {}     # plan fingerprint -> passed (D3 gate)
        self.blocked: set[int] = set()               # versions stopped by the gate or the review
        self.review_pending: dict[int, str] = {}     # version -> reviewer role
        self.reviewed: dict[int, str] = {}           # version -> pass / block / skipped
        self.gate_passed: set[int] = set()
        self.counters = {"hints": 0, "false_finish": 0, "text_tool_calls": 0, "gate_blocks": 0,
                         "review_blocks": 0, "watchdog_stops": 0, "interjections": 0, "injected": 0,
                         "role_stops": 0, "reads": 0, "searches": 0, "boundary_refusals": 0, "budget_calls": 0}
        self.budget_split: dict[str, float] | None = None
        self.outline: list[dict[str, Any]] | None = None     # guide's day outline (share_day_outline)
        self.hotel: dict[str, Any] | None = None             # steward's hotel choice (choose_hotel)
        self.drafts: dict[str, dict[str, Any]] = {}          # role -> plan filled by fill_routes
        self.route_tools: Any = None                         # the driver's inventory, for fill_routes' goto
        self.dispatch_log: list[dict[str, Any]] = []         # recent mailbox events for the scheduling panel
        self.queue_ledger: dict[str, dict[str, Any]] = {}    # every work item's life: queued → processing → handled
        self.refused_count = 0
        self.artifact_counts: dict[str, int] = {}
        self.check_problems: dict[str, list[str]] = {}       # plan fingerprint -> what check_plan reported
        self.evidence: EvidenceStore | None = None
        self.notebook: Notebook | None = None
        self.cues: Cues | None = None
        options = {name for name, on in (("review", settings.review), ("evidence", settings.evidence),
                                         ("notebook", settings.notebook), ("cues", bool(settings.lessons)),
                                         ("strict", settings.strict_roles)) if on}
        self.hub = CallbackHub(self, options=options)

    def artifact(self, folder: str, invocation: Invocation) -> str:
        """A fresh file name per call: a role may call the same tool twice in one turn (RunArtifacts never
        overwrites, so reusing the invocation id crashed the turn with FileExistsError)."""
        with self.lock:
            self.artifact_counts[folder] = self.artifact_counts.get(folder, 0) + 1
            return f"{folder}/{self.artifact_counts[folder]:03d}-{invocation.id}.json"

    def _mailbox_event(self, kind: str, data: dict[str, Any]) -> None:
        """Every mailbox event goes to events.jsonl and, briefly, to the live scheduling panel."""
        self.run.event(f"mailbox_{kind}", data)
        log = getattr(self, "dispatch_log", None)
        if log is None:
            return
        refused = kind == "refused"
        entry = {"time": time.time(), "kind": kind, "to": data.get("to") or data.get("role"),
                 "from": data.get("from"), "what": data.get("kind"),
                 "reason": "" if refused else str(data.get("reason") or "")[:60],
                 "why": data.get("reason") if refused else ("合并进已有任务" if data.get("merged") else None),
                 "envelopes": data.get("envelopes"), "turn": data.get("turn")}
        with self.lock:
            log.append(entry)
            del log[:-40]
            self._ledger(kind, data, entry["time"])

    def _ledger(self, kind: str, data: dict[str, Any], now: float) -> None:
        """Cat Café QueuePanel in miniature: one row per work item, with its status as it moves through the
        background queue (queued → processing → handled / failed and requeued / refused / merged / dropped).
        Called with the room lock held."""
        ledger = self.queue_ledger
        if kind == "enqueued" and data.get("envelope") is not None:
            key = str(data["envelope"])
            if data.get("merged") and key in ledger:
                ledger[key]["merged"] += 1
                ledger[key]["changed"] = now
                return
            ledger[key] = {"id": key, "to": data.get("to"), "from": data.get("from"), "kind": data.get("kind"),
                           "reason": str(data.get("reason") or "")[:80], "status": "queued", "urgent": bool(data.get("urgent")),
                           "merged": 0, "attempts": 0, "created": now, "changed": now, "turn": None, "why": None}
        elif kind == "refused":
            self.refused_count += 1
            key = f"r{self.refused_count}"
            ledger[key] = {"id": key, "to": data.get("to"), "from": data.get("from"), "kind": data.get("kind"),
                           "reason": "", "status": "refused", "urgent": False, "merged": 0, "attempts": 0,
                           "created": now, "changed": now, "turn": None, "why": data.get("reason")}
        elif kind == "taken":
            for item_id in data.get("envelopes") or []:
                item = ledger.get(str(item_id))
                if item:
                    item.update(status="processing", turn=data.get("turn"), started=now, changed=now)
        elif kind == "requeued":
            for item_id in data.get("envelopes") or []:
                item = ledger.get(str(item_id))
                if item:
                    item.update(status="queued", attempts=item["attempts"] + 1, changed=now, why="上一轮失败，放回队首")
        elif kind == "dropped_on_close":
            for envelope in data.get("envelopes") or []:
                item = ledger.get(str(envelope.get("id")))
                if item:
                    item.update(status="dropped", changed=now, why="运行结束时还没处理")
        finished = [key for key, item in ledger.items() if item["status"] not in ("queued", "processing")]
        for key in finished[:-30]:  # keep every open item and the 30 most recent closed ones
            ledger.pop(key, None)

    def queue_view(self) -> dict[str, Any]:
        now = time.time()
        with self.lock:
            items = [dict(item) for item in self.queue_ledger.values()]
        order = {"processing": 0, "queued": 1}
        items.sort(key=lambda item: (order.get(item["status"], 2),
                                     -item["changed"] if item["status"] not in order else
                                     (0 if item["urgent"] else 1, item["created"])))
        for item in items:
            item["age"] = round(now - item["created"], 1)
            item["since"] = round(now - item["changed"], 1)
        counts: dict[str, int] = {}
        for item in self.queue_ledger.values():
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        return {"items": items, "counts": counts}

    def ledger_turn_done(self, role: str, batch: list[Any], status: str) -> None:
        """A turn ended: the items it took are handled (or failed; a requeue right after reopens them)."""
        now = time.time()
        with self.lock:
            for envelope in batch:
                item = self.queue_ledger.get(str(envelope.id))
                if item and item["status"] == "processing":
                    item.update(status="handled" if status == "completed" else "failed", changed=now,
                                why=None if status == "completed" else status)

    # -- the thread ----------------------------------------------------------------
    def post(self, author: str, kind: str, text: str, **data: Any) -> int:
        with self.lock:
            seq = len(self.messages) + 1
            message = {"seq": seq, "author": author, "kind": kind, "text": text, **data}
            self.messages.append(message)
        self.run.event("chat_message", message)
        return seq

    def card_or_default(self) -> RequirementCard:
        with self.lock:
            if self.card is not None:
                return self.card
        request = self.request
        return RequirementCard(request.start_city, request.target_city, request.days, request.people_number)

    def latest(self) -> dict[str, Any] | None:
        with self.lock:
            return self.plans[-1] if self.plans else None

    def votes_text(self, proposal: dict[str, Any]) -> str:
        parts = []
        for role in ROLES:
            vote = proposal["votes"].get(role)
            parts.append(f"{ROLE_NAMES[role]}" + ("同意" if vote and vote[0] == "agree" else
                                                 f"反对（{vote[1]}）" if vote else "未表态"))
        return "；".join(parts)

    @staticmethod
    def visible(role: str, message: dict[str, Any]) -> bool:
        """A6: a private question and its summary are seen only by the people in it."""
        audience = message.get("visible_to")
        return not audience or role in audience

    def materials(self, role: str, batch: list[Envelope], invocation: Invocation | None = None, *,
                  cold: bool = True) -> dict[str, Any]:
        with self.lock:
            if invocation is not None:  # what this turn has read, for the freshness gate
                invocation.seen = len(self.messages)
            session = self.sessions.get(role)
            names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
            visible = [item for item in self.messages if self.visible(role, item)]
            if cold:
                shown = visible[-THREAD_WINDOW:]
                older = len(visible) - len(shown)
            else:  # B2: a hot turn sees only what is new since this role last spoke
                new = [item for item in visible if item["seq"] > session.seen_seq and item["author"] != role]
                shown = new[-THREAD_WINDOW:]
                older = len(new) - len(shown)
            thread = [{"seq": item["seq"], "who": names.get(item["author"], item["author"]),
                       "text": _brief(item["text"])} for item in shown]
            thread, trimmed = _budget_thread(thread, self.settings.thread_chars)
            older += trimmed
            latest = self.plans[-1] if self.plans else None
            card = self.card.to_dict() if self.card else None
            card_key = _json(card) if card else None
            plan_key = f"{latest['version']}" if latest else None
            votes = self.votes_text(latest) if latest else None
            view = {"seen_seq": len(self.messages), "card_key": card_key,
                    "candidates_version": self.candidate_versions, "plan_key": plan_key}
            if invocation is not None:
                invocation.view = view
            inbox = []
            for item in batch:
                who = names.get(item.sender, item.sender)
                if item.kind == "ask":
                    inbox.append(f"{who}问你（请求号 {item.request_id}，直接在发言里回答）：{item.reason}")
                elif item.kind == "mention":
                    inbox.append(f"{who} @ 你：{item.reason}" + "".join(f"；又有 {extra}" for extra in item.merged))
                elif item.kind == "steer":
                    inbox.append(f"用户插话（优先处理）：{item.reason}")
                else:
                    inbox.append(f"{who}：{item.reason}")
            plan_view = None
            if latest:
                plan_view = {"version": latest["version"], "author": latest["author"], "plan": latest["plan"],
                             "votes_text": votes}
                if not cold and plan_key == session.plan_key:
                    plan_view["plan"] = None  # same version as last time: only the votes are shown
            candidates = {group: list(self.candidates[group]) for group in GROUPS}
            materials = {
                "cold": cold,
                "card": card if cold or card_key != session.card_key else None,
                "candidates": candidates if cold or self.candidate_versions != session.candidates_version else None,
                "latest_plan": plan_view,
                "thread": thread, "older": older, "inbox": inbox,
                "warning": self.warnings.pop(role, None),
                "progress": self.progress_lines() if self.settings.strict_roles else None,
                "turns_left": self.mailbox.limits.max_turns_per_role - self.mailbox.turns[role],
                "asks_left": self.settings.max_asks_per_role - self.asks.used[role],
            }
            if cold:
                materials["roster"] = render_roster(self.models, ROLE_NAMES, self.roster)
                materials["generation"] = session.generation
                if session.generation > 1 and session.note:
                    materials["note"] = dict(session.note)
            if self.sessions.near_limit(role):
                materials["session_warning"] = ("提醒：你的对话快到上限了。请先用 write_handoff 写好五段交接说明"
                                                "（已做 / 现状 / 未决 / 下一步 / 坑），封存后下一段会话会用到。")
        if cold and self.notebook is not None:
            materials["notebook"] = [f"{item['text']}（{item['kind']}）" for item in
                                     self.notebook.recent(role, exclude_uid=self.request.uid)]
        if self.cues is not None and (role == "driver" or any(item.kind in ("vote", "judge", "review")
                                                                 for item in batch)):
            text = " ".join(materials["inbox"]) + " " + " ".join(item["text"] for item in thread[-5:])
            materials["cues"] = self.cues.pick(text)
        return materials

    def commit_view(self, role: str, invocation: Invocation) -> None:
        """The turn completed: what it was shown counts as seen (a failed turn shows it again)."""
        view = invocation.view
        if not view:
            return
        session = self.sessions.get(role)
        session.seen_seq = view["seen_seq"]
        session.card_key = view["card_key"]
        session.candidates_version = view["candidates_version"]
        session.plan_key = view["plan_key"]

    # -- freshness gate (Cat Café F254) ----------------------------------------------
    def held(self, invocation: Invocation, tool: str) -> dict[str, Any] | None:
        """Others spoke since this turn read the chat: hold the call once and show what is new.

        Three roles talk at the same time here, so a role can ask a question that was just
        answered, or propose a plan over an objection it never saw. Cat Café holds multi_mention
        and post_message the same way ("held", reason newer_messages_available, previews) and
        asks the caller to read the latest and revise. The previews count as read, so a second
        call goes through."""
        with self.lock:
            new = [item for item in self.messages[invocation.seen:]
                   if item["author"] != invocation.role and item["kind"] not in QUIET_KINDS
                   and self.visible(invocation.role, item)]
            invocation.seen = len(self.messages)
        if not new:
            return None
        names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
        previews = [{"seq": item["seq"], "who": names.get(item["author"], item["author"]),
                     "text": _brief(item["text"], 300)} for item in new[-HELD_PREVIEWS:]]
        self.run.event("freshness_held", {"role": invocation.role, "tool": tool, "invocation": invocation.id,
                                          "unseen": len(new)})
        self.held_calls += 1
        return {"status": "held", "reason": "newer_messages_available", "unseen": len(new),
                "omitted": max(0, len(new) - HELD_PREVIEWS), "previews": previews,
                "note": "你开始发言后群里有了新消息，这次调用没有执行。请先读这些新消息，"
                        "需要的话修改内容后再调用一次。"}

    # -- chat tools (called by CallbackHub from the role's thread) -----------------------
    def tool_ask(self, invocation: Invocation, targets: list[str], question: str, *,
                 private: bool = False) -> dict[str, Any]:
        refusal = self.asks.check(invocation, targets)
        if refusal:
            return {"status": "invalid_input", "error": refusal}
        stale = self.held(invocation, "ask")
        if stale:
            return stale
        request, new = self.asks.open(invocation, targets, question)
        invocation.asked.update(targets)
        invocation.routed = True
        if not new:
            return {"status": "ok", "request_id": request.id, "repeated": True,
                    "note": "同样的问题已经问过，沿用同一个请求号；汇总会发给你"}
        audience = {"visible_to": [invocation.role, *targets]} if private else {}
        if private:
            self.private_asks.add(request.id)
        seq = self.post(invocation.role, "ask", f"（{'私聊' if private else ''}提问 {request.id} → "
                        f"{'、'.join(ROLE_NAMES[t] for t in targets)}）{question}", request_id=request.id,
                        targets=targets, **audience)
        refused = {}
        for target in targets:
            pushed = self.mailbox.enqueue(target, invocation.role, "ask", question, trigger=seq,
                                          request_id=request.id, chain=request.chain,
                                          dedupe=("a2a", target, invocation.id),
                                          solo=len(targets) == 1, substantive=invocation.worked)
            if not pushed.added:  # the target cannot be reached: it counts as a failed answer
                refused[target] = pushed.reason
                self.asks.record(request.id, target, {"status": "error", "text": f"没有送达（{pushed.reason}）"})
        self.run.event("ask_opened", {"request_id": request.id, "from": invocation.role, "to": targets,
                                      "question": question, "chain": list(request.chain), "refused": refused})
        result = {"status": "ok", "request_id": request.id,
                  "note": "已发出，不用等；答齐或到时限后，结果汇总会作为新消息发给你"}
        if refused:
            result["refused"] = refused
        return result

    def tool_propose(self, invocation: Invocation, plan: dict[str, Any], summary: str) -> dict[str, Any]:
        stale = self.held(invocation, "propose_plan")
        if stale:
            return stale
        invocation.routed = True
        with self.lock:
            version = len(self.plans) + 1
            proposal = {"version": version, "author": invocation.role, "plan": plan,
                        "votes": {invocation.role: ("agree", "提案人")}, "summary": summary}
            self.plans.append(proposal)
        invocation.worked = True
        self.run.write_json(f"proposals/v{version:03d}.json", {"author": invocation.role, "summary": summary,
                                                               "plan": plan})
        spent = cost_by_category(plan)  # everyone sees the bill with the proposal, no extra tool call needed
        budget = self.card_or_default().hard.budget
        bill = ("\n花费：" + "、".join(f"{label} {spent[key]:g}" for key, label in BUDGET_CATEGORIES.items())
                + f"，合计 {sum(spent.values()):g} 元" + (f"（预算 {budget:g}）" if budget is not None else ""))
        seq = self.post(invocation.role, "plan", f"（提交第 {version} 版行程）{summary}{bill}", version=version,
                        spent=spent)
        for role in ROLES:
            if role != invocation.role:
                self.mailbox.enqueue(role, "system", "vote",
                                     f"{ROLE_NAMES[invocation.role]}提交了第 {version} 版行程，请审阅后用 vote 表态",
                                     trigger=seq, dedupe=("vote", role, version))
        return {"status": "ok", "version": version,
                "note": "已贴到群里，另外两人会被请来表态；三人都同意后程序才会判定"}

    def tool_vote(self, invocation: Invocation, version: int, decision: str, reason: str, *,
                  basis: str | None = None, quote: str | None = None) -> dict[str, Any]:
        refusal = self.objection_refusal(invocation, decision, basis, quote)
        if refusal:
            return {"status": "invalid_input", "error": refusal}
        with self.lock:
            latest = self.plans[-1] if self.plans else None
            if latest is None:
                return {"status": "invalid_input", "error": "群里还没有任何行程提案"}
            if version != latest["version"]:
                return {"status": "invalid_input", "error": f"只能对最新一版（第 {latest['version']} 版）表态"}
            if version in self.judged or self.pending_judge == version:
                return {"status": "invalid_input",
                        "error": f"第 {version} 版已经交给程序判定过了，请根据判定结果讨论并提交新的一版"}
            if version in self.blocked:
                return {"status": "invalid_input",
                        "error": f"第 {version} 版被交付门禁或审查拦下了，请按群里的说明修改后提交新的一版"}
            latest["votes"][invocation.role] = (decision, reason)
            agreed = all(latest["votes"].get(role, ("",))[0] == "agree" for role in ROLES)
            if agreed and self.pending_judge is None:
                self.pending_judge = version
        invocation.routed = True
        word = "同意" if decision == "agree" else "反对"
        cited = f"（依据：{basis}「{quote}」）" if quote else ""
        seq = self.post(invocation.role, "vote", f"（对第 {version} 版表态：{word}）{reason}{cited}", version=version,
                        decision=decision, **({"basis": basis, "quote": quote} if quote else {}))
        if decision == "object" and latest["author"] != invocation.role:
            self.mailbox.enqueue(latest["author"], invocation.role, "objection",
                                 f"反对第 {version} 版：{reason}", trigger=seq,
                                 dedupe=("a2a", latest["author"], invocation.id),
                                 substantive=invocation.worked or len(reason) > self.settings.limits.long_text)
            invocation.asked.add(latest["author"])
        return {"status": "ok", "version": version, "decision": decision,
                "note": "三人都已同意，程序将判定" if agreed else "已记录"}

    def tool_check(self, invocation: Invocation, plan: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.self_checks += 1
            number = self.self_checks
        card = self.card_or_default()
        report = self.validate(upstream_root=self.config.upstream_root, query=self.request.to_dict(),
                               constraints=[], plan=plan, timeout=self.config.timeout_seconds)
        if report.get("status") != "ok":
            problems, passed = [f"核查程序没能完成（{report.get('status')}），这次自查不作数"], False
        else:
            with self.lock:
                candidates = {group: list(self.candidates[group]) for group in GROUPS}
            issues = review(plan, report, card, candidates)
            problems = [issue.text for issue in issues]
            passed = visible_passed(report) and not issues
        with self.lock:
            key = plan_key(plan)
            self.check_results[key] = self.check_results.get(key, False) or passed
            self.check_problems[key] = problems
        self.run.write_json(f"self_checks/{number:03d}.json", {"role": invocation.role, "passed": passed,
                                                               "problems": problems})
        self.run.event("self_check", {"number": number, "role": invocation.role, "passed": passed,
                                      "problems": len(problems)})
        return {"status": "ok", "passed": passed, "problems": problems}

    def tool_share(self, invocation: Invocation, items: dict[str, Any], evidence: list[dict]) -> dict[str, Any]:
        offered = {group: [item for item in (items.get(group) or []) if isinstance(item, dict)
                           and isinstance(item.get("name"), str) and isinstance(item.get("query_id"), str)]
                   for group in GROUPS}
        kept, dropped = ground_candidates({"notes": "", **offered}, evidence)
        with self.lock:
            self.candidates, added = merge_candidates(self.candidates, kept)
            self.candidates.pop("notes", None)
            self.candidate_versions += 1
            number = self.candidate_versions
            sizes = {group: len(self.candidates[group]) for group in GROUPS}
        new = sum(len(value) for value in added.values())
        if new:
            invocation.worked = True
        self.run.write_json(f"candidates/v{number:03d}.json", {"by": invocation.role, "added": added,
                                                               "dropped": dropped, "sizes": sizes})
        self.post(invocation.role, "candidates", f"（候选清单 +{new}，现有景点 {sizes['attractions']}、"
                  f"餐厅 {sizes['restaurants']}、住宿 {sizes['hotels']}）", added=new, dropped=len(dropped))
        return {"status": "ok", "added": {group: [item["name"] for item in values] for group, values in added.items()
                                          if values}, "dropped": dropped, "note": f"现有 {sizes}"}

    def tool_card(self, invocation: Invocation, card: dict[str, Any]) -> dict[str, Any]:
        card, fixed = tidy_card(card)
        try:
            checked, corrected = enforce_basics(RequirementCard.from_dict(card), self.request)
            corrected = [*fixed, *corrected] if isinstance(corrected, list) else corrected or fixed
        except ValueError as exc:
            return {"status": "invalid_input", "error": f"需求卡格式不对：{exc}"}
        with self.lock:
            self.card = checked
        invocation.worked = True
        self.run.write_json(self.artifact("cards", invocation), {"card": checked.to_dict(), "corrected": corrected})
        self.post(invocation.role, "card", "（更新了需求卡）" + _json(checked.to_dict()["hard"]))
        return {"status": "ok", "corrected": corrected}

    # -- strict roles (Agentic) ------------------------------------------------------------
    def boundary_refused(self, invocation: Invocation, name: str) -> dict[str, Any]:
        """A role reached for another role's tool: refuse, say whom to ask, and show it in the group."""
        hint = boundary_hint(invocation.role, name)
        with self.lock:
            self.counters["boundary_refusals"] += 1
        self.post("system", "refused", f"（职责边界）{hint}", role=invocation.role, tool=name)
        self.run.event("boundary_refused", {"role": invocation.role, "tool": name, "invocation": invocation.id})
        return {"status": "forbidden", "error": hint}

    def tool_outline(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            candidates = {group: list(self.candidates[group]) for group in GROUPS}
        days, dropped = division.check_outline(arguments.get("days"), candidates)
        if not any(day["items"] for day in days):
            return {"status": "invalid_input", "error": "骨架里没有一项在候选清单里；先 share_candidates，再用清单里的名字",
                    "dropped": dropped}
        with self.lock:
            self.outline = days
        invocation.worked = True
        note = str(arguments.get("note") or "").strip()
        self.post(invocation.role, "outline", "（每日骨架）" + (note + "\n" if note else "\n")
                  + "\n".join(division.render_outline(days)) + (f"\n（去掉了：{'；'.join(dropped)}）" if dropped else ""))
        self.run.write_json(self.artifact("outlines", invocation), {"days": days, "dropped": dropped})
        return {"status": "ok", "days": len(days), "dropped": dropped}

    def tool_hotel(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        name = str(arguments.get("name") or "").strip()
        with self.lock:
            hotels = {item["name"]: item.get("info") or {} for item in self.candidates["hotels"]}
        if name not in hotels:
            return {"status": "invalid_input",
                    "error": f"「{name}」不在候选清单的住宿里；可选：{'、'.join(hotels) or '（导游还没加酒店）'}"}
        info = hotels[name]
        people, nights = self.request.people_number, max(self.request.days - 1, 0)
        beds = division._number(info.get("numbed")) or 2
        rooms = math.ceil(people / beds)
        price = division._number(info.get("price"))
        total = round(price * rooms * nights, 2) if price is not None else None
        with self.lock:
            self.hotel = {"name": name, "price": price, "room_type": int(beds), "rooms": rooms, "nights": nights}
            self.counters["budget_calls"] += 1
        invocation.worked = True
        reason = str(arguments.get("reason") or "").strip()
        self.post(invocation.role, "budget", f"（选定住宿）{name}：每间 {price if price is not None else '?'} 元，"
                  f"{int(beds)} 人间 × {rooms} 间 × {nights} 晚" + (f"，合计 {total:g} 元" if total is not None else "")
                  + (f"。{reason}" if reason else ""))
        return {"status": "ok", **self.hotel, "total": total}

    def tool_fill(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        plan = arguments.get("plan")
        if isinstance(plan, str):
            plan = json.loads(plan)
        if not isinstance(plan, dict) or not isinstance(plan.get("itinerary"), list):
            return {"status": "invalid_input", "error": "plan 必须是含 itinerary 列表的行程 JSON"}
        plan = json.loads(json.dumps(plan, ensure_ascii=False))
        request = self.request
        plan.setdefault("people_number", request.people_number)
        plan.setdefault("start_city", request.start_city)
        plan.setdefault("target_city", request.target_city)
        mode = arguments.get("transport_type") or self.card_or_default().hard.innercity_transport or "taxi"
        tools = self.route_tools
        if tools is None:
            return {"status": "error", "error": "路线工具不可用"}
        with self.lock:
            candidates = {group: list(self.candidates[group]) for group in GROUPS}
        filled, problems = division.fill_routes(plan, city=request.target_city, people=request.people_number,
                                                mode=mode, goto=lambda args: tools.call("goto", args))
        problems += division.fill_costs(plan, request.people_number, candidates)
        with self.lock:
            self.drafts[invocation.role] = plan
        invocation.worked = True
        spent = cost_by_category(plan)
        self.run.write_json(self.artifact("drafts", invocation), {"plan": plan, "problems": problems})
        return {"status": "ok", "routes_filled": filled, "spent": spent, "total": round(sum(spent.values()), 2),
                "problems": problems,
                "note": "草稿已存好；check_plan / propose_plan 省略 plan 就用这份。有 problems 就改时间后再 fill_routes。"}

    def draft_for(self, invocation: Invocation) -> dict[str, Any] | None:
        with self.lock:
            draft = self.drafts.get(invocation.role)
            return json.loads(json.dumps(draft, ensure_ascii=False)) if draft else None

    def progress_lines(self) -> list[str]:
        """Agentic: who has done their part (so a fresh turn does not redo it)."""
        with self.lock:
            lines = ["分工进度：",
                     f"- 管家：需求卡{'已写' if self.card else '未写'}；预算分配{'已定' if self.budget_split else '未定'}；"
                     f"住宿{'已选 ' + self.hotel['name'] if self.hotel else '未选'}",
                     f"- 导游：候选 景点 {len(self.candidates['attractions'])} / 餐厅 {len(self.candidates['restaurants'])}"
                     f" / 住宿 {len(self.candidates['hotels'])}；每日骨架{'已贴' if self.outline else '未贴'}",
                     f"- 司机：{'有草稿' if self.drafts.get('driver') else '没有草稿'}；已提交 {len(self.plans)} 版"]
            if self.outline:
                lines += ["导游的每日骨架：", *division.render_outline(self.outline)]
            if self.hotel:
                lines.append(f"管家选定的住宿：{self.hotel['name']}（每间 {self.hotel['price'] if self.hotel['price'] is not None else '?'} 元，"
                             f"{self.hotel['room_type']} 人间 × {self.hotel['rooms']} 间）")
        lines.append("已经做过的事不要重做；要改就说明改什么、为什么。")
        lines.append("表态反对时必须给依据（basis：用户原话 / 需求卡 / check_plan 报出的问题 / 候选清单，并在 quote 里引用原文）；"
                     "路线、交通费和计费由程序用官方数据算出，check_plan 没报问题的地方不要质疑。")
        return lines

    def tool_set_budget(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        split: dict[str, float] = {}
        for key in BUDGET_CATEGORIES:
            value = arguments.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                return {"status": "invalid_input", "error": f"{key} 要填非负数字（元）"}
            split[key] = float(value)
        total = sum(split.values())
        budget = self.card_or_default().hard.budget
        with self.lock:
            self.budget_split = split
            self.counters["budget_calls"] += 1
        invocation.worked = True
        over = budget is not None and total > budget + 1e-6
        lines = "、".join(f"{label} {split[key]:g}" for key, label in BUDGET_CATEGORIES.items())
        note = str(arguments.get("note") or "").strip()
        self.post(invocation.role, "budget", f"（预算分配）{lines}，合计 {total:g} 元"
                  + (f"（用户预算 {budget:g}）" if budget is not None else "") + (f"。{note}" if note else ""),
                  split=split)
        self.run.write_json(self.artifact("budget", invocation), {"split": split, "total": total, "budget": budget})
        result = {"status": "ok", "total": total, "budget": budget}
        if over:
            result["warning"] = f"五类合计 {total:g} 元超过用户预算 {budget:g} 元，请调低"
        return result

    def tool_cost(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        plan = arguments.get("plan")
        version = None
        if plan is None:
            latest = self.latest()
            if latest is None:
                return {"status": "invalid_input", "error": "群里还没有提案；传入 plan 或等司机提交"}
            plan, version = latest["plan"], latest["version"]
        if not isinstance(plan, dict):
            return {"status": "invalid_input", "error": "plan 必须是行程 JSON 对象"}
        spent = cost_by_category(plan)
        total = round(sum(spent.values()), 2)
        budget = self.card_or_default().hard.budget
        with self.lock:
            split = dict(self.budget_split) if self.budget_split else None
            self.counters["budget_calls"] += 1
        over = [f"{BUDGET_CATEGORIES[key]} {spent[key]:g} > {split[key]:g}" for key in BUDGET_CATEGORIES
                if split and spent[key] > split[key] + 1e-6]
        if budget is not None and total > budget + 1e-6:
            over.insert(0, f"总花费 {total:g} > 预算 {budget:g}")
        invocation.worked = True
        shown = "、".join(f"{label} {spent[key]:g}" for key, label in BUDGET_CATEGORIES.items())
        self.post(invocation.role, "budget", f"（{'第 ' + str(version) + ' 版' if version else '方案'}花费）{shown}，"
                  f"合计 {total:g} 元" + (f"；超支：{'；'.join(over)}" if over else "；没有超支"),
                  version=version, spent=spent)
        return {"status": "ok", "version": version, "spent": spent, "total": total, "budget": budget,
                "split": split, "over": over,
                "remaining": None if budget is None else round(budget - total, 2)}

    # -- stage 9: rules on objections (D2) -------------------------------------------------
    def objection_refusal(self, invocation: Invocation, decision: str, basis: str | None,
                          quote: str | None) -> str | None:
        if self.settings.strict_roles and decision == "object":
            refusal = self.grounded_objection(basis, quote)
            if refusal:
                return refusal
        if not self.settings.strict_objections:
            return None
        if decision == "agree":
            if invocation.role == "steward" and self.card is None:
                return "管家同意前要先用 write_card 写好需求卡，并对照需求卡审这一版"
            return None
        if basis not in ("user", "card", "check", "candidates") or not quote:
            return "反对要写依据：basis（user / card / check / candidates）和 quote（依据里的原文）"
        if basis == "user" and _squash(quote) not in _squash(self.request.nature_language):
            return "quote 不在用户原话里；请一字不差地引用用户说的那句"
        if basis == "card":
            card = _json(self.card.to_dict()) if self.card else ""
            if _squash(quote) not in _squash(card):
                return "quote 不在需求卡里；请引用需求卡的条目原文"
        return None

    def grounded_objection(self, basis: str | None, quote: str | None) -> str | None:
        """Agentic: an objection must rest on something checkable. In real runs a plan that had passed
        every official check (hidden constraints included) was voted down for "the walk from the metro
        to the airport looks too short" (a route the official goto tool itself returned) and never reached
        the judge. Routes, fares and costs come from official data through fill_routes; doubting them is
        not grounds for an objection."""
        if basis not in ("user", "card", "check", "candidates") or not quote:
            return ("反对要写依据：basis（user 用户原话 / card 需求卡 / check 自查报出的问题 / candidates 候选清单）"
                    "和 quote（依据里的原文）。路线、交通费和计费由程序用官方数据算出，不能作为反对理由。")
        squash = _squash(quote)
        if basis == "user" and squash not in _squash(self.request.nature_language):
            return "quote 不在用户原话里；请一字不差地引用用户说的那句"
        if basis == "card" and squash not in _squash(_json(self.card.to_dict()) if self.card else ""):
            return "quote 不在需求卡里；请引用需求卡的条目原文"
        if basis == "check":
            latest = self.latest()
            problems = self.check_problems.get(plan_key(latest["plan"])) if latest else None
            if problems is None:
                return "这一版还没有自查记录；先用 check_plan 查一遍（不带 plan 就查最新草稿），再按报出的问题反对"
            if not problems:
                return "check_plan 对这一版没有报出任何问题，不能以 check 为依据反对；路线和费用由官方数据算出"
            if not any(squash in _squash(item) or _squash(item) in squash for item in problems):
                return "quote 要引用 check_plan 对这一版报出的问题原文：" + "；".join(problems[:3])
        if basis == "candidates":
            with self.lock:
                pool = _json({group: list(self.candidates[group]) for group in GROUPS})
            if squash not in _squash(pool):
                return "quote 不在候选清单里；请引用候选清单的原文"
        return None

    # -- stage 9 tools, dispatched by CallbackHub ---------------------------------------------
    def call_tool(self, invocation: Invocation, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = {"hold_ball": self.tool_hold, "handoff": self.tool_handoff, "write_handoff": self.tool_note,
                   "read_messages": self.tool_read, "search_thread": self.tool_search,
                   "review_verdict": self.tool_review, "search_evidence": self.tool_evidence,
                   "write_note": self.tool_write_note, "read_lesson": self.tool_lesson,
                   "set_budget": self.tool_set_budget, "cost_breakdown": self.tool_cost,
                   "share_day_outline": self.tool_outline, "choose_hotel": self.tool_hotel,
                   "fill_routes": self.tool_fill}[name]
        try:
            return handler(invocation, arguments)
        except (TypeError, ValueError) as exc:
            return {"status": "invalid_input", "error": f"参数有误：{exc}"}

    def tool_hold(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        kind = arguments.get("wait_for")
        target = arguments.get("seconds") if kind == "seconds" else arguments.get("version")
        if kind == "votes" and target is None:
            latest = self.latest()
            target = latest["version"] if latest else None
            if target is None:
                return {"status": "invalid_input", "error": "群里还没有提案，没有表态可等"}
        with self.lock:
            snapshot = {"plans": len(self.plans), "candidates": self.candidate_versions}
        hold, refusal, replaced = self.holds.place(invocation.role, str(arguments.get("reason") or ""),
                                                   str(arguments.get("next_step") or ""), kind, target, snapshot)
        if refusal:
            return {"status": "invalid_input", "error": refusal}
        invocation.routed = True
        what = {"seconds": f"{target} 秒后", "votes": f"第 {target} 版表态齐了", "plan": "有新提案",
                "candidates": "候选清单更新"}[kind]
        self.post(invocation.role, "hold", f"（等待{what}）{hold.reason}",
                  hold_id=hold.id)
        self.run.event("hold_placed", {**hold.to_dict(), "replaced": replaced.id if replaced else None})
        return {"status": "ok", "hold_id": hold.id, "wait_for": kind,
                "deadline_seconds": round(hold.deadline - hold.placed_at),
                "note": "球还在你手上；条件满足或到时限时程序会叫醒你" +
                        (f"（替换了你之前的 {replaced.id}）" if replaced else "")}

    def hold_met(self, hold: Any) -> bool:
        with self.lock:
            if hold.kind == "plan":
                return len(self.plans) > hold.snapshot["plans"]
            if hold.kind == "candidates":
                return self.candidate_versions > hold.snapshot["candidates"]
            if hold.kind == "votes":
                version = int(hold.target)
                if version > len(self.plans) or version < 1:
                    return True
                if len(self.plans) > version:  # superseded by a newer proposal
                    return True
                votes = self.plans[version - 1]["votes"]
                return all(role in votes for role in ROLES)
        return False

    def tool_handoff(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        target, message = arguments.get("to"), str(arguments.get("message") or "").strip()
        if target not in ROLES or target == invocation.role or not message:
            return {"status": "invalid_input", "error": "to 是另一位队友（steward / guide / driver），message 不能为空"}
        seq = self.post(invocation.role, "handoff", f"（交给{ROLE_NAMES[target]}）{message}", targets=[target])
        pushed = self.mailbox.enqueue(target, invocation.role, "mention", message, trigger=seq,
                                      dedupe=("a2a", target, invocation.id), substantive=invocation.worked)
        invocation.asked.add(target)
        invocation.routed = True
        if not pushed.added and pushed.reason != "duplicate":
            return {"status": "ok", "delivered": False, "refused": {target: pushed.reason},
                    "note": "没有送达；请直接提案、表态或找第三人"}
        return {"status": "ok", "note": f"已交给{ROLE_NAMES[target]}"}

    def tool_note(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        note = {key: str(arguments.get(key) or "").strip()[:600] for key in HANDOFF_PARTS}
        if not (note["done"] and note["state"] and note["next_step"]):
            return {"status": "invalid_input", "error": "至少要写 done、state、next_step 三段"}
        self.sessions.write_note(invocation.role, note)
        self.run.event("handoff_note", {"role": invocation.role, **note})
        return {"status": "ok", "note": "交接说明已保存；下一段会话开头会给你看"}

    def tool_read(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        seqs = arguments.get("seqs")
        if not isinstance(seqs, list) or not seqs or not all(type(item) is int for item in seqs[:10]):
            return {"status": "invalid_input", "error": "seqs 是消息编号列表（整数，最多 10 个）"}
        names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
        with self.lock:
            found = [self.messages[seq - 1] for seq in seqs[:10] if 1 <= seq <= len(self.messages)]
        self.counters["reads"] += 1
        messages = [{"seq": item["seq"], "who": names.get(item["author"], item["author"]),
                     "text": _brief(item["text"], 4000)} for item in found if self.visible(invocation.role, item)]
        return {"status": "ok" if messages else "empty", "messages": messages}

    def tool_search(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        query = _squash(str(arguments.get("query") or ""))
        limit = arguments.get("limit") if type(arguments.get("limit")) is int else 5
        if not query:
            return {"status": "invalid_input", "error": "query 不能为空"}
        names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
        with self.lock:
            messages = list(self.messages)
        self.counters["searches"] += 1
        matches = []
        for item in reversed(messages):
            if not self.visible(invocation.role, item):
                continue
            text = item["text"] or ""
            at = _squash(text).find(query)
            if at >= 0:
                matches.append({"seq": item["seq"], "who": names.get(item["author"], item["author"]),
                                "snippet": _brief(text[max(0, at - 80): at + 220], 300)})
        return {"status": "ok" if matches else "empty", "matches": matches[:max(1, min(limit, 10))],
                "total_count": len(matches)}

    def tool_review(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        version, verdict = arguments.get("version"), arguments.get("verdict")
        quote, reason = str(arguments.get("quote") or "").strip(), str(arguments.get("reason") or "").strip()
        with self.lock:
            reviewer = self.review_pending.get(version) if type(version) is int else None
            decided = self.reviewed.get(version) if type(version) is int else None
        if reviewer != invocation.role or decided:
            return {"status": "forbidden", "error": "现在没有请你审查这一版"}
        if verdict not in ("pass", "block"):
            return {"status": "invalid_input", "error": "verdict 是 pass 或 block"}
        if verdict == "block" and (not quote or _squash(quote) not in _squash(self.request.nature_language)):
            return {"status": "invalid_input", "error": "block 必须一字不差地引用用户原话里被违背的那句（quote）"}
        with self.lock:
            self.reviewed[version] = verdict
            if verdict == "block":
                self.blocked.add(version)
                if self.pending_judge == version:
                    self.pending_judge = None
                author = self.plans[version - 1]["author"]
        invocation.routed = True
        if verdict == "pass":
            self.post(invocation.role, "review", f"（交付前审查：第 {version} 版通过）{reason}", version=version)
            return {"status": "ok", "note": "已记录，程序将判定这一版"}
        self.counters["review_blocks"] += 1
        seq = self.post(invocation.role, "review", f"（交付前审查：第 {version} 版拦下）用户原话「{quote}」——{reason}",
                        version=version)
        if author != invocation.role:
            self.mailbox.enqueue(author, invocation.role, "objection", f"审查拦下第 {version} 版：「{quote}」{reason}",
                                 trigger=seq, dedupe=("review", author, version))
        return {"status": "ok", "note": "已拦下；提案人会收到你的意见"}

    def tool_evidence(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.evidence is None:
            return {"status": "forbidden", "error": "证据库没有开启"}
        limit = arguments.get("limit") if type(arguments.get("limit")) is int else 5
        matches = self.evidence.search(str(arguments.get("query") or ""), max(1, min(limit, 8)))
        return {"status": "ok" if matches else "empty", "matches": matches}

    def tool_write_note(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        text = str(arguments.get("text") or "").strip()
        if self.notebook is None or not text:
            return {"status": "invalid_input", "error": "text 不能为空" if text else "笔记本没有开启"}
        kept = self.notebook.add(invocation.role, text, uid=self.request.uid, run=self.run.path.name,
                                 split=self.case.split)
        return {"status": "ok", "note": "已记下" if kept else "评测样本的运行不写笔记本（防泄漏）"}

    def tool_lesson(self, invocation: Invocation, arguments: dict[str, Any]) -> dict[str, Any]:
        lesson = self.cues.read(str(arguments.get("id") or "")) if self.cues else None
        if lesson is None:
            return {"status": "not_found", "error": "没有这条经验"}
        return {"status": "ok", "lesson": lesson}

    # -- stage 9: news during a turn (B6), the user's voice (A5), stopping one role (F3) ----------
    IMPORTANT = frozenset({"judge", "plan", "interject", "review"})

    def interrupts(self, invocation: Invocation) -> str | None:
        if not self.settings.inject:
            return None
        names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
        with self.lock:
            new = [item for item in self.messages[invocation.seen:]
                   if item["author"] != invocation.role and item["kind"] not in QUIET_KINDS
                   and self.visible(invocation.role, item)]
            important = [item for item in new if item["kind"] in self.IMPORTANT or item["author"] == "user"
                         or (item["kind"] == "vote" and item.get("decision") == "object")
                         or invocation.role in (item.get("targets") or [])]
            if not important:
                return None
            invocation.seen = len(self.messages)
        self.counters["injected"] += 1
        self.run.event("injected", {"role": invocation.role, "invocation": invocation.id,
                                    "seqs": [item["seq"] for item in new]})
        lines = ["（你工作期间群里有新消息，先看一眼再继续）"]
        lines += [f"[{item['seq']}] {names.get(item['author'], item['author'])}：{_brief(item['text'], 300)}"
                  for item in new[-HELD_PREVIEWS:]]
        return "\n".join(lines)

    def interject(self, text: str, to: list[str] | None = None) -> int:
        """The user speaks in the middle of a run: urgent work for the named roles (default all)."""
        text = text.strip()
        if not text:
            raise ValueError("插话不能为空")
        targets = [role for role in (to or ROLES) if role in ROLES] or list(ROLES)
        seq = self.post("user", "interject", text, targets=targets)
        for role in targets:
            self.mailbox.enqueue(role, "user", "steer", text, trigger=seq, dedupe=("steer", role, seq), urgent=True)
        self.mailbox.reset_streak()
        self.counters["interjections"] += 1
        self.run.event("interjected", {"seq": seq, "to": targets})
        return seq

    def stop_role(self, role: str) -> int:
        stopped = 0
        for live in self.hub.live():
            if live.role == role:
                live.stop.set()
                stopped += 1
        if stopped:
            self.counters["role_stops"] += 1
            self.run.event("role_stopped", {"role": role, "invocations": stopped})
        return stopped

    def status_view(self) -> dict[str, Any]:
        """Stage 9 F1 (page): what the page shows next to the chat (queues, who is speaking, holds, votes, budgets)."""
        latest = self.latest()
        with self.lock:
            votes = {role: (latest["votes"].get(role) or ("pending",))[0] for role in ROLES} if latest else {}
        names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
        now = time.time()
        with self.lock:
            log = [dict(item, ago=round(now - item["time"], 1)) for item in self.dispatch_log[-15:]]
            enqueued_at = {}
            for item in self.dispatch_log:
                if item["kind"] == "enqueued":
                    enqueued_at.setdefault((item.get("to"), item.get("what"), item.get("reason")), item["time"])
        return {"queues": {role: [item.kind for item in self.mailbox.pending_for(role)] for role in ROLES},
                "queue_items": {role: [{"id": item.id, "kind": item.kind, "from": names.get(item.sender, item.sender),
                                        "reason": item.reason[:60], "merged": len(item.merged),
                                        "waiting": round(now - enqueued_at.get((role, item.kind, item.reason[:60]), now), 1)}
                                       for item in self.mailbox.pending_for(role)] for role in ROLES},
                "dispatch_log": log,
                "queue": self.queue_view(),
                "speaking": sorted({live.role for live in self.hub.live()}),
                "holds": [hold.to_dict() for hold in self.holds.live()],
                "latest_version": latest["version"] if latest else None, "votes": votes,
                "turns": dict(self.mailbox.turns), "asks_open": len(self.asks.open_requests()),
                "sessions": self.sessions.stats(), "counters": dict(self.counters)}

    # -- stage 9 D3: pre-judge gate ---------------------------------------------------------------
    def gate(self, version: int) -> list[str]:
        """What is missing before an agreed version may go to the judge (empty: nothing)."""
        with self.lock:
            proposal = self.plans[version - 1]
            missing = []
            if not self.check_results.get(plan_key(proposal["plan"])):
                missing.append("这一版行程没有通过 check_plan 自查的记录（要先自查通过同一份行程）")
            open_asks = [request.id for request in self.asks.requests.values()
                         if request.asker == proposal["author"] and not request.delivered]
            if open_asks:
                missing.append(f"提案人还有没收到答复的提问 {', '.join(open_asks)}")
        return missing


# -- the run -----------------------------------------------------------------------

def run_chat(
    config: Config,
    case: BenchmarkCase,
    *,
    steward: Provider,
    guide: Provider,
    driver: Provider,
    settings: ChatSettings = ChatSettings(),
    guide_tools: Any = None,
    driver_tools: Any = None,
    validate: Callable[..., dict[str, Any]] = validate_plan,
    check_environment: Callable[[Config], dict[str, Any]] = doctor,
    cancel: Event | None = None,
    resume: Path | str | None = None,
) -> dict[str, Any]:
    mode = "chat"
    run = RunArtifacts(config.runs_dir, mode=mode)
    started = time.monotonic()
    request = case.planner
    cancel = cancel or Event()
    providers = {"steward": steward, "guide": guide, "driver": driver}
    models = {role: getattr(provider, "model", None) for role, provider in providers.items()}
    usage: dict[str, Any] = {key: (None if "tokens" in key else 0) for key in USAGE_KEYS}
    invocations: list[dict[str, Any]] = []
    versions: list[dict[str, Any]] = []
    room = Room(config, case, run, settings, validate, models=models,
                roster=STRICT_ROSTER if settings.strict_roles else ROSTER)
    emit("chat_room", run_id=run.path.name, room=room)  # F3: the page can talk to a live room
    slots = RoleSlots()
    tracer = Tracer(run.path / "chat" / "trace.jsonl" if settings.telemetry else None, otel=settings.otel)
    run_span = tracer.start("chat.run", uid=request.uid, workers=settings.workers, session=settings.session)
    callback_server: CallbackServer | None = None
    snapshot_key: list[Any] = [None]
    state: dict[str, Any] = {"stop_reason": None, "report": None, "nudges": 0, "judged": 0, "status": None,
                             "consensus": False, "no_consensus_plan_passed": None}

    def stage9_stats() -> dict[str, Any]:
        mail = room.mailbox.stats()
        usage_table: dict[str, dict[str, int]] = {}
        for (role, tool), count in sorted(room.hub.usage.items()):
            usage_table.setdefault(role, {})[tool] = count
        counters = dict(room.counters)
        stats = {**counters, "refused_pushes": sum(mail["refused"].values()), "held_calls": room.held_calls,
                 "requeued": mail["requeued"], "nudges": state["nudges"], "pingpong_blocks": mail["pingpong_blocks"]}
        holds = room.holds.stats()
        sessions = room.sessions.stats()
        result = {**counters, "tool_usage": usage_table, "holds": holds, "holds_used": holds["holds"],
                  "sessions": sessions, "session_seals": sessions["seals"], "friction": friction(stats),
                  "review": dict(room.reviewed), "callback_url": callback_server.url if callback_server else None}
        if room.evidence is not None:
            result["evidence"] = room.evidence.stats()
        if room.cues is not None:
            result["cues"] = state.get("cue_outcome") or room.cues.outcome(None)
        return result

    def outcome(status: str, *, plan_passed: bool = False, error: str | None = None) -> dict[str, Any]:
        run_span.set(status=status, judged=state["judged"], proposals=len(room.plans))
        run_span.end("OK" if status != "error" else "ERROR")
        mail = room.mailbox.stats()
        asks = room.asks.stats()
        summary = {
            "uid": request.uid, "split": case.split, "mode": mode, "models": models, "model": models["driver"],
            "settings": {"workers": settings.workers, "ask_timeout": settings.ask_timeout,
                         "max_submissions": settings.max_submissions, "token_budget": settings.token_budget,
                         "limits": settings.limits.__dict__},
            "plan_passed": plan_passed, "first_passed": versions[0]["passed"] if versions else None,
            "consensus": state["consensus"], "no_consensus_plan_passed": state["no_consensus_plan_passed"],
            "proposals": len(room.plans), "submissions": state["judged"], "final_version": len(versions) or None,
            "stop_reason": state["stop_reason"], "versions": versions, "invocations": invocations,
            "messages": len(room.messages), "mailbox": mail, "ask_stats": asks, "self_checks": room.self_checks,
            "nudges": state["nudges"], "stale_tool_calls": room.hub.refused,
            **stage9_stats(), "telemetry": tracer.summary(),
            "parallel": {"max_roles_at_once": slots.max_parallel, "slot_waits": slots.waits},
            **usage, "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        if error:
            summary["error"] = error
        run.write_json("chat/thread.json", room.messages)
        run.write_json("chat/queue.json", room.queue_view())  # the scheduling queue as it ended
        run.finish(status, summary)
        return {"status": status, "plan_passed": plan_passed, "first_passed": summary["first_passed"],
                "final_visible_passed": versions[-1]["visible_passed"] if versions else False,
                **report_flags(state["report"]), "repairs_used": max(0, state["judged"] - 1),
                "planner_status": "completed" if room.plans else "no_plan",
                "model_calls": usage["model_calls"], "tool_calls": usage["tool_calls"],
                "total_tokens": usage["total_tokens"], "cached_tokens": usage.get("cached_tokens"),
                "elapsed_seconds": summary["elapsed_seconds"],
                "self_checks": room.self_checks, "asks": asks["asks"], "consensus": state["consensus"],
                "proposals": len(room.plans), "turns": sum(mail["turns"].values()), "hops": mail["hops"],
                "pingpong_blocks": mail["pingpong_blocks"], "max_roles_at_once": slots.max_parallel,
                "requeued": mail["requeued"], "held_calls": room.held_calls,
                "boundary_refusals": summary["boundary_refusals"], "budget_calls": summary["budget_calls"],
                **{key: summary[key] for key in ("hints", "gate_blocks", "review_blocks", "watchdog_stops",
                                                  "interjections", "friction", "holds_used", "session_seals")},
                "steer_at": state.get("steer_at"), "billed_tokens_at_steer": state.get("tokens_at_steer"),
                "run_dir": str(run.path), **({"error": error} if error else {})}

    def judge(version: int, *, final: bool = False) -> tuple[dict[str, Any], list[Issue]]:
        """The official checks on one version; hidden constraints run here and only here."""
        proposal = room.plans[version - 1]
        plan = proposal["plan"]
        with room.lock:
            room.judged.add(version)
        number = len(versions) + 1
        card = room.card_or_default()
        with room.lock:
            candidates = {group: list(room.candidates[group]) for group in GROUPS}
        run.write_json(f"plans/v{number:03d}.json", plan)
        run.event("validation_started", {"version": number, "proposal": version, "final": final})
        with tracer.span("chat.judge", run_span, version=version, final=final) as span:
            report = validate(upstream_root=config.upstream_root, query=request.to_dict(),
                              constraints=list(case.constraints), plan=plan, timeout=config.timeout_seconds)
            span.set(passed=bool(report.get("passed")), status=report.get("status"))
        run.write_json(f"reports/v{number:03d}.json", report)
        issues = review(plan, report, card, candidates) if report.get("status") == "ok" else []
        run.write_json(f"issues/v{number:03d}.json", [issue.to_dict() for issue in issues])
        versions.append({"version": number, "proposal": version, "author": proposal["author"],
                         "status": report.get("status"), "passed": bool(report.get("passed")),
                         "visible_passed": visible_passed(report), "issues": len(issues), "agreed": not final})
        run.event("validation_completed", {"version": number, "passed": bool(report.get("passed")),
                                           "issues": len(issues)})
        state["report"] = report
        return report, issues

    def finish_report(status: str, plan_passed: bool) -> dict[str, Any]:
        report = state["report"]
        run.write_json("report.json", report)
        run.write_text("itinerary.md", render_itinerary(room.plans[versions[-1]["proposal"] - 1]["plan"]))
        text = render_report(report, mode, request.nature_language, model_calls=usage["model_calls"])
        lines = ["", "## 群聊过程", "",
                 f"共 {len(room.messages)} 条消息、{len(room.plans)} 版提案、判定 {state['judged']} 次；"
                 f"结束原因：{state['stop_reason']}；三人达成一致：{'是' if state['consensus'] else '否'}。", ""]
        lines += [f"- 第 {item['proposal']} 版（{ROLE_NAMES.get(item['author'], item['author'])}提交）："
                  f"可见检查 {'通过' if item['visible_passed'] else '未通过'}；整体 {'通过' if item['passed'] else '未通过'}"
                  + ("" if item["agreed"] else "（没有达成一致，只作记录）") for item in versions]
        run.write_text("report.md", text + "\n".join(lines) + "\n")
        return outcome(status, plan_passed=plan_passed)

    def deliver_summaries() -> None:
        for ask in room.asks.due():
            answers = ask.state.answers
            lines = [f"{ROLE_NAMES[role]}：{_brief(answer.get('text'), 400)}" for role, answer in answers.items()]
            missing = ask.state.missing
            if missing:
                lines.append("没回答：" + "、".join(ROLE_NAMES[role] for role in missing))
            body = f"（{ask.id} 结果汇总，状态 {ask.state.status}）问：{ask.question}\n" + "\n".join(lines)
            run.write_json(f"asks/{ask.id}.json", ask.summary())
            private = {"visible_to": [ask.asker, *ask.state.targets]} if ask.id in room.private_asks else {}
            seq = room.post("system", "ask_summary", body, request_id=ask.id, status=ask.state.status, **private)
            room.mailbox.enqueue(ask.asker, "system", "summary", body, trigger=seq, request_id=ask.id,
                                 dedupe=("summary", ask.id))
            for role in missing:  # Cat Café: a timed-out dispatch is aborted
                for live in room.hub.live():
                    if live.role == role and live.chain and live.chain[-1] == ask.asker and live.id in asking_only:
                        live.stop.set()

    # running turns: future -> (role, invocation, batch, desk-holder)
    running: dict[Future, tuple[str, Invocation, list[Envelope], dict[str, Any]]] = {}
    asking_only: set[str] = set()   # invocations whose batch was only ask items (may be stopped on timeout)
    turn_number = 0

    def start_turn(pool: ThreadPoolExecutor, role: str) -> None:
        nonlocal turn_number
        batch = room.mailbox.take(role)
        if not batch:
            return
        turn_number += 1
        chain = max((item.chain for item in batch if item.kind == "ask"), key=len, default=())
        invocation = room.hub.issue(role, chain=chain)
        if all(item.kind == "ask" for item in batch):
            asking_only.add(invocation.id)
        base = {"steward": NoTools(), "guide": guide_tools, "driver": driver_tools}[role]
        desk = ChatDesk(base, room.hub, invocation)
        review_turn = any(item.kind == "review" for item in batch)
        history, cold = room.sessions.prepare(role)
        if review_turn:  # D1: the reviewer reads with fresh eyes, not with its own session
            history, cold = [], True
        materials = room.materials(role, batch, invocation, cold=cold)
        task = AgentTask(role=role, request=request, base_version=len(room.plans), materials=materials,
                         history=history)
        stage = f"turns/{turn_number:03d}-{role}"
        run.write_json(f"{stage}/input.json", {"role": role, "invocation": invocation.id,
                                               "envelopes": [item.to_dict() for item in batch],
                                               "materials": materials, "cold": cold,
                                               "carried_messages": len(history)})
        run.write_text(f"{stage}/prompt.md", render_chat_task(task))  # F2: exactly what this turn was told
        run.event("turn_started", {"turn": turn_number, "role": role, "invocation": invocation.id,
                                   "envelopes": [item.id for item in batch], "model": models[role]})
        if cancel.is_set():
            invocation.stop.set()
        context = contextvars.copy_context()  # keep the chat UI's observer in worker threads
        span = tracer.start("chat.turn", run_span, role=role, turn=turn_number, model=models[role],
                            cold=cold, carried=len(history), envelopes=",".join(item.kind for item in batch))
        holder = {"stage": stage, "turn": turn_number, "started": time.monotonic(), "span": span,
                  "review": review_turn, "cold": cold}
        future = pool.submit(context.run, slots.run, run.path.name, role,
                             lambda: providers[role].invoke(task, desk, cancel=invocation.stop))
        running[future] = (role, invocation, batch, holder)

    def end_turn(future: Future, role: str, invocation: Invocation, batch: list[Envelope],
                 holder: dict[str, Any]) -> None:
        room.hub.revoke(invocation)
        asking_only.discard(invocation.id)
        try:
            result: AgentResult = future.result()
        except Exception as exc:  # noqa: BLE001 - one broken turn must not end the room
            result = AgentResult(role=role, base_version=0, proposal={"error": f"{type(exc).__name__}: {exc}"},
                                 status="failed")
        proposal = result.proposal
        room.ledger_turn_done(role, batch, result.status)
        add_usage(usage, result.usage)
        invocations.append({"turn": holder["turn"], "role": role, "status": result.status,
                            "envelopes": [item.kind for item in batch],
                            **{key: result.usage.get(key) for key in USAGE_KEYS}})
        run.write_json(f"{holder['stage']}/result.json", {
            "status": result.status, "usage": result.usage, "error": proposal.get("error"),
            "text": proposal.get("text"), "trace": proposal.get("trace", [])})
        run.write_json(f"{holder['stage']}/messages.json", proposal.get("messages", []))
        output = proposal.get("output")
        if result.status == "completed" and output:
            text = output["text"]
            seq = room.post(role, "say", text, turn=holder["turn"])
        else:
            if proposal.get("error") and result.status != "cancelled":
                state["last_turn_error"] = str(proposal["error"])  # surfaced if the group never gets to a plan
            text = f"（这次发言没有完成：{result.status}，{_brief(proposal.get('error'), 200)}）"
            if result.status == "cancelled" and state["status"] is not None:
                text = "（讨论已经有结果，这一轮提前收尾）"  # stopped because the room was decided, not a failure
            retry = result.status in RETRY_STATUSES or (holder.get("watchdog") and result.status == "cancelled")
            if retry and not cancel.is_set() and state["status"] is None:
                # Cat Café keeps a failed target's work queued; we put it back once, at the front
                given_up = room.mailbox.requeue(role, batch)
                if len(given_up) < len(batch):
                    text += "（已放回队列，稍后重试一次）"
                batch = given_up
            seq = room.post(role, "error", text, turn=holder["turn"])
        run.event("turn_completed", {"turn": holder["turn"], "role": role, "status": result.status, **result.usage})
        holder["span"].set(status=result.status, total_tokens=result.usage.get("total_tokens"),
                           tool_calls=result.usage.get("tool_calls"))
        holder["span"].end("OK" if result.status == "completed" else "ERROR")
        if result.status == "completed" and not holder["review"]:  # B1: the session carries on
            room.commit_view(role, invocation)
            transcript = list(proposal.get("messages") or [])
            if transcript and proposal.get("text"):  # the final reply ends the turn; keep it in the session
                transcript.append({"role": "assistant", "content": proposal["text"]})
            sealed = room.sessions.absorb(role, transcript, proposal.get("carried", 0))
            if sealed:
                run.event("session_sealed", sealed)
        if holder["review"]:
            for item in batch:
                with room.lock:
                    version = next((v for v, who in room.review_pending.items() if who == role
                                    and v not in room.reviewed), None)
                if item.kind == "review" and version is not None:
                    room.reviewed[version] = "skipped"  # no verdict: the review does not block the judge
                    run.event("review_skipped", {"version": version, "role": role})
        if invocation.worked:
            room.mailbox.note_work(role)
        answer = {"status": "ok" if result.status == "completed" else "error", "text": text, "seq": seq}
        for item in batch:
            if item.kind == "ask" and item.request_id:
                if not room.asks.record(item.request_id, role, answer):
                    run.write_json(f"asks/{item.request_id}-late-{role}.json", answer)
                    run.event("ask_late", {"request_id": item.request_id, "role": role})
        if result.status != "completed":
            return
        mentions = parse_mentions(text, author=role)
        # Cat Café F167 Phase D: real work or a long message restarts a same-pair streak at 1
        substantive = invocation.worked or len(text) > settings.limits.long_text
        for mention in mentions:
            if mention.target in invocation.asked:  # the same call went out as an ask already
                run.event("mention_deduped", {"from": role, "to": mention.target, "seq": seq})
                continue
            pushed = room.mailbox.enqueue(mention.target, role, "mention", mention.reason or "（见群里的消息）",
                                          trigger=seq, dedupe=("a2a", mention.target, invocation.id),
                                          solo=len(mentions) == 1, substantive=substantive)
            if pushed.warn_pingpong:
                room.warnings[mention.target] = (f"提醒：你和{ROLE_NAMES[role]}已经连续来回 {pushed.pair_count} 次，"
                                                 "请拿出实质进展（查询、提案、表态），或交给第三人，不要继续客套。")
            if not pushed.added:
                note = {"pingpong_terminated": "两人来回太多次，这次 @ 被拦下；请直接提案、表态或找第三人",
                        "depth_limit": "本次运行的互相 @ 次数已用完",
                        "role_limit": f"{ROLE_NAMES[mention.target]}本次运行的发言次数已用完",
                        "full": f"{ROLE_NAMES[mention.target]}手上排队的事太多",
                        "duplicate": None, "closed": None}.get(pushed.reason, pushed.reason)
                if note:
                    room.post("system", "refused", f"（@{ROLE_NAMES[mention.target]} 没有送达：{note}）",
                              reason=pushed.reason)
        # Cat Café #417 / #1062: "交给 @导游 处理" mid-line does not route; say so instead of going quiet
        routed = {mention.target for mention in mentions} | invocation.asked
        missed = inline_handoffs(text, author=role, routed=routed)
        if missed:
            names = "、".join(f"@{ROLE_NAMES[target]}" for target in missed)
            room.post("system", "hint", f"（路由提示）想叫 {names}？把它单独放到新的一行开头，才会叫到人。",
                      targets=missed)
            room.warnings[role] = (f"上次发言里你在句子中间写了 {names}，这不会叫到人。"
                                   "要找谁，就把 @名字 放在单独一行的开头。")
            run.event("mention_inline", {"from": role, "to": missed, "seq": seq})
            room.counters["hints"] += 1
        # Cat Café F167 C2: a reply that passes the ball (or claims a result) but routes nobody
        answering_only = bool(batch) and all(item.kind == "ask" for item in batch)
        why = false_finish(text, routed=invocation.routed, mentioned=bool(mentions) or bool(missed),
                           answering_only=answering_only)
        if why == "done" and invocation.worked:
            why = None  # it did the work it reports; nobody has to be called for that
        if why and state["status"] is None:
            room.post("system", "hint", "（路由提示）这条发言像是把事情交出去了，但没有叫到任何人："
                      "需要谁接手就行首 @ 名字或用 handoff；要等某件事就用 hold_ball；事情到你这里结束就不用管。",
                      reason=why)
            room.warnings[role] = ("上次你的发言像是要别人接手或在等某件事，但没有 @ 任何人、也没有持球，"
                                   "所以没有人会被叫到。这次请明确：行首 @ 名字 / handoff / hold_ball。")
            room.counters["hints"] += 1
            room.counters["false_finish"] += 1
            run.event("false_finish", {"role": role, "seq": seq, "kind": why})
        # E4: a tool call written as text does nothing
        written = text_tool_calls(text)
        if written:
            room.post("system", "hint", f"（工具提示）发言里写了 {'、'.join(written)} 的调用文字，这不会执行；"
                      "要用工具就直接调用工具。", tools=written)
            room.warnings[role] = f"上次你在回复里写了 {'、'.join(written)} 的调用文字，没有执行。要用工具请直接调用。"
            room.counters["hints"] += 1
            room.counters["text_tool_calls"] += 1
            run.event("text_tool_call", {"role": role, "tools": written, "seq": seq})

    def nudge() -> bool:
        """The room is quiet without an agreed plan: remind once more, or give up."""
        if state["nudges"] >= settings.max_nudges:
            return False
        state["nudges"] += 1
        latest = room.latest()
        targets: list[tuple[str, str]] = []
        if latest is None:
            targets = [("driver", "群里还没有行程提案。请用现有候选排出一版，用 propose_plan 提交；缺候选就 @导游。")]
        else:
            missing = [role for role in ROLES if role not in latest["votes"]]
            objections = [role for role, vote in latest["votes"].items() if vote[0] == "object"]
            if missing:
                targets = [(role, f"第 {latest['version']} 版还没等到你的表态，请用 vote 同意或反对。")
                           for role in missing]
            elif objections:
                targets = [(latest["author"], f"第 {latest['version']} 版有反对意见（{room.votes_text(latest)}），"
                                              "请据此修改后重新提交，或说明理由请对方改投。")]
        seq = room.post("system", "nudge", f"（主持人提醒，第 {state['nudges']} 次）还没有三人都同意的行程。")
        sent = [room.mailbox.enqueue(role, "system", "nudge", text, trigger=seq,
                                     dedupe=("nudge", role, state["nudges"])).added for role, text in targets]
        return any(sent)

    def watchdog() -> None:
        """H1 (Cat Café F118 liveness): a turn past its wall-clock limit is stopped; its work is retried once."""
        if not settings.turn_timeout:
            return
        now = time.monotonic()
        for role, invocation, _, holder in running.values():
            if not holder.get("watchdog") and now - holder["started"] > settings.turn_timeout:
                holder["watchdog"] = True
                invocation.stop.set()
                room.counters["watchdog_stops"] += 1
                run.event("watchdog_stop", {"role": role, "turn": holder["turn"],
                                            "seconds": round(now - holder["started"], 1)})

    def wake_holds() -> None:
        for hold in room.holds.due(room.hold_met):
            met = hold.status == "woken"
            condition = "等的条件已经满足" if met else "等的事情到时限还没发生"
            text = (f"你上轮持球（{hold.reason}）：{condition}。球仍在你手上，现在执行：{hold.next_step}。"
                    "若条件仍未满足：再持一次球，或交给别人。")
            room.mailbox.enqueue(hold.role, "system", "wake", text, dedupe=("wake", hold.id))
            run.event("hold_woken", hold.to_dict())

    def before_judge(version: int) -> bool:
        """D3 gate and D1 review; True when the version may go to the judge now."""
        if settings.gate and version not in room.gate_passed:
            missing = room.gate(version)
            if missing:
                with room.lock:
                    room.pending_judge = None
                    room.blocked.add(version)
                    author = room.plans[version - 1]["author"]
                room.counters["gate_blocks"] += 1
                body = f"（交付门禁）第 {version} 版暂不交判定：" + "；".join(missing) + "。请处理后提交新的一版。"
                seq = room.post("system", "gate", body, version=version)
                room.mailbox.enqueue(author, "system", "gate", body, trigger=seq, dedupe=("gate", author, version))
                run.event("gate_blocked", {"version": version, "missing": missing})
                return False
            room.gate_passed.add(version)
        if settings.review and version not in room.reviewed:
            if version not in room.review_pending:
                author = room.plans[version - 1]["author"]
                reviewer = "steward" if author != "steward" else "guide"
                room.review_pending[version] = reviewer
                seq = room.post("system", "review_request", f"（交付前审查）三人都同意了第 {version} 版；"
                                f"请{ROLE_NAMES[reviewer]}用全新视角对照用户原话审一遍。", version=version)
                pushed = room.mailbox.enqueue(
                    reviewer, "system", "review",
                    f"第 {version} 版三人都同意了。请只看用户原话、需求卡和这一版行程，逐句对照用户原话，"
                    f"用 review_verdict 给出 pass 或 block（block 要一字不差引用被违背的那句原话）。",
                    trigger=seq, dedupe=("review", reviewer, version))
                if not pushed.added:
                    room.reviewed[version] = "skipped"
                    return True
            return False
        return True

    def write_state() -> None:
        """H2 (Cat Café F048 restart recovery): enough state to carry on after a crash."""
        if not settings.snapshot:
            return
        key = (len(room.messages), len(room.plans), room.mailbox.pending(), state["judged"], len(running))
        if key == snapshot_key[0]:
            return
        snapshot_key[0] = key
        with room.lock:
            data = {"format": 1, "uid": request.uid, "messages": list(room.messages),
                    "plans": [{**plan, "votes": {role: list(vote) for role, vote in plan["votes"].items()}}
                              for plan in room.plans],
                    "card": room.card.to_dict() if room.card else None, "candidates": room.candidates,
                    "candidate_versions": room.candidate_versions, "judged": sorted(room.judged),
                    "blocked": sorted(room.blocked), "versions": list(versions),
                    "state": {key: state[key] for key in ("judged", "nudges", "consensus")},
                    "mailbox": room.mailbox.snapshot(), "asks_used": dict(room.asks.used),
                    "self_checks": room.self_checks, "check_results": dict(room.check_results),
                    "turn_number": turn_number, "running": [role for role, *_ in running.values()]}
        target = run.path / "chat" / "state.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(target)

    def restore(path: Path) -> None:
        nonlocal turn_number
        data = json.loads((Path(path) / "chat" / "state.json").read_text(encoding="utf-8"))
        if data.get("uid") != request.uid:
            raise ValueError(f"{path} is a run of case {data.get('uid')}, not {request.uid}")
        with room.lock:
            room.messages[:] = data["messages"]
            room.plans[:] = [{**plan, "votes": {role: tuple(vote) for role, vote in plan["votes"].items()}}
                             for plan in data["plans"]]
            room.card = RequirementCard.from_dict(data["card"]) if data.get("card") else None
            room.candidates = data["candidates"]
            room.candidate_versions = data["candidate_versions"]
            room.judged = set(data["judged"])
            room.blocked = set(data.get("blocked", []))
            room.self_checks = data.get("self_checks", 0)
            room.check_results = dict(data.get("check_results", {}))
            room.asks.used.update(data.get("asks_used", {}))
        versions[:] = data.get("versions", [])
        state.update(data.get("state", {}))
        turn_number = data.get("turn_number", 0)
        restored = room.mailbox.restore(data.get("mailbox", {}))
        interrupted = data.get("running", [])
        seq = room.post("system", "resume", f"（程序重启，从第 {len(data['messages'])} 条消息接着进行；"
                        f"恢复排队的事 {restored} 件）", source=Path(path).name)
        for role in interrupted or ([] if restored else list(ROLES)):
            room.mailbox.enqueue(role, "system", "nudge", "程序重启了，你上次的发言没有完成。请看群聊记录，接着推进。",
                                 trigger=seq, dedupe=("resume", role))
        run.write_json("chat/resumed_from.json", {"source": str(path), "messages": len(data["messages"]),
                                                  "restored_items": restored, "interrupted": interrupted})

    def reflect(result_status: str) -> None:
        """C2: each role writes a short reflection; it becomes a draft note, never a rule by itself."""
        names = {"user": "用户", "system": "程序", "judge": "裁判", **ROLE_NAMES}
        thread = [{"seq": item["seq"], "who": names.get(item["author"], item["author"]),
                   "text": _brief(item["text"], 300)} for item in room.messages[-20:]]
        for role in ROLES:
            history, _ = room.sessions.prepare(role)
            task = AgentTask(role=role, request=request, base_version=len(room.plans),
                             materials={"reflect": True, "result": result_status, "thread": thread}, history=history)
            try:
                result = providers[role].invoke(task, NoTools(), cancel=Event())
            except Exception as exc:  # noqa: BLE001 - a reflection is optional
                run.event("reflection_failed", {"role": role, "error": str(exc)})
                continue
            add_usage(usage, result.usage)
            text = (result.proposal.get("output") or {}).get("text") or result.proposal.get("text")
            if result.status != "completed" or not text:
                continue
            run.write_json(f"reflections/{role}.json", {"role": role, "status": "draft", "text": text,
                                                         "result": result_status})
            if room.notebook is not None:
                room.notebook.add(role, text, uid=request.uid, run=run.path.name, kind="reflection",
                                  split=case.split)

    def step(pool: ThreadPoolExecutor) -> bool:
        """One scheduler round; False when the room is done."""
        watchdog()
        if (settings.steer_after is not None and settings.steer_text and state.get("steer_at") is None
                and state["status"] is None and not cancel.is_set()
                and time.monotonic() - started >= settings.steer_after):
            state["steer_at"] = round(time.monotonic() - started, 3)  # the requirement changes mid-run
            state["tokens_at_steer"] = (usage["total_tokens"] or 0) - (usage.get("cached_tokens") or 0)
            room.interject(settings.steer_text)
        if cancel.is_set():
            for _, invocation, _, _ in running.values():
                invocation.stop.set()
            if not running:
                state["stop_reason"] = state["stop_reason"] or "cancelled"
                return False
        busy = {role for role, *_ in running.values()}
        if not cancel.is_set() and state["status"] is None:
            for role in room.mailbox.ready(busy):
                if len(running) >= settings.workers:
                    break
                start_turn(pool, role)
        if running:
            done, _ = wait(list(running), timeout=settings.poll_seconds, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda item: running[item][3]["turn"]):
                end_turn(future, *running.pop(future))
        if cancel.is_set():
            return True
        if state["status"] is not None:  # decided; let running turns stop, then leave
            room.holds.cancel_all()
            for _, invocation, _, _ in running.values():
                invocation.stop.set()
            return bool(running)
        billed = (usage["total_tokens"] or 0) - (usage.get("cached_tokens") or 0)  # cached prompt tokens are near free
        if settings.token_budget and billed >= settings.token_budget:
            state["status"], state["stop_reason"] = "no_consensus", "token_budget"
            return True
        if room.pending_judge is not None and not before_judge(room.pending_judge):
            deliver_summaries()
            wake_holds()
            return True
        if room.pending_judge is not None:
            version, room.pending_judge = room.pending_judge, None
            state["judged"] += 1
            state["consensus"] = True
            report, issues = judge(version)
            if report.get("status") != "ok":
                state["status"], state["stop_reason"] = "error", "evaluator_error"
            elif report["passed"]:
                state["status"], state["stop_reason"] = "passed", "passed"
                room.post("judge", "judge", f"（第 {version} 版判定通过）")
            elif not issues:
                state["status"], state["stop_reason"] = "invalid", "no_visible_problems"
                room.post("judge", "judge", f"（第 {version} 版可见检查都通过，判定结束）")
            elif state["judged"] >= settings.max_submissions:
                state["status"], state["stop_reason"] = "exhausted", "submission_budget_used"
                room.post("judge", "judge", f"（第 {version} 版没通过，判定次数已用完）\n"
                          + render_issues(issues))
            else:
                state["consensus"] = False  # the next version needs a fresh agreement
                seq = room.post("judge", "judge", f"（第 {version} 版没通过，下面是可见问题，请大家商量怎么改）\n"
                                + render_issues(issues), version=version)
                for role in ROLES:
                    room.mailbox.enqueue(role, "judge", "judge",
                                         f"第 {version} 版判定没通过：\n" + render_issues(issues),
                                         trigger=seq, dedupe=("judge", role, version))
            return True
        deliver_summaries()
        wake_holds()
        if running or room.mailbox.pending():
            return True
        if room.holds.live():  # A1: someone holds the ball and is waiting; the room is not quiet
            time.sleep(settings.poll_seconds)
            return True
        if room.asks.open_requests():  # nobody can still answer them: summarise what arrived
            room.asks.expire_all()
            deliver_summaries()
            return True
        if not nudge():
            state["status"], state["stop_reason"] = "no_consensus", "quiet"
        return True

    try:
        provenance = check_environment(config)
        run.write_json("provenance.json", provenance)
        if not provenance.get("ready"):
            raise ValueError("environment is not ready; inspect provenance.json checks")
        run.write_json("planner/input.json", request.to_dict())
        run.write_json("evaluator/case.json", {
            "uid": request.uid, "split": case.split, "source": str(case.source),
            "hard_logic_py": list(case.constraints), "visibility": "evaluation_only"})
        guide_tools = guide_tools or ToolService(config.upstream_root, role="guide", timeout=config.timeout_seconds)
        driver_tools = driver_tools or ToolService(config.upstream_root,
                                                   role="driver_strict" if settings.strict_roles else "driver",
                                                   timeout=config.timeout_seconds)
        room.route_tools = driver_tools  # fill_routes calls goto with the driver's own inventory
        if settings.strict_roles:  # the driver writes order and times; routes come only from fill_routes
            driver_tools = HiddenTools(driver_tools, {"goto"})

        if settings.evidence:  # C1: earlier development runs, never this case, never the evaluation split
            room.evidence = EvidenceStore()
            room.evidence.index_runs(config.runs_dir, exclude_uids={request.uid}, skip={run.path.name})
            run.write_json("chat/evidence.json", room.evidence.stats())
        if settings.notebook or settings.reflect:
            room.notebook = Notebook(config.runs_dir / "notebooks")
        if settings.lessons:  # C3: cues from a frozen, approved, leak-checked lessons file
            store = lesson_store.load(Path(settings.lessons))
            lesson_store.check_no_leak(store, [{"uid": request.uid}])
            room.cues = Cues(store)
        if settings.callback_port is not None:  # E1: the chat tools over HTTP for out-of-process roles
            callback_server = CallbackServer(room.hub, port=settings.callback_port).start()
            run.write_json("chat/callbacks.json", {"url": callback_server.url})

        if resume:
            restore(Path(resume))
        else:
            seq = room.post("user", "request", request.nature_language)
            if settings.opening == "execute":  # A7: one starts, the others are called in by @
                room.mailbox.enqueue("steward", "user", "opening",
                                     "用户提出了新需求。请先写需求卡，然后行首 @ 下一个该接手的人。", trigger=seq)
            else:
                kickoff = STRICT_OPENING if settings.strict_roles else {}
                for role in ROLES:  # Cat Café ideate: the user @-ing several cats starts them all at once
                    room.mailbox.enqueue(role, "user", "opening",
                                         kickoff.get(role, "用户提出了新需求。请从你的职责出发先发表看法、开始工作。"),
                                         trigger=seq)

        with ThreadPoolExecutor(max_workers=settings.workers, thread_name_prefix="travel-chat") as pool:
            while True:
                try:
                    alive = step(pool)
                    write_state()
                    if not alive:
                        break
                except KeyboardInterrupt:  # first Ctrl+C: stop every turn at its next check, keep the record
                    cancel.set()
                    state["stop_reason"] = "interrupted"
        room.mailbox.close()
        room.holds.cancel_all()
        if callback_server is not None:
            callback_server.stop()
        if settings.reflect and state["status"] is not None and state["stop_reason"] != "cancelled":
            reflect(state["status"])
        if room.cues is not None:
            final_issues = None
            if versions:
                number = versions[-1]["version"]
                issues_path = run.path / f"issues/v{number:03d}.json"
                if issues_path.is_file():
                    final_issues = [item.get("text", "") for item in json.loads(issues_path.read_text("utf-8"))]
            state["cue_outcome"] = room.cues.outcome(final_issues)
            if case.split not in EXCLUDED_SPLITS:
                RecallLog(config.runs_dir / "lessons_recall.json").record(run.path.name, state["cue_outcome"])

        status = state["status"]
        if state["stop_reason"] == "cancelled" or status is None:
            state["stop_reason"] = state["stop_reason"] or "cancelled"
            if versions:
                return finish_report("cancelled", False)
            return outcome("cancelled", error="cancelled")
        if status == "error":
            run.write_json("report.json", state["report"])
            report = state["report"] or {}
            return outcome("error", error=f"validation {report.get('status')}: {report.get('error')}")
        if status == "no_consensus":
            state["consensus"] = False
            latest = room.latest()
            if latest is None:
                error = "the group never proposed a plan"
                if state.get("last_turn_error"):  # e.g. the gateway was unreachable: say so instead of hiding it
                    error += f" (last turn error: {state['last_turn_error']})"
                run.write_text("report.md", render_no_plan(request.nature_language, "no_plan", error, usage))
                return outcome("failed", error=error)
            report, _ = judge(latest["version"], final=True)  # recorded, but not counted as a pass
            state["no_consensus_plan_passed"] = bool(report.get("passed"))
            return finish_report("exhausted", False)
        return finish_report(status, status == "passed")
    except KeyboardInterrupt:
        cancel.set()
        state["stop_reason"] = "interrupted"
        return outcome("cancelled", error="interrupted")
    except Exception as exc:
        run.event("error", {"type": type(exc).__name__, "message": str(exc)})
        return outcome("error", error=str(exc))
    finally:
        if callback_server is not None and callback_server.thread.is_alive():
            callback_server.stop()
