"""Stage 7.4: a context budget for one role's tool loop (Cat Café lesson 08, Session Chain).

The problem, measured in our own runs: the tool loop re-sends the whole history on
every model round, so in the first real run 10.7 of 11.9 万 tokens were prompt that
had already been sent before. Cat Café met the same wall when a cat's context filled
up and chose among three strategies (lesson 08, F33 "Session Strategy"):

  compress   keep the session, shrink old content       (CLI auto-compaction)
  handoff    seal the session, start a fresh one with a  (Session Chain: seal ->
             bootstrap packet; old sessions stay          transcript -> session_search
             searchable instead of being summarised away  -> bootstrap)
  hybrid     compress up to N times, then hand off

This module is that design at the size of one tool loop:

  ContextManager.transcript   every message, append-only; what messages.json saves,
                              and what candidate grounding reads (nothing is lost)
  ContextManager.window       what is actually sent to the model next
  health()                    estimated fill of the window against `budget_tokens`
                              (warn at 85%, act at 90%, as in Cat Café)
  fold()                      compress: old tool results become one-line stubs that
                              keep status / query_id / counts
  seal()                      handoff: the window restarts as system prompt + the
                              original task + a bootstrap packet built by code (who you
                              are, which generation, what was already queried, the last
                              draft and its problems, and the rule "don't guess, search")
  search()                    the session_search tool: find old tool results by text or
                              query_id in the whole transcript, returned as full rows

Everything is deterministic code: no extra model call writes the summary, so the
packet cannot invent a fact that was never in a tool result.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

STRATEGIES = ("none", "compress", "handoff", "hybrid")

SEARCH_TOOL = {
    "name": "session_search",
    "description": ("在本次任务之前查过的全部工具结果里按文字或 query_id 搜索（包括已经封存、折叠的部分），"
                    "返回匹配的原始记录。不确定之前查到过什么时先搜，不要凭记忆猜。"),
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "要找的文字，例如地点名、车次号或 query_id"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10, "description": "最多返回几条，默认 5"},
    }, "required": ["query"]},
    "paging": False,
}


@dataclass(frozen=True)
class ContextPolicy:
    strategy: str = "none"
    budget_tokens: int = 24000     # what one model call may carry before we act
    warn_ratio: float = 0.85
    seal_ratio: float = 0.90
    keep_recent_tools: int = 4     # newest tool results always stay in full
    max_compressions: int = 1      # hybrid: compress this many times, then hand off
    max_sessions: int = 3          # handoff: at most this many sessions in one invocation
    chars_per_token: float = 2.0   # rough: Chinese ~1 char/token, JSON ~3-4 chars/token

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"context strategy must be one of {STRATEGIES}")
        if self.budget_tokens <= 0 or not 0 < self.warn_ratio <= self.seal_ratio <= 1:
            raise ValueError("need budget_tokens > 0 and 0 < warn_ratio <= seal_ratio <= 1")

    @property
    def active(self) -> bool:
        return self.strategy != "none"


def _size(messages: list[dict[str, Any]]) -> int:
    return len(json.dumps(messages, ensure_ascii=False))


def _parse(text: Any) -> Any:
    try:
        return json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return None


class ContextManager:
    def __init__(self, policy: ContextPolicy, opening: list[dict[str, Any]]):
        if len(opening) < 2:
            raise ValueError("opening must hold the system prompt and the task")
        self.policy = policy
        self.opening = [dict(message) for message in opening[:2]]
        self.transcript: list[dict[str, Any]] = list(opening)
        self.window: list[dict[str, Any]] = list(opening)
        self.session = 1
        self.sealed: list[dict[str, Any]] = []
        self.session_start = len(self.transcript)  # transcript index where this session's work begins
        self.folded = 0
        self.compressions = 0
        self.searches = 0
        self._folded_ids: set[Any] = set()

    # -- bookkeeping -----------------------------------------------------------
    def add(self, message: dict[str, Any]) -> None:
        self.transcript.append(message)
        self.window.append(message)

    def tokens(self) -> int:
        return math.ceil(_size(self.window) / self.policy.chars_per_token)

    def health(self) -> dict[str, Any]:
        used = self.tokens()
        ratio = used / self.policy.budget_tokens
        level = "seal" if ratio >= self.policy.seal_ratio else "warn" if ratio >= self.policy.warn_ratio else "ok"
        return {"session": self.session, "tokens": used, "budget": self.policy.budget_tokens,
                "fill": round(ratio, 3), "level": level}

    def usage(self) -> dict[str, Any]:
        return {"sessions": self.session, "folded_results": self.folded, "compressions": self.compressions,
                "session_searches": self.searches}

    # -- the decision, once before every model call -----------------------------
    def before_call(self) -> dict[str, Any] | None:
        """Act when the window is over the seal line; return what was done (None = nothing)."""
        if not self.policy.active or self.health()["level"] != "seal":
            return None
        before = self.health()
        strategy, action = self.policy.strategy, None
        if strategy == "compress" or (strategy == "hybrid" and self.compressions < self.policy.max_compressions):
            if self.fold():
                action = "compress"
        if (strategy == "handoff" or (strategy == "hybrid" and action is None) or
                (strategy == "hybrid" and self.health()["level"] == "seal")):
            if self.session < self.policy.max_sessions:
                self.seal()
                action = "handoff" if action is None else "compress+handoff"
        if action is None:
            return None
        return {"action": action, "before": before, "after": self.health()}

    # -- compress ----------------------------------------------------------------
    def fold(self) -> int:
        """Replace all but the newest tool results in the window with short stubs."""
        tool_positions = [index for index, message in enumerate(self.window) if message.get("role") == "tool"]
        old = tool_positions[:-self.policy.keep_recent_tools] if self.policy.keep_recent_tools else tool_positions
        count = 0
        for index in old:
            message = self.window[index]
            if message.get("tool_call_id") in self._folded_ids:
                continue
            # a new dict: the transcript keeps the original message untouched
            self.window[index] = {"role": "tool", "tool_call_id": message.get("tool_call_id"),
                                  "content": stub(message.get("content"))}
            self._folded_ids.add(message.get("tool_call_id"))
            count += 1
        if count:
            self.folded += count
            self.compressions += 1
        return count

    # -- handoff -----------------------------------------------------------------
    def seal(self) -> None:
        work = self.transcript[self.session_start:]
        self.sealed.append({"session": self.session, "messages": len(work), "tokens": self.tokens()})
        self.session += 1
        packet = {"role": "user", "content": bootstrap_packet(self.session, work)}
        self.transcript.append(packet)
        self.window = [*self.opening, packet]
        self.session_start = len(self.transcript)

    # -- session_search ------------------------------------------------------------
    def search(self, query: Any, limit: Any = 5) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            return {"status": "invalid_input", "error": "query 不能为空"}
        limit = limit if type(limit) is int and 1 <= limit <= 10 else 5
        self.searches += 1
        query = query.strip()
        names = tool_names(self.transcript)
        matches: list[dict[str, Any]] = []
        for message in self.transcript:
            if message.get("role") != "tool":
                continue
            content = message.get("content") or ""
            if query not in content:
                continue
            parsed = _parse(content)
            base = {"tool": names.get(message.get("tool_call_id"), "?")}
            if isinstance(parsed, dict):
                base["query_id"] = parsed.get("query_id")
                rows = parsed.get("data")
                if isinstance(rows, list):
                    hits = [row for row in rows if query in json.dumps(row, ensure_ascii=False)] or (
                        rows if query == parsed.get("query_id") else [])
                    for row in hits:
                        matches.append({**base, "row": row})
                    continue
                if query == parsed.get("query_id") or parsed.get("transports"):
                    matches.append({**base, "result": {key: parsed[key] for key in parsed if key != "data"}})
                    continue
            at = content.find(query)
            matches.append({**base, "snippet": content[max(0, at - 300): at + 300]})
        if not matches:
            return {"status": "empty", "matches": [], "note": "之前的工具结果里没有这段文字；需要的话重新查询"}
        return {"status": "ok", "matches": matches[:limit], "total_count": len(matches)}


def stub(content: Any) -> str:
    parsed = _parse(content)
    kept: dict[str, Any] = {"folded": True}
    if isinstance(parsed, dict):
        for key in ("status", "query_id", "total_count", "returned_count", "total_cost", "passed"):
            if key in parsed:
                kept[key] = parsed[key]
        rows = parsed.get("data")
        if isinstance(rows, list):
            names = [row.get("name") for row in rows if isinstance(row, dict) and row.get("name")]
            if names:
                kept["names"] = names[:10]
    kept["note"] = "旧结果已折叠；需要完整内容用 session_search 按 query_id 或名称找回"
    return json.dumps(kept, ensure_ascii=False)


def tool_names(messages: list[dict[str, Any]]) -> dict[str, str]:
    """tool_call_id -> tool name, from the assistant messages that requested them."""
    names: dict[str, str] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            if isinstance(call, dict):
                names[call.get("id")] = (call.get("function") or {}).get("name", "?")
    return names


def _brief(arguments: Any, limit: int = 160) -> str:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "…"


def bootstrap_packet(session: int, work: list[dict[str, Any]]) -> str:
    """What a fresh session needs to carry on, built only from what is in the transcript."""
    results = {message.get("tool_call_id"): _parse(message.get("content")) or {}
               for message in work if message.get("role") == "tool"}
    calls, last_text, last_plan = [], None, None
    for message in work:
        if message.get("role") != "assistant":
            continue
        if isinstance(message.get("content"), str) and message["content"].strip():
            last_text = message["content"].strip()
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            result = results.get(call.get("id"), {})
            if function.get("name") == "check_plan":
                last_plan = (function.get("arguments"), result)
            line = f"- {function.get('name')}({_brief(function.get('arguments'))}) → {result.get('status', '?')}"
            if result.get("query_id"):
                line += f"，query_id={result['query_id']}，共 {result.get('total_count', '?')} 条"
            if result.get("error"):
                line += f"，错误：{_brief(result['error'], 120)}"
            calls.append(line)
    lines = [f"【会话交接】这是本任务的第 {session} 段会话；前 {session - 1} 段因上下文过长已封存，内容没有丢，"
             "可以用 session_search 按名称或 query_id 找回原始结果。",
             "", "上一段会话做过的工具调用（按顺序）：", *(calls or ["- （没有）"])]
    if last_plan is not None:
        arguments, result = last_plan
        lines += ["", "上一段最后一次 check_plan 自查的行程草稿：", "```json", _brief(arguments, 12000), "```",
                  "自查结果：" + _brief({key: result.get(key) for key in ("passed", "problems")}, 2000)]
    if last_text:
        lines += ["", "上一段最后的说明：", _brief(last_text, 1500)]
    lines += ["", "规则：不确定之前查到了什么、为什么这样安排时，先用 session_search 搜，再决定是否重新查询；不要猜。"
              "按原任务要求继续完成，最终只输出要求的 json 代码块。"]
    return "\n".join(lines)
