"""Bridge between the role-scoped ToolService and an OpenAI-compatible model.

Step 1.3: describe the allowed inventory tools to the model, and split the model's
arguments back into (official tool arguments, paging options) before execution.
Step 1.5: `ChatProvider`, the bounded tool loop (model -> tools -> model ... -> final text).
"""

from __future__ import annotations

import contextvars
import threading

import copy
import json
from dataclasses import dataclass
from threading import Event
from typing import Any, Callable

from .live import emit
from . import llm
from .context import SEARCH_TOOL, ContextManager, ContextPolicy
from .contracts import AgentResult, AgentTask
from .transport import goto_to_transports, transports_cost

# Paging options are ours, not the official tool's. They are appended to every
# tabular tool so the model can page and narrow results without a stateful next_page.
DEFAULT_LIMIT = 10
MAX_LIMIT = 30
PAGING_PROPERTIES: dict[str, dict[str, Any]] = {
    "offset": {
        "type": "integer", "minimum": 0,
        "description": "分页起点，从 0 开始；看下一页时传上次的 offset+limit",
    },
    "limit": {
        "type": "integer", "minimum": 1, "maximum": MAX_LIMIT,
        "description": f"本页最多返回几条，默认 {DEFAULT_LIMIT}，最多 {MAX_LIMIT}",
    },
    "filters": {
        "type": "array",
        "description": "附加筛选条件，全部满足才保留",
        "items": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "description": "列名，例如 price"},
                "op": {"type": "string", "enum": ["eq", "ne", "le", "lt", "ge", "gt", "contains"]},
                "value": {"description": "比较值"},
            },
            "required": ["field", "op", "value"],
        },
    },
    "sort_by": {"type": "string", "description": "按哪一列升序排序，例如 price"},
}
PAGING_KEYS = frozenset(PAGING_PROPERTIES)

# Tools whose result is a single value or route rather than a table; paging does not apply.
NON_TABULAR_TOOLS = frozenset({
    "goto", "poi_lat_lon_search", "attractions_id_is_open", "restaurants_id_is_open",
    "attractions_keys", "restaurants_keys", "accommodations_keys",
    "attractions_types", "restaurants_cuisine",
})


def to_openai_tool(mcp_tool: dict[str, Any]) -> dict[str, Any]:
    """Convert one catalog entry ({name, description, inputSchema}) into an OpenAI tool."""
    name = mcp_tool.get("name")
    schema = mcp_tool.get("inputSchema")
    if not name or not isinstance(schema, dict):
        raise ValueError(f"catalog entry is missing name or inputSchema: {mcp_tool!r}")
    parameters = copy.deepcopy(schema)
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    if name not in NON_TABULAR_TOOLS and mcp_tool.get("paging", True):
        clash = PAGING_KEYS & set(parameters["properties"])
        if clash:
            raise ValueError(f"{name} already defines {sorted(clash)}; paging names would collide")
        parameters["properties"].update(copy.deepcopy(PAGING_PROPERTIES))
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": mcp_tool.get("description") or name,
            "parameters": parameters,
        },
    }


def tool_schemas(service: Any) -> list[dict[str, Any]]:
    """All tools this role may call, in OpenAI `tools` format. `service` is a ToolService."""
    catalog = service.catalog()
    if catalog.get("status") != "ok":
        raise RuntimeError(f"tool catalog unavailable: {catalog.get('error', catalog.get('status'))}")
    return [to_openai_tool(tool) for tool in catalog["tools"]]


def split_arguments(name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate official tool arguments from our paging options, with defaults applied.

    Returns (tool_arguments, paging) where paging is ready for ToolService.call(**paging).
    """
    tool_arguments = {key: value for key, value in arguments.items() if key not in PAGING_KEYS}
    if name in NON_TABULAR_TOOLS:
        return tool_arguments, {}
    limit = arguments.get("limit", DEFAULT_LIMIT)
    if type(limit) is int:
        limit = max(1, min(limit, MAX_LIMIT))
    paging = {
        "offset": arguments.get("offset", 0),
        "limit": limit,
        "filters": arguments.get("filters") or None,
        "sort_by": arguments.get("sort_by"),
    }
    return tool_arguments, paging


# ---------------------------------------------------------------------------
# Step 1.5: the tool loop
# ---------------------------------------------------------------------------

ERROR_STATUSES = frozenset({"invalid_input", "not_found", "forbidden", "error", "timeout", "cancelled"})
KEPT_RESULT_KEYS = ("status", "query_id", "total_count", "returned_count", "offset", "has_more",
                    "missing_price_count", "data", "transports", "total_cost", "error",
                    # stage 6 collaboration tools (collab.py): check_plan and ask
                    "passed", "problems", "answer", "added", "dropped", "repeated", "note", "remaining",
                    # stage 7: session_search, load_skill, ask_team
                    "matches", "skill", "text", "answers", "missing", "late", "request",
                    # stage 8 group chat tools (callbacks.py)
                    "request_id", "version", "decision", "corrected", "refused",
                    # stage 8 freshness gate (a held call)
                    "reason", "unseen", "omitted", "previews",
                    # stage 9: hold_ball, read_messages / search_thread, lessons and evidence
                    "hold_id", "wait_for", "messages", "lesson", "cues", "deadline_seconds")


@dataclass(frozen=True)
class LoopLimits:
    max_model_calls: int = 12     # rounds of "ask the model"
    max_tool_calls: int = 40      # tool executions across the whole task
    max_retries_same_error: int = 2  # same (tool, error) may repeat this many times after the first
    max_result_chars: int = 6000  # one tool result as seen by the model


def default_render_task(task: AgentTask) -> str:
    """Generic user message; the stage-1 planner uses planner.render_planner_task instead."""
    request = task.request
    lines = [
        f"出行需求：{request.nature_language}",
        f"出发城市：{request.start_city}；目的城市：{request.target_city}；"
        f"天数：{request.days}；人数：{request.people_number}",
    ]
    if task.materials:
        lines.append("工作材料：" + json.dumps(task.materials, ensure_ascii=False))
    return "\n".join(lines)


def compact_result(result: dict[str, Any], max_chars: int) -> str:
    """Tool result as text for the model: keep useful keys, drop rows until it fits."""
    kept = {key: result[key] for key in KEPT_RESULT_KEYS if key in result}
    text = json.dumps(kept, ensure_ascii=False)
    rows = kept.get("data")
    if len(text) > max_chars and isinstance(rows, list):
        rows = list(rows)
        while rows and len(text) > max_chars:
            rows.pop()
            kept["data"] = rows
            kept["truncated"] = f"只显示前 {len(rows)} 条；请用 limit、offset 或 filters 缩小范围"
            text = json.dumps(kept, ensure_ascii=False)
    if len(text) > max_chars:
        text = text[:max_chars] + " …（结果过长已截断，请缩小查询范围）"
    return text


class ModelCallStopped(Exception):
    """The turn was stopped (stop button, cancel, a decided room) while a model call was in flight."""


def interruptible(call: Callable[[], Any], cancel: Event, poll: float = 0.2) -> Any:
    """Run a blocking gateway call in a helper thread and give up waiting the moment `cancel` is set, so a
    stop takes effect in under a second instead of after the call (up to minutes with retries). The
    abandoned request finishes in the background and its answer is dropped."""
    if cancel.is_set():
        raise ModelCallStopped()
    box: dict[str, Any] = {}
    done = Event()

    def target() -> None:
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = exc
        finally:
            done.set()

    context = contextvars.copy_context()  # keep the live observer: fallback notices still reach the page
    threading.Thread(target=context.run, args=(target,), name="travel-model-call", daemon=True).start()
    while not done.wait(poll):
        if cancel.is_set():
            raise ModelCallStopped()
    if "error" in box:
        raise box["error"]
    return box["value"]


class ChatProvider:
    """One role's bounded tool loop over an OpenAI-compatible model (contracts.Provider)."""

    def __init__(
        self,
        model: str,
        *,
        system_prompt: str,
        chat: Callable[..., dict[str, Any]] = llm.chat,
        render_task: Callable[[AgentTask], str] = default_render_task,
        parse_output: Callable[[str], dict[str, Any]] | None = None,
        limits: LoopLimits = LoopLimits(),
        context: ContextPolicy | None = None,
        stream: bool = False,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.chat = chat
        self.render_task = render_task
        self.parse_output = parse_output  # e.g. extract.extract_plan; None keeps the raw text only
        self.limits = limits
        # Stage 7.4: a context budget (compress / handoff / hybrid); None keeps the full history.
        self.context = context if context is not None and context.active else None
        # Stage 7.3: `chat` is a streaming function that accepts cancel= and on_delta=.
        self.stream = stream

    def invoke(self, task: AgentTask, tools: Any, *, cancel: Event | None = None) -> AgentResult:
        run = _Loop(self, task, tools, cancel or Event())
        return run.execute()


class _Loop:
    """State of one invocation; kept separate so ChatProvider stays reusable."""

    def __init__(self, provider: ChatProvider, task: AgentTask, tools: Any, cancel: Event):
        self.p = provider
        self.task = task
        self.tools = tools
        self.cancel = cancel
        # Stage 9 (Cat Café session continuity): a chat role may carry its earlier turns;
        # they sit between the system prompt and the new turn's message. The system prompt
        # (the L0 rules) is always first and is never folded or sealed away.
        carried = list(getattr(task, "history", None) or [])
        self.carried = len(carried)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": provider.system_prompt},
            *carried,
            {"role": "user", "content": provider.render_task(task)},
        ]
        for message in (self.messages[0], *self.messages[1 + self.carried:]):
            emit("message", role=task.role, message=message)
        # self.messages is the full transcript (saved, used for grounding); with a context
        # policy the model is sent ctx.window instead, which may be folded or restarted.
        self.ctx = ContextManager(provider.context, self.messages) if provider.context else None
        if self.ctx is not None:
            self.messages = self.ctx.transcript
        self.trace: list[dict[str, Any]] = []
        self.error_counts: dict[tuple[str, str], int] = {}
        self.usage = {"model_calls": 0, "tool_calls": 0,
                      "prompt_tokens": None, "completion_tokens": None, "total_tokens": None, "cached_tokens": None}

    def add_message(self, message: dict[str, Any]) -> None:
        if self.ctx is not None:
            self.ctx.add(message)  # appends to the transcript (= self.messages) and the window
        else:
            self.messages.append(message)
        emit("message", role=self.task.role, message=message)

    @property
    def window(self) -> list[dict[str, Any]]:
        return self.ctx.window if self.ctx is not None else self.messages

    def call_model(self, schemas: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.p.stream:
            return interruptible(lambda: self.p.chat(self.p.model, self.window, schemas or None), self.cancel)
        role = self.task.role
        return self.p.chat(self.p.model, self.window, schemas or None, cancel=self.cancel,
                           on_delta=lambda text: emit("delta", role=role, text=text))

    # -- outcome helpers -------------------------------------------------------
    def finish(self, status: str, *, text: str | None = None, error: str | None = None,
               output: dict[str, Any] | None = None) -> AgentResult:
        proposal = {"text": text, "output": output, "error": error, "trace": self.trace, "messages": self.messages,
                    "carried": self.carried}
        if self.ctx is not None:
            self.usage.update(self.ctx.usage())
            proposal["sessions"] = self.ctx.sealed
        emit("loop_finished", role=self.task.role, status=status, text=text, error=error)
        return AgentResult(role=self.task.role, base_version=self.task.base_version,
                           proposal=proposal, status=status, usage=dict(self.usage))

    def add_usage(self, usage: dict[str, Any] | None) -> None:
        if not isinstance(usage, dict):
            return
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int):
                self.usage[key] = (self.usage[key] or 0) + value
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else usage.get("prompt_cache_hit_tokens")
        if isinstance(cached, int):  # prompt tokens the gateway served from its cache (billed far cheaper)
            self.usage["cached_tokens"] = (self.usage["cached_tokens"] or 0) + cached

    # -- main loop -------------------------------------------------------------
    def execute(self) -> AgentResult:
        limits = self.p.limits
        try:
            schemas = tool_schemas(self.tools)
        except RuntimeError as exc:
            return self.finish("failed", error=str(exc))
        if self.ctx is not None:
            schemas.append(to_openai_tool(SEARCH_TOOL))
        allowed = {schema["function"]["name"] for schema in schemas}

        while True:
            if self.cancel.is_set():
                return self.finish("cancelled", error="cancelled before model call")
            if self.usage["model_calls"] >= limits.max_model_calls:
                return self.finish("budget_exhausted", error=f"reached {limits.max_model_calls} model calls")
            if self.ctx is not None:
                acted = self.ctx.before_call()
                if acted is not None:
                    self.trace.append({"round": self.usage["model_calls"], "tool": "<context>",
                                       "arguments": None, "status": acted["action"], "error": None,
                                       "before": acted["before"], "after": acted["after"]})
                    emit("context", role=self.task.role, **acted)
            try:
                body = self.call_model(schemas)
                self.usage["model_calls"] += 1
                reply = llm.parse_reply(body)
            except ModelCallStopped:
                return self.finish("cancelled", error="stopped during a model call")
            except llm.LLMError as exc:
                return self.finish("failed", error=f"model call failed: {exc}")
            self.add_usage(reply.usage)
            served = body.get("x_travel_served_model") if isinstance(body, dict) else None
            if served and served != self.p.model:  # stage 7.8: a fallback model answered this round
                self.usage["fallback_calls"] = self.usage.get("fallback_calls", 0) + 1
                self.trace.append({"round": self.usage["model_calls"], "tool": "<fallback>", "arguments": None,
                                   "status": "served_by", "error": served})

            if not reply.wants_tools:
                if self.p.parse_output is None:
                    return self.finish("completed", text=reply.text)
                try:
                    output = self.p.parse_output(reply.text)
                except ValueError as exc:
                    # Same self-healing rule as tools: tell the model what is wrong, bounded retries.
                    key = ("<final_answer>", str(exc))
                    self.error_counts[key] = self.error_counts.get(key, 0) + 1
                    self.trace.append({"round": self.usage["model_calls"], "tool": "<final_answer>",
                                       "arguments": None, "status": "invalid_input", "error": str(exc)})
                    if self.error_counts[key] > limits.max_retries_same_error:
                        return self.finish("failed", text=reply.text, error=f"unusable final answer: {exc}")
                    self.add_message({**reply.message, "role": "assistant"})
                    self.add_message({"role": "user", "content": (
                        f"你的最终回答无法使用：{exc}。请只输出一个 ```json 代码块，"
                        "里面是完整的结果对象，不要附加其他文字。")})
                    continue
                return self.finish("completed", text=reply.text, output=output)

            self.add_message({**reply.message, "role": "assistant"})
            for call in reply.tool_calls:
                if self.cancel.is_set():
                    return self.finish("cancelled", error="cancelled during tool calls")
                if self.usage["tool_calls"] >= limits.max_tool_calls:
                    return self.finish("budget_exhausted", error=f"reached {limits.max_tool_calls} tool calls")
                self.usage["tool_calls"] += 1
                result = self.run_tool(call, allowed)
                self.add_message({"role": "tool", "tool_call_id": call.id,
                                      "content": compact_result(result, limits.max_result_chars)})
                self.trace.append({"round": self.usage["model_calls"], "tool": call.name,
                                   "arguments": call.arguments if call.error is None else call.raw_arguments,
                                   "status": result.get("status"), "error": result.get("error"),
                                   "query_id": result.get("query_id")})
                if result.get("status") in ERROR_STATUSES:
                    key = (call.name, str(result.get("error")))
                    self.error_counts[key] = self.error_counts.get(key, 0) + 1
                    if self.error_counts[key] > limits.max_retries_same_error:
                        return self.finish("failed", error=(
                            f"same tool error repeated {self.error_counts[key]} times: "
                            f"{call.name}: {result.get('error')}"))
            # Stage 9 (Cat Café steer / mid-turn injection): news that arrived while this role
            # was working is shown before its next model round instead of after the turn.
            interrupts = getattr(self.tools, "interrupts", None)
            notes = interrupts() if callable(interrupts) else None
            if notes:
                self.add_message({"role": "user", "content": notes})
                self.trace.append({"round": self.usage["model_calls"], "tool": "<interrupt>", "arguments": None,
                                   "status": "injected", "error": None})

    def run_tool(self, call: llm.ToolCall, allowed: set[str]) -> dict[str, Any]:
        """Execute one call; every problem becomes a result the model can read."""
        if call.error:
            return {"status": "invalid_input", "error": f"工具参数有误：{call.error}"}
        if call.name not in allowed:
            return {"status": "forbidden", "error": f"当前角色不能使用工具 {call.name}"}
        if call.name == "session_search" and self.ctx is not None:
            return self.ctx.search(call.arguments.get("query"), call.arguments.get("limit", 5))
        tool_args, paging = split_arguments(call.name, call.arguments)
        result = self.tools.call(call.name, tool_args, **paging)
        if call.name == "goto" and result.get("status") == "ok":
            try:
                transports = goto_to_transports(result.get("data"), self.task.request.people_number)
            except ValueError as exc:
                return {"status": "not_found", "error": str(exc)}
            result = {"status": "ok", "transports": transports, "total_cost": transports_cost(transports)}
        return result
