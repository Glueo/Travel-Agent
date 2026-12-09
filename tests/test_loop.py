"""Tool loop (step 1.5) with a scripted fake model and fake tools; no network, no data."""

import json
from threading import Event

import pytest

from travel_agent.contracts import AgentTask
from travel_agent.data import PlannerInput
from travel_agent.llm import LLMError
from travel_agent.provider import ChatProvider, LoopLimits, compact_result

REQUEST = PlannerInput(uid="u1", nature_language="上海去杭州玩一天", start_city="上海",
                       target_city="杭州", days=1, people_number=5)
TASK = AgentTask(role="planner", request=REQUEST, base_version=0)
CATALOG = {"status": "ok", "tools": [
    {"name": "attractions_select", "description": "查景点",
     "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}},
    {"name": "goto", "description": "城内路线",
     "inputSchema": {"type": "object", "properties": {"city": {"type": "string"}}}},
]}


def text(content, usage=None):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def tools_call(*calls):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{i}", "type": "function",
         "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}}
        for i, (name, args) in enumerate(calls)]}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}}


class ScriptedChat:
    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.seen = []

    def __call__(self, model, messages, tools):
        self.seen.append({"model": model, "messages": [dict(m) for m in messages], "tools": tools})
        body = self.bodies.pop(0)
        if isinstance(body, Exception):
            raise body
        return body


class FakeTools:
    def __init__(self, results=None, catalog=CATALOG):
        self.results = results or {}
        self.calls = []
        self._catalog = catalog

    def catalog(self):
        return self._catalog

    def call(self, name, arguments, **paging):
        self.calls.append((name, arguments, paging))
        result = self.results.get(name, {"status": "ok", "data": [{"name": "西湖风景名胜区"}], "total_count": 1})
        return result(arguments) if callable(result) else result


def provider(chat, **limits):
    return ChatProvider("fake-model", system_prompt="你是规划师", chat=chat, limits=LoopLimits(**limits))


def test_direct_answer_completes_without_tools():
    chat = ScriptedChat(text("行程如下"))
    result = provider(chat).invoke(TASK, FakeTools())
    assert result.status == "completed"
    assert result.proposal["text"] == "行程如下"
    assert result.usage["model_calls"] == 1 and result.usage["tool_calls"] == 0
    assert chat.seen[0]["messages"][0] == {"role": "system", "content": "你是规划师"}
    assert "上海去杭州玩一天" in chat.seen[0]["messages"][1]["content"]
    assert {t["function"]["name"] for t in chat.seen[0]["tools"]} == {"attractions_select", "goto"}


def test_two_tool_rounds_then_answer():
    chat = ScriptedChat(
        tools_call(("attractions_select", {"city": "杭州", "limit": 5})),
        tools_call(("attractions_select", {"city": "杭州", "offset": 5})),
        text("最终行程"),
    )
    tools = FakeTools()
    result = provider(chat).invoke(TASK, tools)
    assert result.status == "completed" and result.proposal["text"] == "最终行程"
    # paging was split off the official arguments
    assert tools.calls[0] == ("attractions_select", {"city": "杭州"},
                              {"offset": 0, "limit": 5, "filters": None, "sort_by": None})
    assert tools.calls[1][2]["offset"] == 5
    # the model saw its own request and the tool result before answering
    last = chat.seen[2]["messages"]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert last[3]["tool_call_id"] == "c0" and "西湖风景名胜区" in last[3]["content"]
    assert result.usage == {"model_calls": 3, "tool_calls": 2,
                            "prompt_tokens": 50, "completion_tokens": 21, "total_tokens": 71, "cached_tokens": None}
    assert [step["tool"] for step in result.proposal["trace"]] == ["attractions_select"] * 2


def test_several_calls_in_one_round_run_in_order():
    chat = ScriptedChat(tools_call(("attractions_select", {"city": "杭州"}), ("goto", {"city": "杭州"})), text("ok"))
    tools = FakeTools({"goto": {"status": "ok", "data": []}})
    provider(chat).invoke(TASK, tools)
    assert [name for name, _, _ in tools.calls] == ["attractions_select", "goto"]


def test_goto_result_is_converted_to_plan_transports():
    route = [{"start": "A", "end": "A-地铁站", "mode": "walk", "start_time": "09:00", "end_time": "09:05", "cost": 0, "distance": 0.4},
             {"start": "A-地铁站", "end": "B-地铁站", "mode": "metro", "start_time": "09:05", "end_time": "09:20", "cost": 3, "distance": 7},
             {"start": "B-地铁站", "end": "B", "mode": "walk", "start_time": "09:20", "end_time": "09:25", "cost": 0, "distance": 0.3}]
    chat = ScriptedChat(tools_call(("goto", {"city": "杭州"})), text("ok"))
    provider(chat).invoke(TASK, FakeTools({"goto": {"status": "ok", "data": route}}))
    seen = json.loads(chat.seen[1]["messages"][-1]["content"])
    metro = seen["transports"][1]
    assert (metro["tickets"], metro["cost"]) == (5, 15)  # 5 people
    assert seen["total_cost"] == 15
    assert "data" not in seen


def test_tool_error_is_fed_back_and_model_recovers():
    chat = ScriptedChat(
        tools_call(("attractions_select", '{"city": "杭州"')),   # broken JSON
        tools_call(("attractions_select", {"city": "杭州"})),
        text("修好了"),
    )
    tools = FakeTools()
    result = provider(chat).invoke(TASK, tools)
    assert result.status == "completed"
    feedback = json.loads(chat.seen[1]["messages"][-1]["content"])
    assert feedback["status"] == "invalid_input" and "工具参数有误" in feedback["error"]
    assert len(tools.calls) == 1  # the broken call never reached the tool service


def test_same_error_three_times_fails():
    broken = tools_call(("attractions_select", {"city": "火星"}))
    chat = ScriptedChat(broken, broken, broken, text("不会走到这里"))
    tools = FakeTools({"attractions_select": {"status": "not_found", "error": "city not found"}})
    result = provider(chat).invoke(TASK, tools)
    assert result.status == "failed"
    assert "repeated 3 times" in result.proposal["error"]
    assert result.usage["model_calls"] == 3


def test_different_errors_are_counted_separately():
    chat = ScriptedChat(
        tools_call(("attractions_select", {"city": "火星"})),
        tools_call(("attractions_select", {"city": "月球"})),
        tools_call(("attractions_select", {"city": "金星"})),
        text("放弃了"),
    )
    tools = FakeTools({"attractions_select": lambda args: {"status": "not_found", "error": f"no {args['city']}"}})
    assert provider(chat).invoke(TASK, tools).status == "completed"


def test_tool_outside_role_is_forbidden_without_calling_service():
    chat = ScriptedChat(tools_call(("intercity_transport_select", {})), text("ok"))
    tools = FakeTools()
    provider(chat).invoke(TASK, tools)
    assert tools.calls == []
    assert json.loads(chat.seen[1]["messages"][-1]["content"])["status"] == "forbidden"


def test_model_call_budget():
    endless = [tools_call(("attractions_select", {"city": "杭州"})) for _ in range(5)]
    result = provider(ScriptedChat(*endless), max_model_calls=3).invoke(TASK, FakeTools())
    assert result.status == "budget_exhausted"
    assert result.usage["model_calls"] == 3


def test_tool_call_budget():
    many = tools_call(*[("attractions_select", {"city": "杭州"})] * 4)
    result = provider(ScriptedChat(many, text("ok")), max_tool_calls=3).invoke(TASK, FakeTools())
    assert result.status == "budget_exhausted"
    assert result.usage["tool_calls"] == 3


def test_cancel_before_start():
    cancel = Event()
    cancel.set()
    chat = ScriptedChat(text("x"))
    result = provider(chat).invoke(TASK, FakeTools(), cancel=cancel)
    assert result.status == "cancelled" and chat.seen == []


def test_gateway_failure_ends_as_failed():
    result = provider(ScriptedChat(LLMError("gateway unreachable"))).invoke(TASK, FakeTools())
    assert result.status == "failed" and "gateway unreachable" in result.proposal["error"]


def test_unavailable_catalog_fails_fast():
    chat = ScriptedChat(text("x"))
    result = provider(chat).invoke(TASK, FakeTools(catalog={"status": "timeout", "error": "slow"}))
    assert result.status == "failed" and chat.seen == []


def test_result_role_and_version_come_from_task():
    result = provider(ScriptedChat(text("x"))).invoke(TASK, FakeTools())
    assert (result.role, result.base_version) == ("planner", 0)


def test_long_results_drop_rows_and_say_so():
    rows = [{"name": f"景点{i}", "desc": "很长的介绍" * 20} for i in range(100)]
    text_out = compact_result({"status": "ok", "data": rows, "total_count": 100, "diagnostics": "x"}, 2000)
    assert len(text_out) <= 2000
    parsed = json.loads(text_out)
    assert "truncated" in parsed and 0 < len(parsed["data"]) < 100
    assert "diagnostics" not in parsed
