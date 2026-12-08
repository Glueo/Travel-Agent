"""Stage 7.4: context budget for the tool loop (compress / handoff / hybrid, session_search)."""

import json

import pytest

from travel_agent.context import ContextManager, ContextPolicy, bootstrap_packet, stub
from travel_agent.provider import ChatProvider, LoopLimits

from test_loop import FakeTools, ScriptedChat, TASK, text, tools_call

OPENING = [{"role": "system", "content": "你是司机"}, {"role": "user", "content": "排一份行程"}]


def tool_round(number, rows=20):
    data = [{"name": f"景点{number}-{index}", "price": index, "intro": "很长的介绍" * 10} for index in range(rows)]
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"t{number}", "type": "function",
         "function": {"name": "attractions_select", "arguments": json.dumps({"city": f"城{number}"})}}]}
    result = {"role": "tool", "tool_call_id": f"t{number}",
              "content": json.dumps({"status": "ok", "query_id": f"q{number}", "total_count": rows, "data": data},
                                    ensure_ascii=False)}
    return [call, result]


def manager(strategy, budget=2000, **options):
    return ContextManager(ContextPolicy(strategy, budget_tokens=budget, **options), [dict(m) for m in OPENING])


def test_policy_validates():
    with pytest.raises(ValueError):
        ContextPolicy("forget")
    with pytest.raises(ValueError):
        ContextPolicy("compress", warn_ratio=0.95, seal_ratio=0.9)
    assert not ContextPolicy().active and ContextPolicy("hybrid").active


def test_nothing_happens_under_the_seal_line():
    ctx = manager("handoff", budget=100000)
    for message in tool_round(1):
        ctx.add(message)
    assert ctx.health()["level"] == "ok" and ctx.before_call() is None and ctx.window == ctx.transcript


def test_compress_folds_old_results_in_the_window_only():
    ctx = manager("compress", keep_recent_tools=1)
    for number in range(1, 4):
        for message in tool_round(number):
            ctx.add(message)
    before = ctx.tokens()
    acted = ctx.before_call()
    assert acted["action"] == "compress" and acted["after"]["tokens"] < before
    tools = [message for message in ctx.window if message["role"] == "tool"]
    assert json.loads(tools[0]["content"])["folded"] is True and json.loads(tools[0]["content"])["query_id"] == "q1"
    assert "folded" not in json.loads(tools[-1]["content"])  # the newest result stays whole
    assert all(set(message) <= {"role", "content", "tool_call_id", "tool_calls"} for message in ctx.window)
    assert "景点1-19" in ctx.transcript[3]["content"]  # the transcript is untouched
    assert ctx.usage()["folded_results"] == 2


def test_handoff_restarts_the_window_with_a_bootstrap_packet_and_keeps_everything_searchable():
    ctx = manager("handoff")
    for number in range(1, 4):
        for message in tool_round(number):
            ctx.add(message)
    draft = {"itinerary": [{"day": 1}]}
    ctx.add({"role": "assistant", "content": "先自查", "tool_calls": [
        {"id": "k1", "type": "function", "function": {"name": "check_plan", "arguments": json.dumps({"plan": draft})}}]})
    ctx.add({"role": "tool", "tool_call_id": "k1",
             "content": json.dumps({"status": "ok", "passed": False, "problems": ["午餐时间不对"]}, ensure_ascii=False)})
    acted = ctx.before_call()
    assert acted["action"] == "handoff" and ctx.session == 2
    assert ctx.window[:2] == OPENING and len(ctx.window) == 3
    packet = ctx.window[2]["content"]
    assert "第 2 段会话" in packet and "query_id=q1" in packet and "query_id=q3" in packet
    assert "午餐时间不对" in packet and "itinerary" in packet and "不要猜" in packet
    found = ctx.search("景点2-7")
    assert found["status"] == "ok" and found["matches"][0]["row"]["price"] == 7
    assert found["matches"][0]["query_id"] == "q2" and found["matches"][0]["tool"] == "attractions_select"
    by_id = ctx.search("q3", limit=2)
    assert by_id["total_count"] == 20 and len(by_id["matches"]) == 2
    assert ctx.search("不存在的地方")["status"] == "empty" and ctx.search(" ")["status"] == "invalid_input"


def test_handoff_stops_at_max_sessions():
    ctx = manager("handoff", budget=200, max_sessions=2)
    for message in tool_round(1):
        ctx.add(message)
    assert ctx.before_call()["action"] == "handoff"
    for message in tool_round(2):
        ctx.add(message)
    assert ctx.before_call() is None and ctx.session == 2


def test_hybrid_compresses_first_then_hands_off():
    ctx = manager("hybrid", budget=1500, keep_recent_tools=1, max_compressions=1)
    for number in range(1, 4):
        for message in tool_round(number):
            ctx.add(message)
    first = ctx.before_call()
    assert first["action"] in ("compress", "compress+handoff")
    for number in range(4, 6):
        for message in tool_round(number):
            ctx.add(message)
    second = ctx.before_call()
    assert second is not None and "handoff" in second["action"] and ctx.session >= 2


def test_stub_and_packet_use_only_transcript_facts():
    assert json.loads(stub("not json")) == {"folded": True, "note": json.loads(stub("x"))["note"]}
    packet = bootstrap_packet(2, [])
    assert "（没有）" in packet


def test_tool_loop_sends_the_window_and_saves_the_whole_transcript():
    rows = {"status": "ok", "query_id": "q9", "total_count": 30,
            "data": [{"name": f"店{index}", "intro": "长" * 80} for index in range(30)]}
    tools = FakeTools({"attractions_select": rows})
    chat = ScriptedChat(tools_call(("attractions_select", {"city": "杭州"})),
                        tools_call(("attractions_select", {"city": "杭州"})),
                        tools_call(("session_search", {"query": "店3"})),
                        text("完成"))
    provider = ChatProvider("m", system_prompt="s", chat=chat, limits=LoopLimits(max_result_chars=20000),
                            context=ContextPolicy("handoff", budget_tokens=2500))
    result = provider.invoke(TASK, tools)
    assert result.status == "completed"
    sent = [len(call["messages"]) for call in chat.seen]
    assert sent[2] < sent[1]  # after the handoff the model got a short window
    assert "session_search" in {tool["function"]["name"] for tool in chat.seen[0]["tools"]}
    search_result = json.loads(result.proposal["messages"][-1]["content"])
    assert search_result["status"] == "ok" and search_result["matches"][0]["row"]["name"] == "店3"
    messages = result.proposal["messages"]
    assert sum(1 for message in messages if message["role"] == "tool") == 3  # nothing dropped from the record
    assert result.usage["sessions"] == 2 and result.usage["session_searches"] == 1
    assert any(item["tool"] == "<context>" and item["status"] == "handoff" for item in result.proposal["trace"])
    assert len(result.proposal["sessions"]) == 1


def test_no_policy_means_no_change():
    chat = ScriptedChat(text("完成"))
    result = ChatProvider("m", system_prompt="s", chat=chat, context=ContextPolicy("none")).invoke(TASK, FakeTools())
    assert "sessions" not in result.usage
    assert "session_search" not in {tool["function"]["name"] for tool in chat.seen[0]["tools"]}
