"""Agentic: strict roles in the group chat (narrow tools, refusals that say whom to ask, budget tools)."""

from travel_agent.callbacks import CallbackHub, boundary_hint, tools_for
from travel_agent.chatroom import STRICT_OPENING, cost_by_category
from travel_agent.compare import APPROACHES
from travel_agent.roles import ROLE_TOOLS

from test_chatroom import ChatRole, Checks, NullRoom, agree, call, go, propose, read, thread
from test_team import CARD, ok_report, plan


class StrictInventory:
    """Like ToolService(role=...): tools outside the role's list come back forbidden."""

    def __init__(self, role, allowed):
        self.role, self.allowed = role, set(allowed)

    def catalog(self):
        return {"status": "ok", "tools": [{"name": name, "inputSchema": {"type": "object"}} for name in self.allowed]}

    def call(self, name, arguments, **paging):
        if name not in self.allowed:
            return {"status": "forbidden", "error": f"{self.role} cannot call {name}"}
        return {"status": "ok", "query_id": "q1", "data": [{"name": "西湖风景名胜区"}, {"name": "楼外楼"}]}


def test_strict_tool_lists_and_hints():
    names = lambda role: {tool["name"] for tool in tools_for(role, {"strict"})}
    assert {"set_budget", "cost_breakdown"} <= names("steward") and "propose_plan" not in names("steward")
    assert "propose_plan" not in names("guide") and "propose_plan" in names("driver")
    assert "set_budget" not in names("driver") and "set_budget" not in names("guide")
    assert ROLE_TOOLS["driver_strict"] == {"intercity_transport_select", "goto"}
    assert "导游" in boundary_hint("driver", "attractions_id_is_open")
    assert "司机" in boundary_hint("guide", "propose_plan")
    assert APPROACHES["agentic"]["chat"]["strict_roles"] is True
    # without strict roles nothing changes (Agentic without narrow roles keeps its open tools)
    assert "propose_plan" in {tool["name"] for tool in tools_for("guide")}


def test_cost_by_category_follows_activity_types():
    spent = cost_by_category({"itinerary": [{"day": 1, "activities": [
        {"type": "train", "cost": 200, "transports": []},
        {"type": "attraction", "cost": 80, "transports": [{"cost": 6}, {"cost": 4}]},
        {"type": "lunch", "cost": 120, "transports": []},
        {"type": "accommodation", "cost": 500, "transports": [{"cost": 30}]}]}]})
    assert spent == {"intercity": 200.0, "hotel": 500.0, "food": 120.0, "attractions": 80.0, "local": 40.0}


def steward_strict(task, tools, me):
    call(tools, me, "write_card", {"card": CARD})
    call(tools, me, "set_budget", {"intercity": 400, "hotel": 600, "food": 300, "attractions": 200, "local": 100,
                                   "note": "两人一天"})
    return "需求卡和预算分配贴好了。"


def guide_strict(task, tools, me):
    tools.call("attractions_select", {})
    call(tools, me, "share_candidates", {"attractions": [{"name": "西湖风景名胜区", "query_id": "q1", "info": {}}],
                                         "restaurants": [{"name": "楼外楼", "query_id": "q1", "info": {}}]})
    call(tools, me, "propose_plan", {"plan": plan(), "summary": "导游越权"})  # not the guide's job
    return "候选放好了。\n@司机 可以排了"


def driver_strict(task, tools, me):
    call(tools, me, "attractions_id_is_open", {"id": 1})  # opening hours belong to the guide
    call(tools, me, "intercity_transport_select", {})
    return "车次查好了，等候选。"


def steward_checks_cost(task, tools, me):
    if task.materials.get("latest_plan"):
        call(tools, me, "cost_breakdown", {})
    return agree(task, tools, me)


def test_strict_room_refuses_crossing_lines_and_the_steward_does_the_money(tmp_path):
    steward = ChatRole("steward", steward_strict, default=steward_checks_cost, delay=0.02)
    guide = ChatRole("guide", guide_strict, default=agree, delay=0.02)
    driver = ChatRole("driver", driver_strict, propose(), default="好的。", delay=0.02)
    from travel_agent import chatroom
    from travel_agent.config import Config
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = chatroom.run_chat(
        config, __import__("test_team").CASE, steward=steward, guide=guide, driver=driver,
        guide_tools=StrictInventory("guide", {"attractions_select"}),
        driver_tools=StrictInventory("driver_strict", ROLE_TOOLS["driver_strict"]), validate=Checks(ok_report()),
        check_environment=lambda _: {"ready": True},
        settings=chatroom.ChatSettings(poll_seconds=0.01, strict_roles=True))
    from pathlib import Path
    path = Path(outcome["run_dir"])
    assert outcome["status"] == "passed" and outcome["consensus"]
    assert outcome["boundary_refusals"] == 2 and outcome["budget_calls"] >= 2
    messages = thread(path)
    refused = [m for m in messages if m["kind"] == "refused"]
    assert {m["tool"] for m in refused} == {"propose_plan", "attractions_id_is_open"}
    assert all("职责边界" in m["text"] for m in refused)
    budget = [m for m in messages if m["kind"] == "budget"]
    assert budget[0]["author"] == "steward" and "合计 1600 元" in budget[0]["text"]
    assert any("花费" in m["text"] for m in budget[1:])
    # each role was told its own first job, all three at once
    assert "set_budget" in steward.tasks[0].materials["inbox"][0] or "预算" in str(steward.tasks[0].materials)
    assert STRICT_OPENING["driver"] in str(driver.tasks[0].materials)
    roster = "\n".join(driver.tasks[0].materials.get("roster", []))
    assert "问导游" in roster


def test_strict_hub_refusal_goes_through_the_room():
    class Room(NullRoom):
        def boundary_refused(self, invocation, name):
            return {"status": "forbidden", "error": boundary_hint(invocation.role, name), "room": True}
    hub = CallbackHub(Room(), options={"strict"})
    turn = hub.issue("steward")
    result = hub.call(turn.id, turn.token, "propose_plan", {"plan": {}})
    assert result["room"] and "司机" in result["error"]


def test_tidy_card_fixes_common_slips_in_one_go():
    from travel_agent.chatroom import tidy_card
    from travel_agent.contracts import RequirementCard
    card, fixed = tidy_card({"start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 1,
                             "hard": {"budget": "1500元", "intercity_transport": "高铁", "innercity_transport": "步行",
                                      "must_visit": "西湖"},
                             "preferences": {"pace": "轻松", "notes": "想吃杭帮菜"}})
    assert card["hard"]["budget"] == 1500.0 and card["hard"]["intercity_transport"] is None
    assert card["hard"]["must_visit"] == ["西湖"] and card["preferences"]["notes"] == ["想吃杭帮菜"]
    assert len(fixed) == 6
    RequirementCard.from_dict(card)  # now valid


def test_finished_turns_keep_big_plan_arguments_only_as_a_stub():
    import json
    from travel_agent.chatkit import SessionBook
    big = json.dumps({"plan": {"itinerary": [{"day": 1, "activities": [{"x": "y" * 50}] * 40}]}, "summary": "第 2 版"})
    history = [{"role": "user", "content": "排吧"},
               {"role": "assistant", "content": None, "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "propose_plan", "arguments": big}},
                   {"id": "c2", "type": "function", "function": {"name": "vote", "arguments": "{\"version\": 1}"}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "{\"status\": \"ok\"}"}]
    book = SessionBook()
    book.absorb("driver", [{"role": "system", "content": "s"}, *history], 0)
    kept = book.get("driver").history[1]["tool_calls"]
    stub = json.loads(kept[0]["function"]["arguments"])
    assert stub["folded"] and stub["summary"] == "第 2 版" and "1 天" in stub["note"]
    assert kept[1]["function"]["arguments"] == "{\"version\": 1}"  # small arguments stay as they were


def test_per_role_sessions_and_thread_budget_follow_cat_cafe():
    from travel_agent.chatkit import SessionBook
    from travel_agent.chatroom import ChatSettings, _brief, _budget_thread
    settings = ChatSettings(strict_roles=True)
    assert settings.role_sessions() == {"steward": "fresh"} and settings.role_session_chars()["driver"] == 40000
    assert ChatSettings().role_sessions() == {} and ChatSettings(strict_roles=True, session="fresh").role_sessions() == {}
    book = SessionBook("continue", role_modes=settings.role_sessions(), role_chars=settings.role_session_chars())
    turn = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    book.absorb("steward", turn, 0)
    book.absorb("guide", turn, 0)
    assert book.prepare("steward") == ([], True)  # fresh: every turn starts cold
    assert book.prepare("guide")[1] is False      # continue: the guide keeps its conversation
    long = "开头" + "中" * 2000 + "请 @司机 改第 2 天"
    short = _brief(long, 200)
    assert short.startswith("开头") and short.endswith("请 @司机 改第 2 天") and "中间省略" in short
    items = [{"seq": n, "who": "导游", "text": "x" * 100} for n in range(10)]
    kept, dropped = _budget_thread(items, 400)
    assert [item["seq"] for item in kept] == [7, 8, 9] and dropped == 7


def test_stop_ends_a_turn_while_its_model_call_is_still_waiting():
    import threading, time
    from travel_agent.provider import ModelCallStopped, interruptible
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()
    try:
        interruptible(lambda: time.sleep(5) or {"choices": []}, cancel, poll=0.05)
        raise AssertionError("should have been stopped")
    except ModelCallStopped:
        pass
    assert time.monotonic() - started < 1.5
    assert interruptible(lambda: {"ok": True}, threading.Event()) == {"ok": True}


def test_tidy_card_reads_wan_and_never_turns_words_into_a_tiny_budget():
    from travel_agent.chatroom import tidy_card
    card, _ = tidy_card({"hard": {"budget": "1.5万元"}})
    assert card["hard"]["budget"] == 15000
    card, _ = tidy_card({"hard": {"budget": "一万元"}})
    assert card["hard"]["budget"] == "一万元"  # left for the card check to refuse, not read as 1 or None
