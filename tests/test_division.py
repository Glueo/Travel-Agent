"""Approach G division of labour: the guide's day outline, the steward's hotel, routes and costs filled by code."""

import json
from pathlib import Path

from travel_agent import chatroom, division
from travel_agent.callbacks import tools_for
from travel_agent.config import Config
from travel_agent.roles import ROLE_TOOLS

from test_chatroom import ChatRole, Checks, agree, call, thread
from test_strict_roles import StrictInventory
from test_team import CARD, CASE, ok_report

CANDIDATES = {"attractions": [{"name": "西湖风景名胜区", "info": {"price": 0}}, {"name": "雷峰塔", "info": {"price": 40}}],
              "restaurants": [{"name": "楼外楼", "info": {"price": 150}}],
              "hotels": [{"name": "湖滨酒店", "info": {"price": 400, "numbed": 2}}]}


def fake_goto(log):
    def goto(args):
        log.append(args)
        return {"status": "ok", "data": [{"start": args["start"], "end": args["end"], "mode": args["transport_type"],
                                          "start_time": args["start_time"], "end_time": "10:20", "cost": 10, "distance": 3}]}
    return goto


def draft():
    return {"itinerary": [
        {"day": 1, "activities": [
            {"type": "train", "TrainID": "G1", "start": "上海虹桥站", "end": "杭州东站", "start_time": "08:00",
             "end_time": "09:00", "price": 70},
            {"type": "attraction", "position": "雷峰塔", "start_time": "10:00", "end_time": "12:00"},
            {"type": "lunch", "position": "楼外楼", "start_time": "12:30", "end_time": "13:30"},
            {"type": "accommodation", "position": "湖滨酒店", "start_time": "20:00", "end_time": "23:59"}]},
        {"day": 2, "activities": [
            {"type": "attraction", "position": "西湖风景名胜区", "start_time": "09:00", "end_time": "11:00"}]}]}


def test_routes_are_filled_between_places_and_late_arrivals_are_reported():
    log, plan = [], draft()
    filled, problems = division.fill_routes(plan, city="杭州", people=2, mode="taxi", goto=fake_goto(log))
    assert filled == 4 and [(a["start"], a["end"]) for a in log][:2] == [("杭州东站", "雷峰塔"), ("雷峰塔", "楼外楼")]
    assert log[3]["start_time"] == "08:20"  # leaving the hotel 40 minutes before the first stop, not at 23:59
    assert any("雷峰塔" in p or "楼外楼" in p for p in problems)  # every fake route arrives 10:20
    assert plan["itinerary"][0]["activities"][1]["transports"][0]["cars"] == 1


def test_costs_follow_the_billing_rules_and_prices_come_from_candidates():
    plan = draft()
    notes = division.fill_costs(plan, 3, CANDIDATES)
    day1 = plan["itinerary"][0]["activities"]
    assert notes == [] and day1[0]["cost"] == 210 and day1[0]["tickets"] == 3
    assert day1[1]["price"] == 40 and day1[1]["cost"] == 120 and day1[2]["cost"] == 450
    assert day1[3]["rooms"] == 2 and day1[3]["cost"] == 800


def test_outline_keeps_only_candidate_names():
    days, dropped = division.check_outline([{"day": 1, "items": [
        {"type": "attraction", "name": "雷峰塔", "start_time": "10:00"}, {"type": "lunch", "name": "编的餐厅"}]}], CANDIDATES)
    assert [item["name"] for item in days[0]["items"]] == ["雷峰塔"] and "编的餐厅" in dropped[0]
    assert "雷峰塔" in division.render_outline(days)[0]


def test_each_strict_role_gets_its_own_division_tool():
    names = lambda role: {tool["name"] for tool in tools_for(role, {"strict"})}
    assert "share_day_outline" in names("guide") and "choose_hotel" in names("steward") and "fill_routes" in names("driver")
    assert "fill_routes" not in names("guide") and "share_day_outline" not in tools_for("guide")


def guide_turn(task, tools, me):
    tools.call("attractions_select", {})
    call(tools, me, "share_candidates", {"attractions": [{"name": "西湖风景名胜区", "query_id": "q1", "info": {"price": 0}}],
                                         "restaurants": [{"name": "楼外楼", "query_id": "q1", "info": {"price": 100}}]})
    call(tools, me, "share_day_outline", {"days": [{"day": 1, "items": [
        {"type": "attraction", "name": "西湖风景名胜区", "start_time": "10:30", "end_time": "12:00"},
        {"type": "lunch", "name": "楼外楼", "start_time": "12:30", "end_time": "13:30"}]}]})
    return "候选和骨架都贴好了。\n@司机 可以排了"


def steward_turn(task, tools, me):
    call(tools, me, "write_card", {"card": CARD})
    call(tools, me, "set_budget", {"intercity": 400, "hotel": 0, "food": 300, "attractions": 100, "local": 100})
    return "卡和预算好了。"


def driver_turn(task, tools, me):
    plan = {"itinerary": [{"day": 1, "activities": [
        {"type": "attraction", "position": "西湖风景名胜区", "start_time": "10:30", "end_time": "12:00"},
        {"type": "lunch", "position": "楼外楼", "start_time": "12:30", "end_time": "13:30"}]}]}
    result = call(tools, me, "fill_routes", {"plan": plan, "transport_type": "walk"})
    assert result["status"] == "ok" and result["routes_filled"] == 1
    call(tools, me, "check_plan", {})
    call(tools, me, "propose_plan", {"summary": "用草稿提交"})
    return "第 1 版已提交。"


class Routes(StrictInventory):
    def call(self, name, arguments, **paging):
        if name == "goto":
            return {"status": "ok", "data": [{"start": arguments["start"], "end": arguments["end"], "mode": "walk",
                                              "start_time": arguments["start_time"], "end_time": "12:10", "cost": 0,
                                              "distance": 1}]}
        return super().call(name, arguments, **paging)


def test_a_strict_room_runs_with_outline_and_draft(tmp_path):
    steward = ChatRole("steward", steward_turn, default=agree, delay=0.02)
    guide = ChatRole("guide", guide_turn, default=agree, delay=0.02)
    driver = ChatRole("driver", "等候选。", driver_turn, default="好的。", delay=0.02)
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = chatroom.run_chat(config, CASE, steward=steward, guide=guide, driver=driver,
                                guide_tools=StrictInventory("guide", {"attractions_select"}),
                                driver_tools=Routes("driver_strict", ROLE_TOOLS["driver_strict"]),
                                validate=Checks(ok_report()), check_environment=lambda _: {"ready": True},
                                settings=chatroom.ChatSettings(poll_seconds=0.01, strict_roles=True))
    path = Path(outcome["run_dir"])
    assert outcome["status"] == "passed", outcome
    proposal = json.loads((path / "proposals/v001.json").read_text(encoding="utf-8"))
    lunch = proposal["plan"]["itinerary"][0]["activities"][1]
    assert lunch["cost"] == 200 and lunch["transports"][0]["mode"] == "walk"  # filled by code, sent without JSON
    kinds = [m["kind"] for m in thread(path)]
    assert "outline" in kinds and "plan" in kinds
    assert "导游的每日骨架" in "\n".join(driver.tasks[-1].materials["progress"])


def test_the_queue_ledger_follows_every_item_to_its_end(tmp_path):
    steward = ChatRole("steward", steward_turn, default=agree, delay=0.02)
    guide = ChatRole("guide", guide_turn, default=agree, delay=0.02)
    driver = ChatRole("driver", "等候选。", driver_turn, default="好的。", delay=0.02)
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = chatroom.run_chat(config, CASE, steward=steward, guide=guide, driver=driver,
                                guide_tools=StrictInventory("guide", {"attractions_select"}),
                                driver_tools=Routes("driver_strict", ROLE_TOOLS["driver_strict"]),
                                validate=Checks(ok_report()), check_environment=lambda _: {"ready": True},
                                settings=chatroom.ChatSettings(poll_seconds=0.01, strict_roles=True))
    queue = json.loads((Path(outcome["run_dir"]) / "chat/queue.json").read_text(encoding="utf-8"))
    kinds = {(item["to"], item["kind"]) for item in queue["items"]}
    assert {("steward", "opening"), ("guide", "opening"), ("driver", "opening")} <= kinds
    assert ("driver", "mention") in kinds  # the guide's "@司机" went through the queue
    assert all(item["status"] != "processing" for item in queue["items"])
    assert queue["counts"].get("handled", 0) >= 4


def test_the_strict_driver_does_not_see_goto_but_fill_routes_still_uses_it():
    base = Routes("driver_strict", ROLE_TOOLS["driver_strict"])
    hidden = chatroom.HiddenTools(base, {"goto"})
    assert {tool["name"] for tool in hidden.catalog()["tools"]} == {"intercity_transport_select"}
    assert "fill_routes" in hidden.call("goto", {})["error"]
    assert base.call("goto", {"start": "a", "end": "b", "start_time": "09:00"})["status"] == "ok"


def steward_twice(task, tools, me):
    call(tools, me, "write_card", {"card": CARD})
    call(tools, me, "write_card", {"card": CARD})  # the same tool twice in one turn must not crash it
    call(tools, me, "set_budget", {"intercity": 400, "hotel": 0, "food": 300, "attractions": 100, "local": 100})
    call(tools, me, "set_budget", {"intercity": 300, "hotel": 0, "food": 400, "attractions": 100, "local": 100})
    return "卡和预算好了。"


def doubting_vote(task, tools, me):
    version = (task.materials.get("latest_plan") or {}).get("version")
    if version is None:
        return "等提案。"
    bad = call(tools, me, "vote", {"version": version, "decision": "object", "reason": "步行到机场太近了",
                                   "basis": "check", "quote": "步行 450 米"})
    assert bad["status"] == "invalid_input" and "没有报出任何问题" in bad["error"]
    call(tools, me, "vote", {"version": version, "decision": "agree", "reason": "可以"})
    return f"第 {version} 版同意。"


def test_repeated_tools_do_not_crash_and_ungrounded_objections_are_refused(tmp_path):
    steward = ChatRole("steward", steward_twice, default=doubting_vote, delay=0.02)
    guide = ChatRole("guide", guide_turn, default=agree, delay=0.02)
    driver = ChatRole("driver", "等候选。", driver_turn, default="好的。", delay=0.02)
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = chatroom.run_chat(config, CASE, steward=steward, guide=guide, driver=driver,
                                guide_tools=StrictInventory("guide", {"attractions_select"}),
                                driver_tools=Routes("driver_strict", ROLE_TOOLS["driver_strict"]),
                                validate=Checks(ok_report()), check_environment=lambda _: {"ready": True},
                                settings=chatroom.ChatSettings(poll_seconds=0.01, strict_roles=True))
    path = Path(outcome["run_dir"])
    assert outcome["status"] == "passed", outcome
    assert len(list((path / "budget").glob("*.json"))) == 2 and len(list((path / "cards").glob("*.json"))) == 2
    assert not [m for m in thread(path) if m["kind"] == "error"]
