"""Mid-run requirement change: checks on the final plan, the chat's scheduled interjection, the harness."""

import json
from pathlib import Path
import threading
import time

from travel_agent import chatroom, steer
from travel_agent.config import Config
from travel_agent.roles import ROLE_TOOLS

from test_chatroom import ChatRole, Checks, agree, thread
from test_division import Routes, driver_turn, guide_turn, steward_turn
from test_strict_roles import StrictInventory
from test_team import CASE, ok_report
from tests_helpers import fake_config

PLAN = {"itinerary": [
    {"day": 1, "activities": [{"type": "train", "start_time": "08:00", "cost": 300, "transports": []},
                              {"type": "accommodation", "price": 380, "start_time": "19:30", "cost": 380,
                               "transports": [{"cost": 20}]}]},
    {"day": 2, "activities": [{"type": "lunch", "cost": 100, "transports": []},
                              {"type": "train", "start_time": "17:40", "cost": 300, "transports": []}]}]}


def test_every_change_kind_is_checked_on_the_final_plan():
    assert steer.change_met(PLAN, {"kind": "budget_cap", "value": 1200})[0]
    assert not steer.change_met(PLAN, {"kind": "budget_cap", "value": 1000})[0]
    assert steer.change_met(PLAN, {"kind": "hotel_price_cap", "value": 400})[0]
    assert not steer.change_met(PLAN, {"kind": "hotel_price_cap", "value": 300})[0]
    assert steer.change_met(PLAN, {"kind": "hotel_by", "day": 1, "time": "20:00"})[0]
    assert not steer.change_met(PLAN, {"kind": "hotel_by", "day": 1, "time": "19:00"})[0]
    assert steer.change_met(PLAN, {"kind": "leave_by", "time": "18:00"})[0]
    assert not steer.change_met(None, {"kind": "leave_by", "time": "18:00"})[0]


def test_the_group_chat_takes_the_change_mid_run(tmp_path):
    steward = ChatRole("steward", steward_turn, default=agree, delay=0.15)
    guide = ChatRole("guide", guide_turn, default=agree, delay=0.15)
    driver = ChatRole("driver", "等候选。", driver_turn, default="好的。", delay=0.15)
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = chatroom.run_chat(config, CASE, steward=steward, guide=guide, driver=driver,
                                guide_tools=StrictInventory("guide", {"attractions_select"}),
                                driver_tools=Routes("driver_strict", ROLE_TOOLS["driver_strict"]),
                                validate=Checks(ok_report()), check_environment=lambda _: {"ready": True},
                                settings=chatroom.ChatSettings(poll_seconds=0.01, strict_roles=True,
                                                               steer_after=0.1, steer_text="预算降到 800 元"))
    assert outcome["steer_at"] is not None and outcome["steer_at"] >= 0.1
    messages = thread(Path(outcome["run_dir"]))
    assert any(m["kind"] == "interject" and "800" in m["text"] for m in messages)


def write_run(root, name, plan, **outcome):
    folder = root / name
    (folder / "plans").mkdir(parents=True)
    (folder / "plans" / "v001.json").write_text(json.dumps(plan), encoding="utf-8")
    return {"run_dir": str(folder), **outcome}


def test_harness_steers_g_and_restarts_d(tmp_path):
    config = fake_config(tmp_path)
    calls = []

    def run_g(config, case, cancel, opts):
        calls.append(("agentic", opts.get("text")))
        return write_run(tmp_path / "runs", f"g-{len(calls)}", PLAN, plan_passed=True, steer_at=1.0,
                         billed_tokens_at_steer=100, total_tokens=500, cached_tokens=100, elapsed_seconds=3)

    def run_d(config, case, cancel, opts):
        calls.append(("workflow", case.planner.nature_language))
        if "（补充）" not in case.planner.nature_language:
            cancel.wait(2)  # stopped by the timer when the change arrives
            return write_run(tmp_path / "runs", f"d-{len(calls)}", PLAN, status="cancelled", total_tokens=200,
                             cached_tokens=0, elapsed_seconds=0.2)
        return write_run(tmp_path / "runs", f"d-{len(calls)}", PLAN, plan_passed=True, total_tokens=300,
                         cached_tokens=0, elapsed_seconds=0.1)

    items = [{"split": "easy", "uid": "a1", "change": {"kind": "budget_cap", "value": 1200, "text": "预算降到 1200"}}]
    result = steer.run_steer(config, items, approaches=["agentic", "workflow"], after=0.2, runners={"agentic": run_g, "workflow": run_d})
    rows = [json.loads(line) for line in (Path(result["steer_dir"]) / "rows.jsonl").read_text().splitlines()]
    by = {row["approach"]: row for row in rows}
    assert by["agentic"]["change_met"] and by["agentic"]["how"] == "中途插话" and by["agentic"]["billed_after_change"] == 300
    assert by["workflow"]["change_met"] and len(by["workflow"]["run_dirs"]) == 2 and by["workflow"]["billed_tokens"] == 500
    assert any(text and "（补充）预算降到 1200" in text for label, text in calls if label == "workflow")
    assert "中途改需求对照" in (Path(result["steer_dir"]) / "results.md").read_text(encoding="utf-8")


def test_gateway_failures_are_counted_and_kept_apart(tmp_path):
    folder = tmp_path / "run" / "chat"
    folder.mkdir(parents=True)
    (folder / "thread.json").write_text(json.dumps([
        {"kind": "error", "text": "（这次发言没有完成：failed，model call failed: gateway returned HTTP 401）"},
        {"kind": "error", "text": "（这次发言没有完成：failed，model call failed: gateway unreachable: timed out）"},
        {"kind": "error", "text": "（这次发言没有完成：budget_exhausted）"}]), encoding="utf-8")
    assert steer.gateway_errors({"run_dir": str(tmp_path / "run")}) == 2
    rows = [{"approach": "agentic", "both": False, "infra": True}, {"approach": "agentic", "both": True, "infra": False}]
    summary = steer.summarize(rows, ["agentic"])
    assert summary["agentic"]["infra"] == 1 and summary["agentic_clean"] == {"cases": 1, "both": 1.0}
