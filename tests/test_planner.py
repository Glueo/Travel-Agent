"""Planner prompt and wiring (step 1.7); no network, no data."""

import json

from travel_agent import llm
from travel_agent.contracts import AgentTask
from travel_agent.data import PlannerInput
from travel_agent.planner import DEFAULT_MODEL, PLANNER_MAX_TOKENS, make_planner, render_planner_task
from travel_agent.prompts import load_prompt

REQUEST = PlannerInput(uid="case-0001", nature_language="我们两个人从上海去杭州玩两天，预算 3000 元，想吃杭帮菜",
                       start_city="上海", target_city="杭州", days=2, people_number=2)
TASK = AgentTask(role="planner", request=REQUEST, base_version=0)
PROMPT = load_prompt("planner")
PLAN = {"people_number": 2, "start_city": "上海", "target_city": "杭州",
        "itinerary": [{"day": 1, "activities": []}, {"day": 2, "activities": []}]}


class NoTools:
    def catalog(self):
        return {"status": "ok", "tools": []}

    def call(self, *args, **kwargs):  # pragma: no cover - not used
        raise AssertionError


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}


def test_prompt_loads_as_text():
    assert PROMPT.startswith("# 角色") and len(PROMPT) > 1000


def test_prompt_has_no_hidden_constraints():
    assert "hard_logic" not in PROMPT.lower()


def test_prompt_does_not_carry_places_from_official_example():
    copied = [name for name in ("南京", "苏州", "夫子庙", "明孝陵", "秦大士故居", "红山森林动物园",
                                "南京大牌档", "T136", "G7167") if name in PROMPT]
    assert copied == []


def test_prompt_covers_every_type_mode_and_field():
    words = ["train", "airplane", "attraction", "breakfast", "lunch", "dinner", "accommodation",
             "walk", "metro", "taxi", "TrainID", "FlightID", "position", "tickets", "room_type",
             "rooms", "numbed", "transports", "goto", "intercity_transport_select"]
    assert [word for word in words if word not in PROMPT] == []


def test_prompt_states_official_meal_windows():
    assert all(window in PROMPT for window in ("06:00–09:00", "11:00–14:00", "17:00–20:00"))


def test_user_message_carries_request_fields_only():
    text = render_planner_task(TASK)
    for expected in (REQUEST.nature_language, "出发城市：上海", "目的城市：杭州", "天数：2", "人数：2"):
        assert expected in text
    assert "case-0001" not in text and "hard_logic" not in text


def test_planner_uses_prompt_message_and_plan_extraction():
    seen = []

    def chat(model, messages, tools):
        seen.append([dict(m) for m in messages])
        return answer(f"```json\n{json.dumps(PLAN, ensure_ascii=False)}\n```")

    result = make_planner(chat=chat).invoke(TASK, NoTools())
    assert result.status == "completed" and result.proposal["output"] == PLAN
    assert seen[0][0] == {"role": "system", "content": PROMPT}
    assert seen[0][1] == {"role": "user", "content": render_planner_task(TASK)}


def test_default_chat_allows_long_answers(monkeypatch):
    calls = []

    def fake_chat(model, messages, tools=None, **options):
        calls.append((model, options))
        return answer(json.dumps(PLAN, ensure_ascii=False))

    monkeypatch.setattr(llm, "chat", fake_chat)
    assert make_planner().invoke(TASK, NoTools()).status == "completed"
    assert calls == [(DEFAULT_MODEL, {"max_tokens": PLANNER_MAX_TOKENS})]


def test_repair_message_carries_previous_plan_and_problems():
    materials = {"repair": {"version": 1, "plan": PLAN, "feedback": "1. 【景点】同一个景点出现了两次"}}
    text = render_planner_task(AgentTask(role="planner", request=REQUEST, base_version=1, materials=materials))
    assert "修复任务" in text and "第 1 版行程" in text and "同一个景点出现了两次" in text
    assert '"target_city": "杭州"' in text and "工作材料" not in text
    assert text.rstrip().endswith("只输出一个 json 代码块。")
