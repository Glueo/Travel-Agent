"""Steps 3.3-3.5: steward, guide and driver with scripted models; no network, no data."""

import json
from pathlib import Path

from travel_agent.agents import (NoTools, driver_prompt, enforce_basics, ground_candidates, make_driver,
                                 make_guide, make_steward, render_driver_task, render_guide_task)
from travel_agent.contracts import AgentTask, RequirementCard
from travel_agent.data import PlannerInput
from travel_agent.prompts import load_prompt
from travel_agent.roles import ROLE_TOOLS
from travel_agent.tools import ToolService

REQUEST = PlannerInput(uid="u-9", nature_language="两个人去杭州玩两天，想去西湖，预算3000", start_city="上海",
                       target_city="杭州", days=2, people_number=2)
CARD = {"start_city": "上海", "target_city": "杭州", "days": 2, "people_number": 2,
        "hard": {"budget": 3000, "must_visit": ["西湖"]}, "preferences": {"pace": None}}
CANDIDATES = {
    "attractions": [{"name": "西湖风景名胜区", "query_id": "q-attr", "info": {"type": "自然风光", "price": 0}}],
    "restaurants": [{"name": "楼外楼", "query_id": "q-food", "info": {"price": 150}}],
    "hotels": [], "notes": "",
}


def answer(text, usage=None):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def tool_call(name, arguments, call_id="c1"):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]},
        "finish_reason": "tool_calls"}]}


def fenced(value):
    return "```json\n" + json.dumps(value, ensure_ascii=False) + "\n```"


class Script:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, model, messages, tools):
        self.calls.append({"model": model, "messages": [dict(m) for m in messages], "tools": tools})
        return self.replies[len(self.calls) - 1]


class FakeTools:
    """Role-scoped like ToolService: the catalog lists only the role's tools."""

    def __init__(self, role, rows=None):
        self.role = role
        self.rows = rows or {}
        self.calls = []

    def catalog(self):
        return {"status": "ok", "tools": [{"name": name, "description": name, "inputSchema": {"type": "object"}}
                                          for name in sorted(ROLE_TOOLS[self.role])]}

    def call(self, name, arguments, **paging):
        self.calls.append(name)
        return {"status": "ok", "query_id": f"q-{name}", "data": self.rows.get(name, []),
                "total_count": len(self.rows.get(name, []))}


def test_prompts_have_no_hidden_constraints():
    for text in (load_prompt("steward"), load_prompt("guide"), driver_prompt()):
        assert "hard_logic" not in text.lower()


def test_driver_prompt_reuses_planner_rules_and_format():
    text = driver_prompt()
    assert text.startswith("# 角色") and "司机" in text
    assert "# 规则" in text and "# 输出格式" in text and "06:00–09:00" in text


def test_steward_writes_a_card_without_tools():
    chat = Script(answer(fenced(CARD)))
    result = make_steward("m-steward", chat=chat).invoke(AgentTask("steward", REQUEST, 0), NoTools())
    assert result.status == "completed" and chat.calls[0]["tools"] is None
    card = RequirementCard.from_dict(result.proposal["output"])
    assert card.hard.must_visit == ("西湖",) and card.hard.budget == 3000.0
    assert REQUEST.nature_language in chat.calls[0]["messages"][1]["content"]


def test_steward_bad_card_gets_one_more_chance():
    bad = {**CARD, "hard": {"budget": -5}}
    chat = Script(answer(fenced(bad)), answer(fenced(CARD)))
    result = make_steward("m", chat=chat).invoke(AgentTask("steward", REQUEST, 0), NoTools())
    assert result.status == "completed" and len(chat.calls) == 2
    assert "budget" in chat.calls[1]["messages"][-1]["content"]


def test_basic_fields_come_from_the_dataset():
    wrong = RequirementCard.from_dict({**CARD, "people_number": 3})
    card, notes = enforce_basics(wrong, REQUEST)
    assert card.people_number == 2 and notes == ["people_number: steward wrote 3, kept 2"]


def test_guide_candidates_are_grounded_in_cited_queries():
    rows = {"attractions_select": [{"name": "西湖风景名胜区", "type": "自然风光", "price": 0}]}
    final = {"attractions": [{"name": "西湖风景名胜区", "query_id": "q-attractions_select", "info": {}},
                             {"name": "编造的景点", "query_id": "q-attractions_select", "info": {}},
                             {"name": "西湖风景名胜区", "query_id": "q-unknown", "info": {}}],
             "restaurants": [{"name": "楼外楼", "query_id": "q-attractions_select", "info": {}}], "hotels": []}
    chat = Script(tool_call("attractions_select", {"city": "杭州", "key": "name", "op": "contains", "value": "西湖"}),
                  answer(fenced(final)))
    task = AgentTask("guide", REQUEST, 0, materials={"card": CARD})
    result = make_guide("m-guide", chat=chat).invoke(task, FakeTools("guide", rows))
    assert result.status == "completed"
    assert result.proposal["trace"][0]["query_id"] == "q-attractions_select"
    kept, dropped = ground_candidates(result.proposal["output"], result.proposal["messages"])
    assert [item["name"] for item in kept["attractions"]] == ["西湖风景名胜区"]
    assert len(dropped) == 3 and any("unknown query_id" in item for item in dropped)


def test_guide_cannot_use_driver_tools():
    chat = Script(tool_call("goto", {"city": "杭州", "start": "a", "end": "b"}), answer(fenced(CANDIDATES)))
    tools = FakeTools("guide")
    result = make_guide("m", chat=chat).invoke(AgentTask("guide", REQUEST, 0, materials={"card": CARD}), tools)
    assert result.proposal["trace"][0]["status"] == "forbidden" and tools.calls == []
    assert ToolService(Path("."), role="guide").call("goto", {})["status"] == "forbidden"


def test_guide_without_query_ids_must_answer_again():
    no_ids = {"attractions": [{"name": "西湖"}], "restaurants": [{"name": "楼外楼"}]}
    chat = Script(answer(fenced(no_ids)), answer(fenced(CANDIDATES)))
    result = make_guide("m", chat=chat).invoke(AgentTask("guide", REQUEST, 0, materials={"card": CARD}),
                                               FakeTools("guide"))
    assert result.status == "completed" and "query_id" in chat.calls[1]["messages"][-1]["content"]


def test_driver_sees_card_and_candidates_only():
    plan = {"people_number": 2, "start_city": "上海", "target_city": "杭州", "itinerary": []}
    chat = Script(answer(fenced(plan)))
    task = AgentTask("driver", REQUEST, 0, materials={"card": CARD, "candidates": CANDIDATES})
    result = make_driver("m-driver", chat=chat).invoke(task, FakeTools("driver"))
    assert result.status == "completed" and result.proposal["output"] == plan
    names = {tool["function"]["name"] for tool in chat.calls[0]["tools"]}
    assert names == set(ROLE_TOOLS["driver"])
    user = chat.calls[0]["messages"][1]["content"]
    assert "西湖风景名胜区" in user and "q-attr" in user and "nature_language" not in user


def test_repair_messages_carry_previous_work():
    guide_text = render_guide_task(AgentTask("guide", REQUEST, 1, materials={
        "card": CARD, "repair": {"candidates": CANDIDATES, "feedback": "1. 【需求】缺少公园"}}))
    assert "修复任务" in guide_text and "缺少公园" in guide_text and "楼外楼" in guide_text
    driver_text = render_driver_task(AgentTask("driver", REQUEST, 1, materials={
        "card": CARD, "candidates": CANDIDATES,
        "repair": {"version": 1, "plan": {"itinerary": []}, "feedback": "1. 【时间安排】重叠"}}))
    assert "第 1 版行程" in driver_text and "重叠" in driver_text
