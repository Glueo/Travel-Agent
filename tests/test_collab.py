"""Stage 6.1-6.2: the driver's check_plan and ask tools, alone and inside run_team."""

import json
from pathlib import Path

from travel_agent.agents import (parse_guide_answer, parse_steward_answer, render_driver_task,
                                 render_guide_question, render_steward_question)
from travel_agent.collab import CollabLimits, DriverDesk, merge_candidates
from travel_agent.contracts import AgentTask
from travel_agent.provider import compact_result, to_openai_tool

import pytest
from test_team import CANDIDATES, CARD, CASE, REQUEST, Role, failing, go, ok_report, plan, read

CASE_FOR_UI = CASE


class Base:
    role = "driver"

    def __init__(self):
        self.calls = []

    def catalog(self):
        return {"status": "ok", "tools": [{"name": "goto", "inputSchema": {"type": "object"}}]}

    def call(self, name, arguments, **paging):
        self.calls.append(name)
        return {"status": "ok", "data": []}


def desk(**options):
    asked = []

    def ask(role, question):
        asked.append((role, question))
        return {"status": "ok", "answer": f"答：{question}"}

    checks = []

    def check(plan):
        checks.append(plan)
        return {"passed": False, "problems": ["【餐厅】有餐厅在数据库里查不到"]}

    return DriverDesk(Base(), check=check, ask=ask, **options), asked, checks


# -- the desk on its own ------------------------------------------------------------

def test_catalog_adds_both_tools_without_paging_and_keeps_inventory_calls():
    tools, _, _ = desk()
    names = [tool["name"] for tool in tools.catalog()["tools"]]
    assert names == ["goto", "check_plan", "ask"]
    schema = to_openai_tool(tools.catalog()["tools"][1])["function"]["parameters"]
    assert set(schema["properties"]) == {"plan"}  # no offset/limit/filters added
    assert tools.call("goto", {}, offset=0)["status"] == "ok" and tools.base.calls == ["goto"]


def test_without_an_answerer_there_is_no_ask_tool():
    tools = DriverDesk(Base(), check=lambda plan: {"passed": True, "problems": []})
    assert [tool["name"] for tool in tools.catalog()["tools"]] == ["goto", "check_plan"]
    assert tools.call("ask", {"role": "guide", "question": "x"}) == {"status": "ok", "data": []}


def test_check_plan_returns_problems_and_stops_at_its_limit():
    tools, _, checks = desk(limits=CollabLimits(max_checks=2))
    first = tools.call("check_plan", {"plan": plan()})
    assert first == {"status": "ok", "passed": False, "problems": ["【餐厅】有餐厅在数据库里查不到"], "remaining": 1}
    assert tools.call("check_plan", {"plan": json.dumps(plan())})["remaining"] == 0  # a JSON string also works
    assert tools.call("check_plan", {"plan": plan()})["status"] == "limit_reached"
    assert len(checks) == 2


def test_check_plan_rejects_a_non_object_without_spending_a_check():
    tools, _, checks = desk()
    assert tools.call("check_plan", {"plan": "not json"})["status"] == "invalid_input"
    assert tools.call("check_plan", {"plan": [1]})["status"] == "invalid_input"
    assert checks == [] and tools.checks_used == 0


def test_ask_dedupes_limits_and_validates():
    tools, asked, _ = desk(limits=CollabLimits(max_asks=2))
    assert tools.call("ask", {"role": "boss", "question": "x"})["status"] == "invalid_input"
    assert tools.call("ask", {"role": "guide", "question": "  "})["status"] == "invalid_input"
    first = tools.call("ask", {"role": "guide", "question": "晚上营业的餐厅？"})
    assert first["status"] == "ok" and first["remaining"] == 1
    again = tools.call("ask", {"role": "guide", "question": "晚上 营业的餐厅"})
    assert again["repeated"] is True and again["answer"] == first["answer"]
    tools.call("ask", {"role": "steward", "question": "轻松是什么意思"})
    assert tools.call("ask", {"role": "steward", "question": "预算含车票吗"})["status"] == "limit_reached"
    assert asked == [("guide", "晚上营业的餐厅？"), ("steward", "轻松是什么意思")]


def test_tool_results_keep_the_collaboration_fields():
    text = compact_result({"status": "ok", "passed": False, "problems": ["p"], "remaining": 2, "secret": 1}, 6000)
    assert json.loads(text) == {"status": "ok", "passed": False, "problems": ["p"], "remaining": 2}


def test_merge_adds_only_new_names():
    merged, new = merge_candidates(CANDIDATES, {"restaurants": [{"name": "楼外楼"}, {"name": "知味观"},
                                                                {"name": "知味观"}]})
    assert [item["name"] for item in merged["restaurants"]] == ["楼外楼", "知味观"]
    assert new == {"attractions": [], "restaurants": [{"name": "知味观"}], "hotels": []}
    assert len(CANDIDATES["restaurants"]) == 1  # the original list is not changed


# -- prompts and parsers ---------------------------------------------------------------

def test_collab_instructions_appear_only_in_collab_mode():
    base = {"card": CARD, "candidates": CANDIDATES}
    plain = render_driver_task(AgentTask(role="driver", request=REQUEST, base_version=0, materials=base))
    assert "check_plan" not in plain
    collab = render_driver_task(AgentTask(role="driver", request=REQUEST, base_version=0, materials={
        **base, "collaboration": {"max_checks": 3, "max_asks": 2}}))
    assert "check_plan" in collab and "自查 3 次、提问 2 次" in collab and "ask" in collab


def test_question_prompts_carry_the_question_and_never_constraints():
    task = AgentTask(role="guide", request=REQUEST, base_version=1,
                     materials={"card": CARD, "candidates": CANDIDATES, "question": "要一家晚上营业的餐厅"})
    text = render_guide_question(task)
    assert "要一家晚上营业的餐厅" in text and "楼外楼" in text and "result = True" not in text
    steward = render_steward_question(AgentTask(role="steward", request=REQUEST, base_version=1,
                                                materials={"card": CARD, "question": "轻松指什么"}))
    assert REQUEST.nature_language in steward and "不要编造" in steward


def test_answer_parsers():
    answer = parse_guide_answer('```json\n{"answer": "有", "restaurants": [{"name": "知味观", "query_id": "q2"}]}\n```')
    assert answer == {"answer": "有", "attractions": [], "restaurants": [{"name": "知味观", "query_id": "q2"}],
                      "hotels": []}
    with pytest.raises(ValueError):
        parse_guide_answer('{"answer": "有", "restaurants": [{"name": "知味观"}]}')
    assert parse_steward_answer('{"answer": " 用户没有说明 "}') == {"answer": "用户没有说明"}
    with pytest.raises(ValueError):
        parse_steward_answer('{"answer": ""}')


# -- inside run_team ---------------------------------------------------------------

class Validate:
    """Scripted official checks that remember what each call was given."""

    def __init__(self, *reports):
        self.reports, self.calls = list(reports), []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.reports[len(self.calls) - 1]


class CollabDriver(Role):
    """Asks the guide, self-checks, then answers; records what its tools returned."""

    def __init__(self, *outputs, script):
        super().__init__("driver", *outputs)
        self.script = script
        self.results = []

    def invoke(self, task, tools, *, cancel):
        for name, arguments in self.script.pop(0) if self.script else []:
            self.results.append(tools.call(name, arguments))
        return super().invoke(task, tools, cancel=cancel)


GUIDE_ANSWER = {"answer": "知味观晚上也营业", "attractions": [], "hotels": [],
                "restaurants": [{"name": "知味观", "query_id": "q2", "info": {}},
                                {"name": "虚构餐厅", "query_id": "q2", "info": {}}]}


def test_collab_run_asks_self_checks_and_merges_grounded_answers(tmp_path):
    steward, guide = Role("steward", CARD), Role("guide", CANDIDATES)
    guide_answerer = Role("guide", GUIDE_ANSWER)
    driver = CollabDriver(plan(lunch="知味观"), script=[[
        ("ask", {"role": "guide", "question": "换一家餐厅"}),
        ("ask", {"role": "guide", "question": "换一家餐厅"}),
        ("check_plan", {"plan": plan(lunch="知味观")}),
    ]])
    self_check = ok_report(True, failing("Is_time_correct", "Inappropriate Meal Times"))
    validate = Validate(self_check, ok_report())
    outcome, path = go(tmp_path, steward, guide, driver, validate, collaborate=True,
                       guide_answerer=guide_answerer)

    assert outcome["status"] == "passed" and outcome["self_checks"] == 1 and outcome["asks"] == 1
    asked, repeated, checked = driver.results
    assert asked["status"] == "ok" and [item["name"] for item in asked["added"]["restaurants"]] == ["知味观"]
    assert asked["dropped"] == ["restaurants: 虚构餐厅 (name not in that query's result)"]
    assert repeated["repeated"] is True and len(guide_answerer.tasks) == 1
    assert checked["passed"] is False and "用餐时间" in checked["problems"][0]

    # the self-check never runs the hidden constraints; the real check does
    assert validate.calls[0]["constraints"] == [] and validate.calls[1]["constraints"] == ["result = True"]
    # depth 1: the guide answers with its own tools, never with a desk that could ask back
    task, tools = guide_answerer.tasks[0]
    assert tools == "guide-tools" and task.materials["question"] == "换一家餐厅"
    # the driver saw the collaboration budget; the new candidate is part of the plan's review
    assert driver.tasks[0][0].materials["collaboration"] == {"max_checks": 3, "max_asks": 3}
    assert read(path / "issues/v001.json") == []  # 知味观 is a candidate now, so no team issue
    record = read(path / "asks/001.json")
    assert record["candidates_after"]["restaurants"] == 2
    assert read(path / "self_checks/001.json")["passed"] is False
    manifest = read(path / "manifest.json")
    assert manifest["mode"] == "collab"
    assert [item["stage"] for item in manifest["summary"]["invocations"]] == ["steward", "guide", "ask_1_guide",
                                                                             "driver"]
    events = [json.loads(line)["event"] for line in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events.index("ask") < events.index("ask_answered") < events.index("self_check") \
        < events.index("driver_completed")


def test_team_mode_is_unchanged_without_collaborate(tmp_path):
    driver = Role("driver", plan())
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), driver, Validate(ok_report()))
    assert outcome["status"] == "passed" and outcome["self_checks"] == 0 and outcome["asks"] == 0
    assert driver.tasks[0][1] == "driver-tools" and "collaboration" not in driver.tasks[0][0].materials


def test_steward_answer_and_failed_answer(tmp_path):
    steward_answerer = Role("steward", {"answer": "用户没有说明"})
    failing_guide = Role("guide", None)
    driver = CollabDriver(plan(), script=[[
        ("ask", {"role": "steward", "question": "轻松指什么"}),
        ("ask", {"role": "guide", "question": "补一个景点"}),
    ]])
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), driver, Validate(ok_report()),
                       collaborate=True, guide_answerer=failing_guide, steward_answerer=steward_answerer)
    steward_reply, guide_reply = driver.results
    assert steward_reply["answer"] == "用户没有说明" and "added" not in steward_reply
    assert steward_answerer.tasks[0][1].role == "steward"  # NoTools
    assert guide_reply["status"] == "error" and outcome["status"] == "passed" and outcome["asks"] == 2
    assert read(path / "asks/002.json")["status"] == "error"


# -- real tool loops, chat timeline, CLI -------------------------------------------------

def test_live_chat_shows_question_answer_and_self_check_in_order(tmp_path):
    from test_chat_ui import CANDIDATES as UI_CANDIDATES, TOOL_RESULT, block, config_for
    from test_loop import CATALOG, FakeTools, ScriptedChat, tools_call
    from travel_agent import live
    from travel_agent.agents import make_driver, make_guide, make_guide_answerer, make_steward
    from travel_agent.team import run_team
    from travel_agent.timeline import Timeline

    answer_rows = {"status": "ok", "query_id": "q2", "data": [{"name": "知味观"}]}
    tools = FakeTools({"attractions_select": lambda args: answer_rows if args.get("city") == "q2" else TOOL_RESULT,
                       "goto": {"status": "empty", "data": []}}, catalog=CATALOG)
    driver = make_driver("fake-driver", chat=ScriptedChat(
        tools_call(("ask", {"role": "guide", "question": "晚上营业的餐厅"})),
        tools_call(("check_plan", {"plan": plan(lunch="知味观")})),
        block(plan(lunch="知味观"))))
    answerer = make_guide_answerer("fake-guide", chat=ScriptedChat(
        tools_call(("attractions_select", {"city": "q2"})),
        block({"answer": "知味观", "restaurants": [{"name": "知味观", "query_id": "q2", "info": {}}]})))
    timeline, ops = Timeline(), []
    with live.observe(lambda kind, data: ops.extend(timeline.feed(kind, data))):
        outcome = run_team(config_for(tmp_path), CASE_FOR_UI, steward=make_steward("s", chat=ScriptedChat(block(CARD))),
                           guide=make_guide("g", chat=ScriptedChat(tools_call(("attractions_select", {"city": "杭州"})),
                                                                   block(UI_CANDIDATES))),
                           driver=driver, guide_tools=tools, driver_tools=tools,
                           validate=Validate(ok_report(), ok_report()), check_environment=lambda _: {"ready": True},
                           collaborate=True, guide_answerer=answerer)
    assert outcome["status"] == "passed" and outcome["asks"] == 1 and outcome["self_checks"] == 1
    items = [op["item"] for op in ops if op["op"] == "add"]
    texts = [(item["role"], item["text"]) for item in items]
    ask = texts.index(("driver", "@导游 晚上营业的餐厅"))
    answer = next(i for i, (role, line) in enumerate(texts) if role == "guide" and line.startswith("@司机 知味观"))
    check = next(i for i, (role, line) in enumerate(texts) if line.startswith("司机第 1 次自查"))
    assert ask < answer < check
    # after the nested question the driver's own tool calls are still the driver's
    tool_roles = {item["text"]: item["role"] for item in items if item["kind"] == "tool"}
    assert tool_roles["check_plan"] == "driver" and tool_roles["ask"] == "driver"


def test_cli_collab_mode_and_approach_d(tmp_path, monkeypatch):
    from travel_agent import cli
    from travel_agent.compare import APPROACHES
    from travel_agent.config import load_config
    assert cli.parser().parse_args(["batch", "--mode", "collab"]).mode == "collab"
    assert APPROACHES["workflow"]["mode"] == "collab"
    seen = {}
    monkeypatch.setattr(cli, "run_team", lambda config, case, **kw: seen.update(kw) or {"status": "passed"})
    config = load_config(Path(__file__).resolve().parents[1] / "travel.toml")
    cli.make_runner("collab", 1, "user", None)(config, None)
    assert seen["collaborate"] is True and seen["guide_answerer"].model == "auto/kimi-k3"
    assert seen["steward_answerer"].model == "auto/deepseek-v4.1-flash"
    assert seen["driver"].limits.max_model_calls == 16
    seen.clear()
    cli.make_runner("team", 1, "user", None)(config, None)
    assert "collaborate" not in seen and seen["driver"].limits.max_model_calls == 12
    with pytest.raises(ValueError, match="collab"):
        cli.make_runner("collab", 1, "oracle", None)
