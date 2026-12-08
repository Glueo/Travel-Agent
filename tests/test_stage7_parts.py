"""Stage 7.5-7.9: skills, cross review, lessons, MCP server, fallback models."""

import io
import json
from pathlib import Path

import pytest

from travel_agent import lessons, llm
from travel_agent.agents import driver_prompt
from travel_agent.crossreview import ground_findings, parse_review, render_review_task, review_task
from travel_agent.mcp_server import McpServer
from travel_agent.prompts import load_prompt
from travel_agent.resilience import Breakers, CircuitBreaker, FallbackChat
from travel_agent.skills import SkillDesk, driver_prompt_with_skills, load_skills

from test_loop import CATALOG, FakeTools, TASK, text
from test_team import CARD, REQUEST, plan

# -- 7.5 skills ------------------------------------------------------------------------


def test_skills_are_cut_from_planner_rules_without_losing_any():
    skills = load_skills()
    assert list(skills) == ["structure", "time", "transport", "money", "hotel"]
    planner = load_prompt("planner")
    for skill in skills.values():
        assert skill.body.split("\n", 1)[1].strip() in planner  # single source of truth
    assert "早餐在 06:00–09:00" in skills["time"].body and "price × rooms" in skills["money"].body


def test_skill_prompt_keeps_role_structure_and_format_but_only_indexes_the_rest():
    prompt = driver_prompt_with_skills()
    assert prompt.startswith(load_prompt("driver")) and "# 输出格式" in prompt
    assert "第 1 天的第一项是去程火车或飞机" in prompt  # structure is always loaded
    assert "早餐在 06:00–09:00" not in prompt and "- time：" in prompt and "load_skill" in prompt
    assert len(prompt) < len(driver_prompt())


def test_skill_desk_adds_load_skill_and_passes_other_calls_through():
    base = FakeTools()
    desk = SkillDesk(base)
    assert [tool["name"] for tool in desk.catalog()["tools"]][-1] == "load_skill"
    loaded = desk.call("load_skill", {"name": "money"})
    assert loaded["status"] == "ok" and "## 金额" in loaded["text"]
    assert desk.call("load_skill", {"name": "时间"})["skill"] == "time"  # the heading works too
    assert desk.call("load_skill", {"name": "nap"})["status"] == "not_found"
    assert desk.call("goto", {})["status"] == "ok" and base.calls[0][0] == "goto"
    assert desk.loaded == ["money", "time"]


def test_driver_built_with_skills_uses_the_short_prompt():
    from travel_agent.agents import make_driver
    assert make_driver("m", skills=True).system_prompt == driver_prompt_with_skills()
    assert make_driver("m").system_prompt == driver_prompt()


# -- 7.6 cross review --------------------------------------------------------------------


def test_review_parser_demands_a_stance_and_consistency():
    good = parse_review('{"verdict": "request_changes", "findings": [{"stance": "must_fix", "owner": "driver", '
                        '"evidence": "想去西湖", "problem": "行程没有西湖"}]}')
    assert good["findings"][0]["owner"] == "driver"
    for bad in ('{"verdict": "maybe", "findings": []}',
                '{"verdict": "request_changes", "findings": [{"stance": "optional", "owner": "driver", '
                '"evidence": "x", "problem": "y"}]}',
                '{"verdict": "approve", "findings": [{"stance": "must_fix", "owner": "driver", '
                '"evidence": "x", "problem": "y"}]}',
                '{"verdict": "request_changes", "findings": [{"stance": "must_fix", "owner": "boss", '
                '"evidence": "x", "problem": "y"}]}'):
        with pytest.raises(ValueError):
            parse_review(bad)


def test_findings_must_quote_the_users_words():
    review = {"findings": [
        {"stance": "must_fix", "owner": "driver", "evidence": "「想去 西湖」", "problem": "没有安排西湖"},
        {"stance": "must_fix", "owner": "guide", "evidence": "要住五星级酒店", "problem": "酒店不够好"},
    ]}
    kept, dropped = ground_findings(review, REQUEST.nature_language)
    assert [issue.owner for issue in kept] == ["driver"] and "【交叉审查】" in kept[0].text
    assert dropped[0]["evidence"] == "要住五星级酒店"


def test_review_task_shows_words_card_and_readable_plan_but_no_constraint():
    task = review_task(REQUEST, 1, CARD, plan())
    message = render_review_task(task)
    assert REQUEST.nature_language in message and "西湖风景名胜区" in message and "第 1 版" in message
    assert "result = True" not in message


# -- 7.7 lessons -------------------------------------------------------------------------


def fake_run(root, name, uid, issues):
    run = root / name
    (run / "issues").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"summary": {"uid": uid}}), encoding="utf-8")
    (run / "issues/v001.json").write_text(json.dumps([{"owner": "driver", "source": "rules", "text": text}
                                                      for text in issues], ensure_ascii=False), encoding="utf-8")
    return run


MEAL = "【时间安排】用餐时间不在规定时段（早餐 06:00–09:00）。官方核查原文：lunch at 15:00"


def test_problem_key_drops_names_numbers_and_quotes():
    a = lessons.problem_key(MEAL)
    b = lessons.problem_key(MEAL.replace("15:00", "16:30"))
    assert a == b and a[0] == "时间安排"
    assert lessons.problem_key("【需求】用户要求去「西湖」，行程里没有安排；候选中满足的有：A、B") == \
        lessons.problem_key("【需求】用户要求去「灵隐寺」，行程里没有安排；候选中满足的有：C")


def test_collect_approve_freeze_and_use_only_on_other_cases(tmp_path):
    allowed = [{"split": "easy", "uid": "d1"}, {"split": "easy", "uid": "d2"}]
    runs = [fake_run(tmp_path, "r1", "d1", [MEAL, "【住宿】超过一天的行程每晚都需要住宿"]),
            fake_run(tmp_path, "r2", "d2", [MEAL.replace("15:00", "16:00")])]
    store = lessons.collect(runs, allowed)
    assert len(store["lessons"]) == 1  # the hotel problem happened once only
    lesson = store["lessons"][0]
    assert lesson["status"] == "draft" and set(lesson["slots"]) == set(lessons.SLOTS)
    assert lesson["slots"]["来源锚点"] == ["r1/issues/v001.json", "r2/issues/v001.json"]
    assert "load_skill time" in lesson["slots"]["防护"] and store["sources"] == ["d1", "d2"]
    with pytest.raises(ValueError, match="approve"):
        lessons.freeze(dict(store))
    with pytest.raises(ValueError, match="frozen"):
        lessons.appendix(store)
    lessons.set_status(store, "LL-001", "approved")
    lessons.freeze(store)
    reminder = lessons.appendix(store)
    assert "LL-001" in reminder and "用餐时间" in reminder
    with pytest.raises(ValueError):
        lessons.set_status(store, "LL-001", "archived")
    lessons.check_no_leak(store, [{"uid": "e9"}])
    with pytest.raises(ValueError, match="learned from"):
        lessons.check_no_leak(store, [{"uid": "d2"}, {"uid": "e9"}])
    store["lessons"][0]["slots"]["坑"] = "改过"
    with pytest.raises(ValueError, match="changed"):
        lessons.verify(store)


def test_collect_refuses_runs_outside_the_development_list(tmp_path):
    run = fake_run(tmp_path, "r1", "eval-1", [MEAL, MEAL])
    with pytest.raises(ValueError, match="development"):
        lessons.collect([run], [{"uid": "d1"}])


def test_lessons_reach_only_the_drivers_message():
    from travel_agent.agents import render_driver_task
    from travel_agent.contracts import AgentTask
    from test_team import CANDIDATES
    message = render_driver_task(AgentTask(role="driver", request=REQUEST, base_version=0,
                                           materials={"card": CARD, "candidates": CANDIDATES, "lessons": "经验提醒：X"}))
    assert "经验提醒：X" in message


# -- 7.9 MCP -------------------------------------------------------------------------------


def rpc(server, method, params=None, ident=1):
    message = {"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})}
    if ident is not None:
        message["id"] = ident
    return server.handle(message)


def test_mcp_handshake_list_and_call():
    tools = FakeTools({"goto": {"status": "not_found", "error": "no route"}})
    server = McpServer(tools)
    init = rpc(server, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "clientInfo": {"name": "t", "version": "1"}})
    assert init["result"]["protocolVersion"] == "2025-03-26" and "tools" in init["result"]["capabilities"]
    assert rpc(server, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    assert rpc(server, "notifications/initialized", ident=None) is None and server.initialized
    listed = rpc(server, "tools/list")["result"]["tools"]
    assert [tool["name"] for tool in listed] == ["attractions_select", "goto"]
    assert {"offset", "limit", "filters", "sort_by"} <= set(listed[0]["inputSchema"]["properties"])
    ok = rpc(server, "tools/call", {"name": "attractions_select", "arguments": {"city": "杭州", "limit": 5}})
    assert ok["result"]["isError"] is False and "西湖" in ok["result"]["content"][0]["text"]
    assert tools.calls[0][1] == {"city": "杭州"} and tools.calls[0][2]["limit"] == 5  # paging split off
    failed = rpc(server, "tools/call", {"name": "goto", "arguments": {}})
    assert failed["result"]["isError"] is True and "no route" in failed["result"]["content"][0]["text"]
    forbidden = rpc(server, "tools/call", {"name": "intercity_transport_select", "arguments": {}})
    assert forbidden["result"]["isError"] is True and "cannot use" in forbidden["result"]["content"][0]["text"]
    assert rpc(server, "tools/call", {"name": 3})["error"]["code"] == -32602
    assert rpc(server, "resources/list")["error"]["code"] == -32601
    assert rpc(server, "ping")["result"] == {}


def test_mcp_stdio_loop_handles_lines_garbage_and_batches():
    server = McpServer(FakeTools())
    lines = "\n".join([json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}), "not json", "",
                       json.dumps([{"jsonrpc": "2.0", "id": 2, "method": "ping"},
                                   {"jsonrpc": "2.0", "method": "notifications/initialized"}]),
                       json.dumps({"id": 3})]) + "\n"
    out = io.StringIO()
    assert server.serve(io.StringIO(lines), out) == 0
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies[0] == {"jsonrpc": "2.0", "id": 1, "result": {}}
    assert replies[1]["error"]["code"] == -32700
    assert replies[2] == [{"jsonrpc": "2.0", "id": 2, "result": {}}]
    assert replies[3]["error"]["code"] == -32600


def test_cli_has_the_mcp_command():
    from travel_agent import cli
    assert cli.parser().parse_args(["mcp", "--role", "driver"]).role == "driver"


# -- 7.8 fallback models -----------------------------------------------------------------


def test_breaker_opens_then_lets_one_trial_through_after_cooldown():
    now = [0.0]
    breaker = CircuitBreaker(threshold=2, cooldown=10, clock=lambda: now[0])
    breaker.failure()
    assert breaker.allow()
    breaker.failure()
    assert breaker.state == "open" and not breaker.allow()
    now[0] = 11
    assert breaker.allow() and breaker.state == "half_open"
    breaker.failure()  # the trial failed: open again at once
    assert breaker.state == "open"
    now[0] = 30
    assert breaker.allow()
    breaker.success()
    assert breaker.state == "closed" and breaker.failures == 0


def scripted(outcomes):
    calls = []

    def chat(model, messages, tools, **kwargs):
        calls.append(model)
        outcome = outcomes[model].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return dict(outcome)
    return chat, calls


def test_fallback_serves_from_the_backup_and_says_so():
    chat, calls = scripted({"main": [llm.LLMError("timeout"), llm.LLMError("timeout")],
                            "backup": [text("ok"), text("ok")]})
    fallback = FallbackChat(["backup"], chat=chat, breakers=Breakers(threshold=2))
    body = fallback("main", [], None)
    assert body["x_travel_served_model"] == "backup" and body["x_travel_fallback"]["requested"] == "main"
    fallback("main", [], None)
    assert fallback.breakers.snapshot()["main"] == "open"
    calls.clear()
    fallback.chat = scripted({"backup": [text("ok")]})[0]
    assert fallback("main", [], None)["x_travel_served_model"] == "backup"  # main skipped while open


def test_bad_request_is_not_retried_on_another_model():
    chat, calls = scripted({"main": [llm.LLMError("HTTP 400", status=400)], "backup": [text("ok")]})
    with pytest.raises(llm.LLMError, match="400"):
        FallbackChat(["backup"], chat=chat, breakers=Breakers())("main", [], None)
    assert calls == ["main"]


def test_every_route_down_is_a_clear_error():
    chat, _ = scripted({"main": [llm.LLMError("down", status=503)], "backup": [llm.LLMError("down", status=502)]})
    with pytest.raises(llm.LLMError, match="every model failed"):
        FallbackChat(["backup"], chat=chat, breakers=Breakers())("main", [], None)


def test_tool_loop_counts_rounds_served_by_a_backup():
    from travel_agent.provider import ChatProvider
    chat, _ = scripted({"main": [llm.LLMError("timeout")], "backup": [text("行程")]})
    result = ChatProvider("main", system_prompt="s", chat=FallbackChat(["backup"], chat=chat, breakers=Breakers()))\
        .invoke(TASK, FakeTools())
    assert result.status == "completed" and result.usage["fallback_calls"] == 1
    assert result.proposal["trace"][0] == {"round": 1, "tool": "<fallback>", "arguments": None,
                                           "status": "served_by", "error": "backup"}


def test_config_reads_fallbacks_and_draft_models(tmp_path):
    from travel_agent.config import load_config
    path = tmp_path / "travel.toml"
    path.write_text('[models]\nplanner = "p"\nsteward = "s"\nguide = "g"\ndriver = "d"\n'
                    '[fallbacks]\ndriver = ["g", "s"]\n', encoding="utf-8")
    config = load_config(path)
    assert config.fallbacks_for("driver") == ["g", "s"] and config.fallbacks_for("guide") == []
    assert config.drafts_models(3) == ["d", "g", "s"]
    path.write_text('[models]\ndriver = "d"\n[drafts]\nmodels = ["a", "b"]\n', encoding="utf-8")
    assert load_config(path).drafts_models(3) == ["a", "b", "a"]
    path.write_text('[fallbacks]\nboss = ["x"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="fallbacks"):
        load_config(path)


assert CATALOG and Path
