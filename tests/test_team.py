"""Step 3.7: the three-role scheduler with scripted roles and scripted checks."""

import json
from pathlib import Path

import pytest

from travel_agent.config import Config
from travel_agent.contracts import AgentResult
from travel_agent.data import BenchmarkCase, PlannerInput
from travel_agent.team import run_team

REQUEST = PlannerInput(uid="u1", nature_language="两个人去杭州玩一天，想去西湖", start_city="上海",
                       target_city="杭州", days=1, people_number=2)
CASE = BenchmarkCase(REQUEST, ("result = True",), Path("easy.csv"), "easy")
CARD = {"start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 2,
        "hard": {"must_visit": ["西湖"]}, "preferences": {}}
CANDIDATES = {"attractions": [{"name": "西湖风景名胜区", "query_id": "q1", "info": {}}],
              "restaurants": [{"name": "楼外楼", "query_id": "q1", "info": {}}], "hotels": [], "notes": ""}
NEW_CANDIDATES = {**CANDIDATES, "restaurants": [{"name": "知味观", "query_id": "q2", "info": {}}]}
TOOL_ROWS = [{"role": "tool", "tool_call_id": "c1",
              "content": json.dumps({"status": "ok", "query_id": "q1", "data": [
                  {"name": "西湖风景名胜区"}, {"name": "楼外楼"}]}, ensure_ascii=False)},
             {"role": "tool", "tool_call_id": "c2",
              "content": json.dumps({"status": "ok", "query_id": "q2", "data": [{"name": "知味观"}]},
                                    ensure_ascii=False)}]


def plan(lunch="楼外楼", tag="v1"):
    return {"people_number": 2, "start_city": "上海", "target_city": "杭州", "tag": tag, "itinerary": [
        {"day": 1, "activities": [
            {"type": "attraction", "position": "西湖风景名胜区", "cost": 0, "transports": []},
            {"type": "lunch", "position": lunch, "cost": 100, "transports": []}]}]}


class Role:
    """Scripted role: one output per invocation; optionally answers for a wrong base version."""

    def __init__(self, role, *outputs, stale_on=None):
        self.model = f"fake-{role}"
        self.role = role
        self.outputs = list(outputs)
        self.stale_on = stale_on
        self.tasks = []

    def invoke(self, task, tools, *, cancel):
        self.tasks.append((task, tools))
        output = self.outputs[len(self.tasks) - 1]
        base = task.base_version + 7 if self.stale_on == len(self.tasks) else task.base_version
        proposal = {"text": "ok", "output": output, "error": None, "trace": [],
                    "messages": [{"role": "system", "content": "s"}, *TOOL_ROWS]}
        usage = {"model_calls": 2, "tool_calls": 3, "prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}
        return AgentResult(role=task.role, base_version=base, proposal=proposal,
                           status="completed" if output is not None else "failed", usage=usage)


def ok_report(passed=True, *checks):
    return {"status": "ok", "passed": passed, "preflight": {"passed": True, "errors": []},
            "schema": {"passed": True, "errors": []}, "commonsense": list(checks),
            "hard_constraints": {"status": "evaluated", "passed": passed, "results": [passed]}}


def failing(name, flag):
    return {"name": name, "status": "evaluated", "passed": False, "flags": {flag: 1}, "messages": ["x"]}


class Checks:
    def __init__(self, *reports):
        self.reports = list(reports)
        self.plans = []

    def __call__(self, **kwargs):
        self.plans.append(kwargs["plan"])
        return self.reports[len(self.plans) - 1]


def go(tmp_path, steward, guide, driver, checks, **options):
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")
    outcome = run_team(config, CASE, steward=steward, guide=guide, driver=driver, guide_tools="guide-tools",
                       driver_tools="driver-tools", validate=checks,
                       check_environment=lambda _: {"ready": True}, **options)
    return outcome, Path(outcome["run_dir"])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_normal_run_hands_over_card_then_candidates_then_plan(tmp_path):
    steward, guide, driver = Role("steward", CARD), Role("guide", CANDIDATES), Role("driver", plan())
    outcome, path = go(tmp_path, steward, guide, driver, Checks(ok_report()))
    assert outcome["status"] == "passed" and outcome["repairs_used"] == 0
    guide_task, guide_tools = guide.tasks[0]
    driver_task, driver_tools = driver.tasks[0]
    assert guide_task.materials["card"]["hard"]["must_visit"] == ["西湖"] and guide_tools == "guide-tools"
    assert set(driver_task.materials) == {"card", "candidates"} and driver_tools == "driver-tools"
    assert driver_task.materials["candidates"]["attractions"][0]["name"] == "西湖风景名胜区"
    for name in ("card.json", "candidates/v001.json", "plans/v001.json", "issues/v001.json", "itinerary.md",
                 "steward/messages.json", "guide/messages.json", "driver/messages.json", "report.md"):
        assert (path / name).is_file(), name
    manifest = read(path / "manifest.json")
    assert manifest["mode"] == "team" and manifest["summary"]["models"]["guide"] == "fake-guide"
    assert manifest["summary"]["model_calls"] == 6 and manifest["summary"]["total_tokens"] == 60


def test_guide_issue_goes_to_guide_then_driver_and_v002_passes(tmp_path):
    steward = Role("steward", CARD)
    guide = Role("guide", CANDIDATES, NEW_CANDIDATES)
    driver = Role("driver", plan(), plan(lunch="知味观", tag="v2"))
    v1 = ok_report(False, failing("Is_restaurants_correct", "Unavailable Restruants"))
    outcome, path = go(tmp_path, steward, guide, driver, Checks(v1, ok_report()))
    assert outcome["status"] == "passed" and outcome["first_passed"] is False and outcome["repairs_used"] == 1
    stages = [item["stage"] for item in read(path / "manifest.json")["summary"]["invocations"]]
    assert stages == ["steward", "guide", "driver", "repair_1_guide", "repair_1_driver"]
    guide_repair = guide.tasks[1][0]
    assert guide_repair.base_version == 1 and "餐厅" in guide_repair.materials["repair"]["feedback"]
    driver_repair = driver.tasks[1][0]
    assert driver_repair.materials["candidates"]["restaurants"][0]["name"] == "知味观"
    assert driver_repair.materials["repair"]["plan"]["tag"] == "v1"
    assert read(path / "plans/v002.json")["tag"] == "v2" and (path / "candidates/v002.json").is_file()


def test_driver_only_issue_skips_the_guide(tmp_path):
    guide = Role("guide", CANDIDATES)
    driver = Role("driver", plan(), plan(tag="v2"))
    v1 = ok_report(False, failing("Is_time_correct", "Does not follow Chronological Order"))
    outcome, _ = go(tmp_path, Role("steward", CARD), guide, driver, Checks(v1, v1))
    assert outcome["status"] == "exhausted" and len(guide.tasks) == 1 and len(driver.tasks) == 2


def test_requirement_issue_from_the_card_triggers_repair(tmp_path):
    driver = Role("driver", plan(), plan(tag="v2"))
    card = {**CARD, "hard": {"must_visit": ["灵隐寺"]}}
    guide = Role("guide", CANDIDATES, CANDIDATES)
    hidden_only = ok_report(False)  # all visible checks pass; only the card says something is missing
    outcome, path = go(tmp_path, Role("steward", card), guide, driver, Checks(hidden_only, ok_report()))
    assert outcome["status"] == "passed" and len(guide.tasks) == 2
    assert read(path / "issues/v001.json")[0]["source"] == "requirements"


def test_stale_proposal_is_rejected(tmp_path):
    driver = Role("driver", plan(), plan(tag="v2"), stale_on=2)
    v1 = ok_report(False, failing("Is_time_correct", "Does not follow Chronological Order"))
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), driver, Checks(v1))
    assert outcome["status"] == "exhausted" and not (path / "plans/v002.json").exists()
    summary = read(path / "manifest.json")["summary"]
    assert summary["stop_reason"] == "stale_proposal"
    assert "proposal_rejected" in (path / "events.jsonl").read_text(encoding="utf-8")


def test_ungrounded_candidates_stop_before_the_driver(tmp_path):
    invented = {**CANDIDATES, "attractions": [{"name": "不存在的地方", "query_id": "q1", "info": {}}]}
    driver = Role("driver", plan())
    outcome, path = go(tmp_path, Role("steward", CARD), Role("guide", invented), driver, Checks())
    assert outcome["status"] == "failed" and driver.tasks == []
    assert read(path / "candidates/v001.json")["dropped"] == ["attractions: 不存在的地方 (name not in that query's result)"]


def test_steward_failure_is_failed_and_explained(tmp_path):
    outcome, path = go(tmp_path, Role("steward", None), Role("guide"), Role("driver"), Checks())
    assert outcome["status"] == "failed" and "steward" in (path / "report.md").read_text(encoding="utf-8")


def test_hidden_only_failure_with_satisfied_card_is_invalid(tmp_path):
    outcome, _ = go(tmp_path, Role("steward", CARD), Role("guide", CANDIDATES), Role("driver", plan()),
                    Checks(ok_report(False)))
    assert outcome["status"] == "invalid"


@pytest.mark.integration
def test_real_checks_with_scripted_team(tmp_path):
    from dataclasses import replace
    from travel_agent.config import load_config
    from travel_agent.data import load_case
    root = Path(__file__).resolve().parents[1]
    real = replace(load_config(root / "travel.toml"), runs_dir=tmp_path / "runs")
    case = load_case(real.data_root, real.split, real.uid)
    empty_day = read(root / "fixtures/empty_day.json")
    card = {**CARD, "days": 1, "people_number": 1, "hard": {}}
    outcome = run_team(real, case, steward=Role("steward", card), guide=Role("guide", CANDIDATES),
                       driver=Role("driver", empty_day, empty_day), guide_tools="g", driver_tools="d")
    assert outcome["status"] == "exhausted", outcome
    issues = read(Path(outcome["run_dir"]) / "issues/v001.json")
    assert any(issue["owner"] == "driver" and "城际交通" in issue["text"] for issue in issues)
