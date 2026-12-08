"""Step 2.1/2.2: validation report -> Chinese problem list, with and without oracle DSL."""

import copy
import json
from pathlib import Path

import pytest

from travel_agent.feedback import ORACLE_LABEL, render_feedback, user_feedback, visible_passed

REPORTS = Path(__file__).parent / "fixtures" / "reports"
CONSTRAINTS = ["result=(day_count(plan)==1)", "result=(people_count(plan)==1)", "total_cost=0\nresult=(total_cost<=1500)"]


def load(name):
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def with_failed_hidden(report):
    report = copy.deepcopy(report)
    report["hard_constraints"].update(passed=False, count=3, results=[True, False, True])
    return report


def test_empty_day_report_lists_preflight_and_intercity_problems():
    problems = user_feedback(load("empty_day"))
    assert problems[0] == "【完整性】第 1 天的 activities 必须是非空列表"
    intercity = [p for p in problems if p.startswith("【城际交通")]
    assert len(intercity) == 1
    assert "必须以去程城际交通开始" in intercity[0] and "It must contain intecity transport" in intercity[0]
    assert len(problems) == 2  # passing checks produce nothing


def test_schema_failure_lists_schema_errors_not_unevaluated_checks():
    problems = user_feedback(load("schema_failed"))
    assert any(p.startswith("【格式】/itinerary：") for p in problems)
    assert any("people_number 与用户需求不一致" in p for p in problems)
    assert not any("schema failed" in p for p in problems)


def test_passing_report_gives_no_feedback():
    report = load("all_passed")
    assert user_feedback(report) == [] and visible_passed(report)


@pytest.mark.parametrize("name", ["empty_day", "schema_failed", "all_passed"])
def test_default_mode_never_leaks_hidden_constraints(name):
    report = with_failed_hidden(load(name)) if name != "schema_failed" else load(name)
    text = render_feedback(user_feedback(report))
    for word in ("隐藏约束", "hard_logic", "result=", "day_count", ORACLE_LABEL):
        assert word not in text


def test_hidden_failure_alone_is_still_visible_pass():
    report = with_failed_hidden(load("all_passed"))
    assert visible_passed(report) and user_feedback(report) == []


def test_oracle_mode_adds_only_failed_dsl_and_is_labelled():
    report = with_failed_hidden(load("all_passed"))
    oracle = user_feedback(report, oracle=True, constraints=CONSTRAINTS)
    assert oracle != user_feedback(report)
    assert len(oracle) == 1 and ORACLE_LABEL in oracle[0] and "people_count" in oracle[0]


def test_evaluator_error_is_not_visible_pass():
    report = {"status": "timeout", "error": "timeout", "preflight": {"passed": True, "errors": []}}
    assert not visible_passed(report)
    assert user_feedback(report) == ["【核查】核查程序没有正常完成，无法给出具体问题"]


def test_render_numbers_lines():
    assert render_feedback(["a", "b"]) == "1. a\n2. b"
