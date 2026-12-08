import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
UPSTREAM = Path(__file__).resolve().parents[2] / "data/upstream/ChinaTravel/ChinaTravel-main"


def test_official_report_keeps_schema_and_constraint_results_separate(tmp_path):
    assert importlib.util.find_spec("travel_agent.official") is not None, "official adapter missing"
    from travel_agent.data import load_case
    from travel_agent.official import validate_plan

    case = load_case(Path(__file__).resolve().parents[2] / "data", "easy", "e20241028160248698752")
    plan = {
        "people_number": 1, "start_city": "上海", "target_city": "杭州",
        "itinerary": [{"day": 1, "activities": []}],
    }
    report = validate_plan(
        upstream_root=UPSTREAM,
        query=case.planner.to_dict(), constraints=list(case.constraints), plan=plan,
    )
    assert report["status"] == "ok"
    assert report["schema"]["passed"] is True
    assert report["hard_constraints"]["passed"] is True
    assert len(report["commonsense"]) == 8
    assert report["preflight"]["passed"] is False
    assert any(not item["passed"] for item in report["commonsense"])
    assert report["passed"] is False


def test_invalid_schema_is_explained(tmp_path):
    from pathlib import Path
    from travel_agent.official import validate_plan
    report = validate_plan(
        upstream_root=Path(__file__).resolve().parents[2] / "data/upstream/ChinaTravel/ChinaTravel-main",
        query={"start_city": "上海", "target_city": "杭州"}, constraints=["result=True"],
        plan={"itinerary": "wrong"},
    )
    assert report["status"] == "ok"
    assert report["schema"]["passed"] is False
    assert report["schema"]["errors"]
    assert report["passed"] is False


def test_empty_constraints_never_claim_benchmark_success():
    from travel_agent.official import validate_plan
    report = validate_plan(
        upstream_root=UPSTREAM, query={}, constraints=[],
        plan={"people_number": 1, "start_city": "上海", "target_city": "杭州", "itinerary": []},
    )
    assert report["hard_constraints"]["passed"] is False
    assert report["hard_constraints"]["status"] == "not_evaluated"
    assert report["passed"] is False


def test_real_inventory_price_passes_and_wrong_price_fails():
    from travel_agent.official import validate_plan
    query = {"start_city": "上海", "target_city": "杭州", "people_number": 1, "days": 1}
    # Source: sandbox/database/attractions/hangzhou/attractions.csv, id 0.
    activity = {"type": "attraction", "position": "灵隐寺", "price": 0.0, "cost": 0.0,
                "tickets": 1, "start_time": "09:00", "end_time": "10:00", "transports": []}
    plan = {**query, "itinerary": [{"day": 1, "activities": [activity]}]}
    result = validate_plan(upstream_root=UPSTREAM, query=query, constraints=["result=(people_count(plan)==1)"], plan=plan)
    checks = {item["name"]: item for item in result["commonsense"]}
    assert checks["Is_attractions_correct"]["passed"] is True
    assert result["hard_constraints"]["results"] == [True]
    activity["price"] = activity["cost"] = 123.0
    result = validate_plan(upstream_root=UPSTREAM, query=query, constraints=["result=(people_count(plan)==2)"], plan=plan)
    checks = {item["name"]: item for item in result["commonsense"]}
    assert checks["Is_attractions_correct"]["passed"] is False
    assert result["hard_constraints"]["results"] == [False]


def test_official_repository_positive_sample_passes_full_adapter():
    from travel_agent.official import validate_plan
    # Official repository replay; these two smoke constraints are authored here.
    plan = json.loads((UPSTREAM / "chinatravel/agent/nesy_agent/example.json").read_text())
    query = {key: plan[key] for key in ("start_city", "target_city", "people_number")}
    query["days"] = len(plan["itinerary"])
    report = validate_plan(
        upstream_root=UPSTREAM, query=query, plan=plan,
        constraints=["result=(day_count(plan)==1)", "result=(people_count(plan)==1)"],
    )
    assert report["passed"] is True
    assert report["schema"]["passed"] is True
    assert len(report["commonsense"]) == 8
    assert all(check["passed"] for check in report["commonsense"])
    assert report["hard_constraints"]["results"] == [True, True]


def test_mutating_dsl_is_reported_and_cannot_pass_validation():
    from travel_agent.official import validate_plan
    plan = json.loads((UPSTREAM / "chinatravel/agent/nesy_agent/example.json").read_text())
    original = deepcopy(plan)
    query = {key: plan[key] for key in ("start_city", "target_city", "people_number")}
    report = validate_plan(
        upstream_root=UPSTREAM, query=query, plan=plan,
        constraints=['plan["people_number"]=999\nresult=True', 'result=(people_count(plan)==999)'],
    )
    assert report["hard_constraints"]["results"] == [True, True]
    assert report["hard_constraints"]["status"] == "error"
    assert report["hard_constraints"]["input_unchanged"] is False
    assert report["passed"] is False
    assert plan == original
