import importlib.util


def test_preflight_rejects_empty_days_even_when_official_schema_accepts_them():
    assert importlib.util.find_spec("travel_agent.validation") is not None, "preflight module missing"
    from travel_agent.validation import preflight_plan
    report = preflight_plan(
        {"people_number": 1, "start_city": "上海", "target_city": "杭州", "itinerary": [{"day": 1, "activities": []}]},
        {"start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 1},
    )
    assert report["passed"] is False
    assert any("activities" in error for error in report["errors"])


def test_preflight_checks_case_identity_and_day_numbers():
    from travel_agent.validation import preflight_plan
    plan = {
        "people_number": 2, "start_city": "上海", "target_city": "苏州",
        "itinerary": [{"day": 2, "activities": [{"type": "lunch"}]}],
    }
    report = preflight_plan(plan, {"start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 1})
    assert report["passed"] is False
    assert any("target_city" in error for error in report["errors"])
    assert any("people_number" in error for error in report["errors"])
    assert any("day" in error for error in report["errors"])
