"""Step 3.6: issues from visible checks and the requirement card, each with an owner."""

from travel_agent.contracts import RequirementCard
from travel_agent.review import (plan_total_cost, requirement_problems, review, route_rule_problems,
                                 team_problems)

CANDIDATES = {
    "attractions": [{"name": "西湖风景名胜区", "query_id": "q1", "info": {"type": "自然风光"}},
                    {"name": "浙江省博物馆", "query_id": "q1", "info": {"type": "博物馆/纪念馆"}}],
    "restaurants": [{"name": "楼外楼", "query_id": "q2", "info": {"cuisine": "杭帮菜", "recommendedfood": "西湖醋鱼"}}],
    "hotels": [{"name": "湖景酒店", "query_id": "q3", "info": {"featurehoteltype": "湖景房"}}],
}
TAXI = [{"start": "a", "end": "b", "mode": "taxi", "start_time": "09:00", "end_time": "09:20", "price": 30,
         "cars": 1, "cost": 30}]
METRO = [{"mode": "walk", "cost": 0}, {"mode": "metro", "cost": 8, "tickets": 2}, {"mode": "walk", "cost": 0}]


def plan(transports=TAXI, train="train", attraction="西湖风景名胜区", lunch="楼外楼"):
    return {"people_number": 2, "start_city": "上海", "target_city": "杭州", "itinerary": [{"day": 1, "activities": [
        {"type": train, "start": "上海站", "end": "杭州东站", "price": 70, "tickets": 2, "cost": 140, "transports": []},
        {"type": "attraction", "position": attraction, "price": 0, "tickets": 2, "cost": 0, "transports": transports},
        {"type": "lunch", "position": lunch, "price": 150, "cost": 300, "transports": []},
        {"type": "breakfast", "position": "湖景酒店", "price": 0, "cost": 0, "transports": []},
    ]}]}


def card(**hard):
    return RequirementCard.from_dict({"start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 2,
                                      "hard": hard, "preferences": {}})


def failed(name, *flags, messages=("detail",)):
    return {"name": name, "status": "evaluated", "passed": False, "flags": {flag: 1 for flag in flags},
            "messages": list(messages)}


def report(*checks, preflight=()):
    return {"status": "ok", "passed": False, "preflight": {"passed": not preflight, "errors": list(preflight)},
            "schema": {"passed": True, "errors": []}, "commonsense": list(checks)}


def test_total_cost_adds_activities_and_transport():
    assert plan_total_cost(plan()) == 140 + 0 + 300 + 30


def test_transport_and_time_go_to_driver_wrong_places_to_guide():
    issues = route_rule_problems(report(
        failed("Is_transport_correct", "Inccorrect cost information of Inner-City Transport"),
        failed("Is_attractions_correct", "Unavailable attractions", "Visiting attraction in their closed time"),
        failed("Is_restaurants_correct", "Incorrect price Information of Restruants"),
        preflight=["day 1 must have its sequential day number"]))
    owners = [(issue.owner, issue.text[:8]) for issue in issues]
    assert ("driver", "【完整性】第 1") in owners
    assert any(o == "driver" and t.startswith("【市内交通】") for o, t in owners)
    assert any(o == "guide" and t.startswith("【景点】") for o, t in owners)       # unavailable attraction
    assert any(o == "driver" and t.startswith("【景点】") for o, t in owners)      # closed time
    assert any(o == "guide" and t.startswith("【餐厅】") for o, t in owners)


def test_budget_over_goes_to_driver():
    issues = requirement_problems(plan(), card(budget=400), CANDIDATES)
    assert len(issues) == 1 and issues[0].owner == "driver" and "470" in issues[0].text


def test_named_place_missing_from_candidates_goes_to_guide_missing_from_plan_to_driver():
    issues = requirement_problems(plan(), card(must_visit=["灵隐寺"], attraction_types=["博物馆"]), CANDIDATES)
    assert [issue.owner for issue in issues] == ["guide", "driver"]
    assert "灵隐寺" in issues[0].text and "浙江省博物馆" in issues[1].text


def test_satisfied_requirements_give_no_issue():
    assert requirement_problems(plan(), card(budget=1000, must_visit=["西湖"], cuisines=["西湖醋鱼"],
                                             intercity_transport="train", innercity_transport="taxi"),
                                CANDIDATES) == []


def test_transport_modes_are_checked():
    issues = requirement_problems(plan(transports=METRO, train="airplane"),
                                  card(intercity_transport="train", innercity_transport="taxi"), CANDIDATES)
    assert len(issues) == 2 and all(issue.owner == "driver" for issue in issues)


def test_places_outside_candidates_are_a_team_problem_but_hotel_breakfast_is_fine():
    assert team_problems(plan(), CANDIDATES) == []
    issues = team_problems(plan(lunch="路边小店"), CANDIDATES)
    assert len(issues) == 1 and "路边小店" in issues[0].text and issues[0].owner == "driver"


def test_schema_failure_skips_requirement_noise():
    broken = {**report(), "schema": {"passed": False, "errors": [{"path": "/", "message": "bad"}]}}
    issues = review(plan(lunch="路边小店"), broken, card(budget=1), CANDIDATES)
    assert [issue.source for issue in issues] == ["rules"]
