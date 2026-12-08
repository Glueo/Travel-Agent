import copy
import json
from pathlib import Path

import pytest

from travel_agent.transport import cars_for, goto_to_transports, to_plan_segment, transports_cost

UPSTREAM = Path(__file__).resolve().parents[2] / "data/upstream/ChinaTravel/ChinaTravel-main"

# Shapes copied from real goto output (walk from the 2026-11-14 smoke run; metro/taxi from the official example).
WALK = {"start": "苏州站", "end": "拙政园", "mode": "walk", "start_time": "09:00", "end_time": "09:28",
        "cost": 0.0, "distance": 2.37}
METRO = {"start": "南京站-地铁站", "end": "夫子庙-地铁站", "mode": "metro", "start_time": "02:17",
         "end_time": "02:31", "cost": 3, "distance": 7.25}
TAXI = {"start": "夫子庙", "end": "夫子庙秦淮风光带", "mode": "taxi", "start_time": "04:07",
        "end_time": "04:07", "cost": 11.0, "distance": 0.1}


@pytest.mark.parametrize("people, cars", [(1, 1), (4, 1), (5, 2), (8, 2), (9, 3)])
def test_four_people_per_taxi(people, cars):
    assert cars_for(people) == cars


@pytest.mark.parametrize("people", [1, 5])
def test_walk_is_free(people):
    segment = to_plan_segment(WALK, people)
    assert segment["price"] == 0.0 and segment["cost"] == 0
    assert "tickets" not in segment and "cars" not in segment


@pytest.mark.parametrize("people, cost", [(1, 3), (5, 15)])
def test_metro_buys_one_ticket_per_person(people, cost):
    segment = to_plan_segment(METRO, people)
    assert (segment["price"], segment["tickets"], segment["cost"]) == (3, people, cost)


@pytest.mark.parametrize("people, cars, cost", [(1, 1, 11.0), (5, 2, 22.0)])
def test_taxi_pays_per_car(people, cars, cost):
    segment = to_plan_segment(TAXI, people)
    assert (segment["price"], segment["cars"], segment["cost"]) == (11.0, cars, cost)


def test_route_fields_are_copied_and_input_untouched():
    original = copy.deepcopy(METRO)
    segment = to_plan_segment(METRO, 2)
    assert METRO == original
    for key in ("start", "end", "mode", "start_time", "end_time", "distance"):
        assert segment[key] == METRO[key]


def test_whole_route_and_total_cost():
    transports = goto_to_transports([WALK, METRO, WALK], 2)
    assert [t["mode"] for t in transports] == ["walk", "metro", "walk"]
    assert transports_cost(transports) == 6


def test_same_place_needs_no_transport():
    assert goto_to_transports([], 3) == []


@pytest.mark.parametrize("bad", ["No solution", None])
def test_no_route_is_an_error(bad):
    with pytest.raises(ValueError, match="no route"):
        goto_to_transports(bad, 1)


@pytest.mark.parametrize("people", [0, -1, 1.5, True, "2"])
def test_people_must_be_positive_integer(people):
    with pytest.raises(ValueError, match="people"):
        to_plan_segment(WALK, people)


def test_unknown_mode_and_missing_fields_are_rejected():
    with pytest.raises(ValueError, match="mode"):
        to_plan_segment({**WALK, "mode": "bike"}, 1)
    with pytest.raises(ValueError, match="missing"):
        to_plan_segment({k: v for k, v in WALK.items() if k != "distance"}, 1)


def transport_schema():
    schema = json.loads((UPSTREAM / "chinatravel/evaluation/output_schema.json").read_text(encoding="utf-8"))
    activity = schema["properties"]["itinerary"]["items"]["properties"]["activities"]["items"]
    return activity["properties"]["transports"]


@pytest.mark.integration
@pytest.mark.parametrize("people", [1, 5])
def test_converted_segments_pass_official_schema(people):
    from jsonschema import Draft7Validator
    validator = Draft7Validator(transport_schema())
    transports = goto_to_transports([WALK, METRO, TAXI], people)
    assert list(validator.iter_errors(transports)) == []


@pytest.mark.integration
def test_real_metro_route_converts():
    from travel_agent.tools import ToolService
    result = ToolService(UPSTREAM, role="driver").call(
        "goto", {"city": "苏州", "start": "苏州站", "end": "拙政园", "start_time": "09:00", "transport_type": "metro"})
    assert result["status"] == "ok"
    transports = goto_to_transports(result["data"], 3)
    metro = [t for t in transports if t["mode"] == "metro"]
    assert metro and all(t["tickets"] == 3 and t["cost"] == t["price"] * 3 for t in metro)
