"""Turn `goto` route estimates into plan-ready `transports` segments.

`goto` reports, per segment, a unit fare in its `cost` field. A plan needs the official
billing fields instead (checked by ChinaTravel's commonsense verifier):

    walk   price = goto cost (0)          cost = 0
    metro  price = goto cost (per ticket) tickets = people          cost = price * tickets
    taxi   price = goto cost (per car)    cars = ceil(people / 4)   cost = price * cars

The 4-people-per-car rule follows the official NeSy agent
(`chinatravel/agent/nesy_agent/nesy_agent.py`: cars = int((people - 1) / 4) + 1);
the verifier itself only checks cost = price * cars.
"""

from __future__ import annotations

from typing import Any

SEATS_PER_TAXI = 4
SEGMENT_FIELDS = ("start", "end", "mode", "start_time", "end_time", "cost", "distance")
MODES = frozenset({"walk", "metro", "taxi"})


def cars_for(people: int) -> int:
    """Taxis needed for a party: 1–4 people → 1 car, 5–8 → 2, and so on."""
    _check_people(people)
    return (people - 1) // SEATS_PER_TAXI + 1


def to_plan_segment(segment: dict[str, Any], people: int) -> dict[str, Any]:
    """Convert one goto segment; the input dict is left unchanged."""
    _check_people(people)
    if not isinstance(segment, dict):
        raise ValueError("goto segment must be an object")
    missing = [key for key in SEGMENT_FIELDS if key not in segment]
    if missing:
        raise ValueError(f"goto segment is missing {missing}")
    mode = segment["mode"]
    if mode not in MODES:
        raise ValueError(f"unsupported transport mode: {mode!r}")
    unit = segment["cost"]
    if isinstance(unit, bool) or not isinstance(unit, (int, float)) or unit < 0:
        raise ValueError(f"goto cost must be a non-negative number, got {unit!r}")

    result = {key: segment[key] for key in ("start", "end", "mode", "start_time", "end_time", "distance")}
    result["price"] = unit
    if mode == "walk":
        result["cost"] = 0
    elif mode == "metro":
        result["tickets"] = people
        result["cost"] = round(unit * people, 2)
    else:  # taxi
        result["cars"] = cars_for(people)
        result["cost"] = round(unit * result["cars"], 2)
    return result


def goto_to_transports(segments: list[dict[str, Any]] | Any, people: int) -> list[dict[str, Any]]:
    """Convert a whole goto result (`data` list). Same start and end gives an empty list."""
    if not isinstance(segments, list):
        # goto answers with a string such as "No solution" when no route exists.
        raise ValueError(f"goto returned no route: {segments!r}")
    return [to_plan_segment(segment, people) for segment in segments]


def transports_cost(transports: list[dict[str, Any]]) -> float:
    """Total money spent on a list of plan transport segments."""
    return round(sum(segment.get("cost", 0) for segment in transports), 2)


def _check_people(people: int) -> None:
    if type(people) is not int or people <= 0:
        raise ValueError(f"people must be a positive integer, got {people!r}")
