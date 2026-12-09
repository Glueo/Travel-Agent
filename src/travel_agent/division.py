"""Strict roles, part 2: a division of labour where every role has real work (approach G).

Measured in the first real runs: the driver did nearly everything (trains, every goto between two
stops, every price × people, the whole JSON) while the steward and the guide mostly waited. Cat
Café's answer to "one cat does all the work" is to give each cat the part it knows best and let
code do whatever is deterministic. So:

  guide    share_day_outline   which attractions and meals on which day, in what order and roughly
                               when (the guide knows opening hours and where things are)
  steward  choose_hotel        the hotel, picked from the guide's candidates against the budget
  driver   fill_routes         the driver writes order and times; the program calls goto between every
                               two stops, fills transports and every cost field, and keeps the result
                               as a draft, so check_plan / propose_plan need not resend the whole JSON

Everything here is plain code: no model call, nothing invented.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from .transport import goto_to_transports

MEALS = ("breakfast", "lunch", "dinner")
INTERCITY = ("train", "airplane")
GROUP_OF = {"attraction": "attractions", "accommodation": "hotels", **{meal: "restaurants" for meal in MEALS}}

_ITEM = {"type": "object", "properties": {
    "type": {"type": "string", "enum": ["attraction", *MEALS, "accommodation"]},
    "name": {"type": "string", "description": "候选清单里的名字，一字不差"},
    "start_time": {"type": "string", "description": "HH:MM，大致开始时间"},
    "end_time": {"type": "string", "description": "HH:MM，大致结束时间"},
    "note": {"type": "string"}}, "required": ["type", "name"]}
OUTLINE_TOOL = {
    "name": "share_day_outline",
    "description": ("（导游专用）把每天的游览骨架贴到群里：每天按顺序列出景点、三餐、住宿（只能用候选清单里的名字），"
                    "带大致时段，按营业时间排好。司机会照着骨架对上车次和路线。可以多次调用，后一次覆盖前一次。"),
    "inputSchema": {"type": "object", "properties": {
        "days": {"type": "array", "items": {"type": "object", "properties": {
            "day": {"type": "integer", "minimum": 1}, "items": {"type": "array", "items": _ITEM}},
            "required": ["day", "items"]}},
        "note": {"type": "string", "description": "一句话说明排法，例如第一天上午到得晚所以只排一个景点"},
    }, "required": ["days"]},
    "paging": False,
}
HOTEL_TOOL = {
    "name": "choose_hotel",
    "description": ("（管家专用）从候选清单的酒店里按预算选定住宿并贴到群里，司机会照用。"
                    "选之前看一眼住宿预算和每晚价格。"),
    "inputSchema": {"type": "object", "properties": {
        "name": {"type": "string", "description": "候选清单里的酒店名，一字不差"},
        "reason": {"type": "string", "description": "一句话：为什么选它（价格、位置、房型）"},
    }, "required": ["name"]},
    "paging": False,
}
FILL_TOOL = {
    "name": "fill_routes",
    "description": ("（司机专用）把你排好顺序和时间的行程交给程序补全：程序在每两个相邻地点之间调用 goto 填好 transports，"
                    "并按规则算好每一项的 tickets / rooms / cost（单价不写时从候选清单取）。结果存成你的草稿；"
                    "之后 check_plan、propose_plan 可以省略 plan，直接用这份草稿。活动里只需写 type、position"
                    "（火车写 TrainID/start/end）、start_time、end_time、price，transports 留空即可。"),
    "inputSchema": {"type": "object", "properties": {
        "plan": {"type": "object", "description": "行程 JSON（transports 和 cost 可以不写）"},
        "transport_type": {"type": "string", "enum": ["metro", "taxi", "walk"],
                           "description": "市内交通方式；不写就用需求卡里的要求，没有要求用 taxi"},
    }, "required": ["plan"]},
    "paging": False,
}
DIVISION_TOOLS = {"guide": (OUTLINE_TOOL,), "steward": (HOTEL_TOOL,), "driver": (FILL_TOOL,)}
DIVISION_TOOL_NAMES = frozenset(tool["name"] for tools in DIVISION_TOOLS.values() for tool in tools)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def candidate_index(candidates: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, dict[str, Any]]]:
    return {group: {item["name"]: item.get("info") or {} for item in items if isinstance(item, dict)}
            for group, items in candidates.items()}


def check_outline(days: Any, candidates: dict[str, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep the outline items whose names are in the candidate list; say what was dropped and why."""
    if not isinstance(days, list) or not days:
        raise ValueError("days 要是非空列表")
    index = candidate_index(candidates)
    kept, dropped = [], []
    for day in days:
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            raise ValueError("每一天要有 day 和 items 列表")
        items = []
        for item in day["items"]:
            if not isinstance(item, dict):
                continue
            group = GROUP_OF.get(item.get("type"))
            name = str(item.get("name") or "").strip()
            if group is None or name not in index.get(group, {}):
                dropped.append(f"第 {day.get('day')} 天 {name or '（无名）'}：不在候选清单的{group or '可用类型'}里")
                continue
            items.append({key: item[key] for key in ("type", "name", "start_time", "end_time", "note") if item.get(key)})
        kept.append({"day": day.get("day"), "items": items})
    return kept, dropped


def render_outline(days: list[dict[str, Any]]) -> list[str]:
    label = {"attraction": "景点", "breakfast": "早餐", "lunch": "午餐", "dinner": "晚餐", "accommodation": "住宿"}
    lines = []
    for day in days:
        parts = [f"{item.get('start_time', '?')}–{item.get('end_time', '?')} {label.get(item['type'], item['type'])} "
                 f"{item['name']}" for item in day["items"]]
        lines.append(f"第 {day['day']} 天：" + "；".join(parts))
    return lines


def fill_costs(plan: dict[str, Any], people: int, candidates: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Fill tickets / rooms / cost on every activity, in place, with the official billing rules."""
    index = candidate_index(candidates)
    notes = []
    for day in plan.get("itinerary") or []:
        for activity in day.get("activities") or []:
            kind = activity.get("type")
            price = _number(activity.get("price"))
            if price is None and kind in GROUP_OF:
                info = index.get(GROUP_OF[kind], {}).get(activity.get("position"), {})
                price = _number(info.get("price"))
                if price is not None:
                    activity["price"] = price
            if price is None:
                notes.append(f"第 {day.get('day')} 天 {activity.get('position') or activity.get('TrainID') or kind}：没有单价，cost 没法算")
                continue
            if kind in INTERCITY or kind == "attraction":
                activity["tickets"] = people
                activity["cost"] = round(price * people, 2)
            elif kind in MEALS:
                activity.pop("tickets", None)
                activity["cost"] = round(price * people, 2)
            elif kind == "accommodation":
                beds = _number(activity.get("room_type"))
                if beds is None:
                    info = index.get("hotels", {}).get(activity.get("position"), {})
                    beds = _number(info.get("numbed"))
                beds = int(beds) if beds and beds > 0 else 2
                activity["room_type"] = beds
                activity["rooms"] = math.ceil(people / beds)
                activity["cost"] = round(price * activity["rooms"], 2)
    return notes


def _minutes(text: Any) -> int | None:
    try:
        hours, minutes = str(text).split(":")
        return int(hours) * 60 + int(minutes)
    except (ValueError, AttributeError):
        return None


def fill_routes(plan: dict[str, Any], *, city: str, people: int, mode: str,
                goto: Callable[[dict[str, Any]], dict[str, Any]]) -> tuple[int, list[str]]:
    """Call goto between every two consecutive places, in place; returns (routes filled, problems)."""
    filled, problems = 0, []
    previous, leave_at, previous_kind = None, None, None
    for day in plan.get("itinerary") or []:
        for activity in day.get("activities") or []:
            kind = activity.get("type")
            here = activity.get("start") if kind in INTERCITY else activity.get("position")
            activity.setdefault("transports", [])
            if previous_kind == "accommodation" and _minutes(activity.get("start_time")) is not None:
                # leaving the hotel in the morning: set off 40 minutes before the first stop (not at 23:59)
                start = max(_minutes(activity["start_time"]) - 40, 7 * 60)
                leave_at = f"{start // 60:02d}:{start % 60:02d}"
            if previous and here and previous != here and leave_at:
                result = goto({"city": city, "start": previous, "end": here, "start_time": leave_at,
                               "transport_type": mode})
                if result.get("status") != "ok" and mode != "taxi":
                    result = goto({"city": city, "start": previous, "end": here, "start_time": leave_at,
                                   "transport_type": "taxi"})
                if result.get("status") != "ok":
                    problems.append(f"第 {day.get('day')} 天 {previous}→{here}：路线查不到（{result.get('error') or result.get('status')}）")
                else:
                    try:
                        activity["transports"] = goto_to_transports(result.get("data"), people)
                        filled += 1
                    except ValueError as exc:
                        problems.append(f"第 {day.get('day')} 天 {previous}→{here}：{exc}")
                    arrive = _minutes(activity["transports"][-1]["end_time"]) if activity["transports"] else None
                    start = _minutes(activity.get("start_time"))
                    if arrive is not None and start is not None and arrive > start:
                        problems.append(f"第 {day.get('day')} 天去{here}要 {activity['transports'][-1]['end_time']} 才到，"
                                        f"但活动写的 {activity.get('start_time')} 开始，请往后挪")
            elif kind not in INTERCITY:
                activity["transports"] = activity.get("transports") or []
            previous = activity.get("end") if kind in INTERCITY else here
            leave_at = activity.get("end_time")
            previous_kind = kind
    return filled, problems
