"""Step 4.4: a plan JSON as a readable Chinese itinerary (Markdown), written as itinerary.md."""

from __future__ import annotations

from typing import Any

from .review import activities, plan_total_cost

TYPE_NAMES = {"train": "火车", "airplane": "飞机", "attraction": "景点", "breakfast": "早餐",
              "lunch": "午餐", "dinner": "晚餐", "accommodation": "住宿"}
MODE_NAMES = {"walk": "步行", "metro": "地铁", "taxi": "打车"}


def _money(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{value:g}"


def _where(activity: dict[str, Any]) -> str:
    if activity.get("type") in ("train", "airplane"):
        number = activity.get("TrainID") or activity.get("FlightID") or ""
        return f"{number} {activity.get('start', '')} → {activity.get('end', '')}".strip()
    return str(activity.get("position", ""))


def _transport(transports: Any) -> tuple[str, float]:
    if not isinstance(transports, list) or not transports:
        return "", 0.0
    legs, cost = [], 0.0
    for segment in transports:
        if not isinstance(segment, dict):
            continue
        legs.append(MODE_NAMES.get(segment.get("mode"), str(segment.get("mode"))))
        value = segment.get("cost")
        cost += value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0
    start = transports[0].get("start_time", "") if isinstance(transports[0], dict) else ""
    return f"{start} 出发，{'→'.join(legs)}，{cost:g} 元", cost


def render_itinerary(plan: dict[str, Any]) -> str:
    days = plan.get("itinerary") if isinstance(plan, dict) else None
    lines = [f"# 行程：{plan.get('start_city', '?')} → {plan.get('target_city', '?')}"
             f"（{plan.get('people_number', '?')} 人，{len(days) if isinstance(days, list) else '?'} 天）", ""]
    for day in days if isinstance(days, list) else []:
        if not isinstance(day, dict):
            continue
        lines += [f"## 第 {day.get('day', '?')} 天", "",
                  "| 时间 | 类型 | 地点 / 车次 | 前往方式 | 活动费用（元） |", "|---|---|---|---|---|"]
        for activity in day.get("activities") or []:
            if not isinstance(activity, dict):
                continue
            how, _ = _transport(activity.get("transports"))
            time = f"{activity.get('start_time', '')}–{activity.get('end_time', '')}"
            lines.append(f"| {time} | {TYPE_NAMES.get(activity.get('type'), activity.get('type'))} | "
                         f"{_where(activity)} | {how or '—'} | {_money(activity.get('cost'))} |")
        lines.append("")
    transport_total = sum(_transport(activity.get("transports"))[1] for activity in activities(plan))
    lines += [f"**费用合计：{plan_total_cost(plan):g} 元**（其中市内交通 {transport_total:g} 元）", ""]
    return "\n".join(lines)
