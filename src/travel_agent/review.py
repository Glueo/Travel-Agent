"""Step 3.6: review a team plan and hand each problem to the role that can fix it.

Two sources of problems, both user-visible (no hidden constraints):
  rules         the visible official checks (preflight, schema, eight commonsense checks),
                routed per failed flag: wrong data about a place -> guide, scheduling,
                transport and arithmetic -> driver
  requirements  the steward's requirement card checked against the plan by code:
                budget, named places, kinds of place, transport modes; plus the team rule
                that the driver may only use the guide's candidates

The review is deterministic code, not a model call: the same plan always yields the
same issues, it costs no tokens and it can be unit tested.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal

from .contracts import RequirementCard
from .feedback import CHECK_TITLES, FLAG_TEXT, MAX_MESSAGES_PER_CHECK, _clip, _preflight_text

Owner = Literal["guide", "driver"]
POI_TYPES = {"attraction": "attractions", "breakfast": "restaurants", "lunch": "restaurants",
             "dinner": "restaurants", "accommodation": "hotels"}
INTERCITY_TYPES = ("train", "airplane")

# Flags that mean "the information about a place is wrong or the place does not exist":
# the guide chose it, so the guide replaces it. Everything else is the driver's.
GUIDE_FLAGS = frozenset({
    "Unavailable attractions", "Incorrect price Information of attraction",
    "Unavailable Accommodation", "Incorrect Information of Accommodation on price or room type",
    "Unavailable Restruants", "Incorrect price Information of Restruants",
})


@dataclass(frozen=True)
class Issue:
    owner: Owner
    source: Literal["rules", "requirements", "team", "review"]
    text: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


# -- plan helpers ---------------------------------------------------------------

def activities(plan: dict[str, Any]) -> list[dict[str, Any]]:
    days = plan.get("itinerary") if isinstance(plan, dict) else None
    result = []
    for day in days if isinstance(days, list) else []:
        items = day.get("activities") if isinstance(day, dict) else None
        result += [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    return result


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def plan_total_cost(plan: dict[str, Any]) -> float:
    """Every activity's cost plus every transport segment's cost, the way the budget is judged."""
    total = 0.0
    for activity in activities(plan):
        total += _number(activity.get("cost"))
        for segment in activity.get("transports") or []:
            if isinstance(segment, dict):
                total += _number(segment.get("cost"))
    return round(total, 2)


def innercity_mode(transports: list[dict[str, Any]]) -> str | None:
    modes = [segment.get("mode") for segment in transports if isinstance(segment, dict)]
    if not modes:
        return None
    if "metro" in modes:
        return "metro"
    return modes[0] if len(set(modes)) == 1 else "mixed"


def _matches(wanted: str, name: str) -> bool:
    return wanted in name or name in wanted


# -- rules: visible checks, routed per flag -------------------------------------

def route_rule_problems(report: dict[str, Any]) -> list[Issue]:
    issues = [Issue("driver", "rules", f"【完整性】{_clip(_preflight_text(message))}")
              for message in report.get("preflight", {}).get("errors", [])]
    schema = report.get("schema")
    if isinstance(schema, dict):
        issues += [Issue("driver", "rules", f"【格式】{error.get('path', '/')}：{_clip(error.get('message', ''))}")
                   for error in schema.get("errors", [])]
    for item in report.get("commonsense", []):
        if item.get("passed") or item.get("status") == "not_evaluated":
            continue
        title = CHECK_TITLES.get(item.get("name"), item.get("name", "核查"))
        details = " | ".join(_clip(message) for message in item.get("messages", [])[:MAX_MESSAGES_PER_CHECK])
        suffix = f"。官方核查原文：{details}" if details else ""
        failed = [flag for flag, value in item.get("flags", {}).items() if value]
        by_owner: dict[Owner, list[str]] = {}
        for flag in failed:
            by_owner.setdefault("guide" if flag in GUIDE_FLAGS else "driver", []).append(FLAG_TEXT.get(flag, flag))
        if not by_owner:  # evaluated with an error, or failed without flags
            by_owner["driver"] = ["核查未通过，请检查该类活动的字段"]
        for owner, reasons in by_owner.items():
            issues.append(Issue(owner, "rules", f"【{title}】" + "；".join(reasons) + suffix))
    return issues


# -- requirements: the card, checked by code ------------------------------------

def _candidate_names(candidates: dict[str, Any], group: str) -> list[str]:
    return [item["name"] for item in candidates.get(group, []) if isinstance(item, dict) and item.get("name")]


def _candidate_text(item: dict[str, Any]) -> str:
    return json.dumps(item, ensure_ascii=False)


def _need(wanted: str, label: str, group: str, plan_names: list[str], candidates: dict[str, Any],
          fits: Any = None) -> Issue | None:
    """One named or typed requirement: missing from the plan -> driver; missing from candidates -> guide."""
    fits = fits or (lambda item: _matches(wanted, item.get("name", "")))
    matching = [item for item in candidates.get(group, []) if isinstance(item, dict) and fits(item)]
    if not matching:
        return Issue("guide", "requirements", f"【需求】用户要求{label}「{wanted}」，候选清单里没有满足的，请查询后补充")
    names = {item["name"] for item in matching}
    if not any(name in names for name in plan_names):
        options = "、".join(sorted(names)[:5])
        return Issue("driver", "requirements",
                     f"【需求】用户要求{label}「{wanted}」，行程里没有安排；候选中满足的有：{options}")
    return None


def requirement_problems(plan: dict[str, Any], card: RequirementCard,
                         candidates: dict[str, Any] | None = None) -> list[Issue]:
    hard = card.hard
    candidates = candidates or {}
    items = activities(plan)
    positions = {group: [item.get("position", "") for item in items if POI_TYPES.get(item.get("type")) == group]
                 for group in ("attractions", "restaurants", "hotels")}
    issues: list[Issue] = []

    if hard.budget is not None:
        total = plan_total_cost(plan)
        if total > hard.budget:
            issues.append(Issue("driver", "requirements",
                                f"【需求】总花费 {total} 元超过预算 {hard.budget:g} 元，请换更便宜的车次、交通方式或候选"))

    checks = [(name, "去", "attractions", None) for name in hard.must_visit]
    checks += [(kind, "去这类景点：", "attractions",
                lambda item, kind=kind: kind in str(item.get("info", {}).get("type", "")))
               for kind in hard.attraction_types]
    checks += [(name, "去吃", "restaurants", None) for name in hard.must_eat]
    checks += [(food, "吃", "restaurants", lambda item, food=food: food in _candidate_text(item))
               for food in hard.cuisines]
    checks += [(feature, "住宿满足", "hotels", lambda item, feature=feature: feature in _candidate_text(item))
               for feature in hard.hotel_features]
    for wanted, label, group, fits in checks:
        if group == "hotels" and card.days <= 1:
            continue
        issue = _need(wanted, label, group, positions[group], candidates, fits)
        if issue:
            issues.append(issue)

    if hard.intercity_transport:
        wrong = {item.get("type") for item in items
                 if item.get("type") in INTERCITY_TYPES and item.get("type") != hard.intercity_transport}
        if wrong:
            issues.append(Issue("driver", "requirements",
                                f"【需求】用户要求往返乘坐 {hard.intercity_transport}，行程里用了 {sorted(wrong)}"))
    if hard.innercity_transport:
        wrong_legs = [f"{item.get('position') or item.get('start')}" for item in items
                      if innercity_mode(item.get("transports") or []) not in (None, hard.innercity_transport)]
        if wrong_legs:
            issues.append(Issue("driver", "requirements",
                                f"【需求】用户要求市内交通用 {hard.innercity_transport}，以下活动的交通段不是："
                                + "、".join(wrong_legs[:8])))
    return issues


def team_problems(plan: dict[str, Any], candidates: dict[str, Any]) -> list[Issue]:
    """The driver may use only the guide's candidates (breakfast may be at the hotel)."""
    hotels = _candidate_names(candidates, "hotels")
    outside = []
    for item in activities(plan):
        group = POI_TYPES.get(item.get("type"))
        if not group:
            continue
        allowed = _candidate_names(candidates, group) + (hotels if item.get("type") == "breakfast" else [])
        if item.get("position") not in allowed:
            outside.append(str(item.get("position")))
    if not outside:
        return []
    return [Issue("driver", "team", "【分工】以下地点不在导游的候选清单里，请换成候选中的地点："
                  + "、".join(sorted(set(outside))[:8]))]


def review(plan: dict[str, Any], report: dict[str, Any], card: RequirementCard,
           candidates: dict[str, Any]) -> list[Issue]:
    """All visible problems of one team plan, each with the role that should fix it."""
    issues = route_rule_problems(report)
    if report.get("schema", {}).get("passed", True):  # a broken structure makes the rest noise
        issues += requirement_problems(plan, card, candidates) + team_problems(plan, candidates)
    return issues


def render_issues(issues: Iterable[Issue]) -> str:
    return "\n".join(f"{number}. {issue.text}" for number, issue in enumerate(issues, 1))
