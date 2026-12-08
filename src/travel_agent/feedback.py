"""Turn a validation report into a short Chinese problem list for the model (steps 2.1, 2.2).

Default ("user") mode only uses what a real user-facing checker could know:
project preflight, the official schema and the eight commonsense checks.
The benchmark's hidden constraints (hard_logic_py) never appear in it.
"oracle" mode adds each failed hidden constraint's DSL; its output is labelled
ORACLE_LABEL so experiments never mistake it for fair feedback.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

ORACLE_LABEL = "oracle verifier feedback"
USER_LABEL = "user feedback"

MAX_MESSAGES_PER_CHECK = 5
MAX_MESSAGE_CHARS = 300

CHECK_TITLES = {
    "Is_activity_grounded": "活动结构",
    "Is_intercity_transport_correct": "城际交通（火车/飞机）",
    "Is_attractions_correct": "景点",
    "Is_hotels_correct": "住宿",
    "Is_restaurants_correct": "餐厅",
    "Is_transport_correct": "市内交通",
    "Is_time_correct": "时间安排",
    "Is_space_correct": "地点衔接",
}

# Column names of the official statistics tables (typos are the official ones).
FLAG_TEXT = {
    "Invalid or ungrounded activity entity": "有活动的字段结构不对，或不是数据库里的实体",
    "Intercity transportation events must occur": "行程必须以去程城际交通开始、以返程城际交通结束",
    "Invalid Trains or Airplanes, given TrainID/FlightID, origin and destination": "车次/航班号与出发地、目的地对不上",
    "Incorrect Information of Intercity Transport on price or duration": "城际交通的票价或起止时间与查询结果不一致",
    "Incorrect Cost on Intercity Transportation": "城际交通的 cost 不等于 price × tickets",
    "Unavailable attractions": "有景点在数据库里查不到",
    "Visiting attraction in their closed time": "有景点安排在闭园时间",
    "Repeated attraction Choices": "同一个景点在行程里出现了不止一次",
    "Incorrect price Information of attraction": "景点票价与查询结果不一致",
    "Incorrect cost Information of attraction": "景点的 cost 不等于 price × tickets",
    "Unavailable Accommodation": "有酒店在数据库里查不到",
    "Incorrect Information of Accommodation on price or room type": "酒店价格或房型（床数）与查询结果不一致",
    "Incorrect cost Information of Accommodation": "住宿的 cost 不等于 price × rooms",
    "Accomondation is necessary for trips longer than one day": "超过一天的行程每晚都需要住宿",
    "Unavailable Restruants": "有餐厅在数据库里查不到",
    "Visiting Restruants in their closed time": "有餐厅安排在非营业时间",
    "Repeated Restruants Choices": "同一家餐厅在行程里出现了不止一次",
    "Incorrect price Information of Restruants": "餐厅人均价格与查询结果不一致",
    "Incorrect cost Information of Restruants": "餐饮的 cost 不等于 price × 人数",
    "Inappropriate Meal Times": "用餐时间不在规定时段（早餐 06:00–09:00，午餐 11:00–14:00，晚餐 17:00–20:00）",
    "Repeated Meal Types in One Day": "同一天里同一种餐出现了两次",
    "Unavailable Inner-City Transport": "有市内交通段查不到路线",
    "Incorrect Information of Inner-City Transporton on price, distance, and duration": "市内交通的价格、距离或时间与 goto 结果不一致",
    "Inccorrect cost information of Inner-City Transport": "市内交通的 cost 计算不对",
    "Invalid duration information of each activity": "有活动的起止时间不合理（结束不晚于开始，或时长缺失）",
    "Does not follow Chronological Order": "活动没有按时间先后排列，或前后时间重叠",
    "Invalid Transport information across positions": "相邻两个地点之间缺少交通段，或交通段的起点终点对不上",
}

PREFLIGHT_PATTERNS = [
    (re.compile(r"^(start_city|target_city|people_number) does not match the request$"),
     lambda m: f"{m.group(1)} 与用户需求不一致"),
    (re.compile(r"^people_number must be a positive integer$"), lambda m: "people_number 必须是正整数"),
    (re.compile(r"^itinerary must be a nonempty list$"), lambda m: "itinerary 必须是非空列表"),
    (re.compile(r"^itinerary length does not match days$"), lambda m: "itinerary 的天数与需求天数不一致"),
    (re.compile(r"^day (\d+) must be an object$"), lambda m: f"第 {m.group(1)} 天必须是一个对象"),
    (re.compile(r"^day (\d+) must have its sequential day number$"),
     lambda m: f"第 {m.group(1)} 天的 day 字段必须等于 {m.group(1)}"),
    (re.compile(r"^day (\d+) activities must be a nonempty list$"),
     lambda m: f"第 {m.group(1)} 天的 activities 必须是非空列表"),
    (re.compile(r"^plan must be an object$"), lambda m: "行程必须是一个 JSON 对象"),
]


def _clip(text: Any) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_MESSAGE_CHARS else text[:MAX_MESSAGE_CHARS] + "…"


def _preflight_text(message: str) -> str:
    for pattern, render in PREFLIGHT_PATTERNS:
        match = pattern.match(message)
        if match:
            return render(match)
    return message


def visible_passed(report: dict[str, Any]) -> bool:
    """Passed every check a real user-facing system could run (no hidden constraints)."""
    if report.get("status") != "ok":
        return False
    return (bool(report.get("preflight", {}).get("passed"))
            and bool(report.get("schema", {}).get("passed"))
            and all(item.get("passed") for item in report.get("commonsense", [])))


def user_feedback(
    report: dict[str, Any], *, oracle: bool = False, constraints: Iterable[str] | None = None,
) -> list[str]:
    """Chinese problem list, one item per line, for the repairing model.

    Never reads report["hard_constraints"] unless oracle=True; in oracle mode the
    caller must pass the case's constraints (the report itself keeps only booleans).
    """
    problems: list[str] = []
    for message in report.get("preflight", {}).get("errors", []):
        problems.append(f"【完整性】{_clip(_preflight_text(message))}")

    schema = report.get("schema")
    if isinstance(schema, dict):
        for error in schema.get("errors", []):
            problems.append(f"【格式】{error.get('path', '/')}：{_clip(error.get('message', ''))}")

    for item in report.get("commonsense", []):
        if item.get("passed") or item.get("status") == "not_evaluated":
            continue  # not_evaluated means the schema already failed; those errors are listed above
        title = CHECK_TITLES.get(item.get("name"), item.get("name", "核查"))
        if item.get("status") == "error":
            problems.append(f"【{title}】核查时出错，请检查该类活动的字段：{_clip(' '.join(item.get('messages', [])))}")
            continue
        reasons = [FLAG_TEXT.get(flag, flag) for flag, value in item.get("flags", {}).items() if value]
        line = f"【{title}】" + ("；".join(reasons) if reasons else "未通过")
        details = [_clip(message) for message in item.get("messages", [])[:MAX_MESSAGES_PER_CHECK]]
        if details:
            line += "。官方核查原文：" + " | ".join(details)
        problems.append(line)

    if report.get("status") not in (None, "ok") and not problems:
        problems.append("【核查】核查程序没有正常完成，无法给出具体问题")

    if oracle:
        codes = list(constraints or [])
        hard = report.get("hard_constraints", {})
        results = hard.get("results", [])
        for number, code in enumerate(codes, 1):
            ok = results[number - 1] if number - 1 < len(results) else False
            if not ok:
                problems.append(f"【隐藏约束 {number}，{ORACLE_LABEL}】以下评测程序结果为 False：{_clip(code)}")
    return problems


def render_feedback(problems: list[str]) -> str:
    return "\n".join(f"{number}. {problem}" for number, problem in enumerate(problems, 1))
