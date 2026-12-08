"""Stage 7.7: lessons learned from development runs (Cat Café lessons 10 and 14; plan step 6.4).

Cat Café turns mistakes into memory in three moves, and refuses shortcuts on each:
  1. a fixed 7-slot lesson (坑 / 根因 / 触发条件 / 修复 / 防护 / 来源锚点 / 原理), because
     "注意不要……" is not a guard; every lesson needs a source anchor
  2. a promotion pipeline: a lesson is a candidate first and becomes truth only after
     review (captured -> approved -> materialized); old knowledge can be retired
  3. only promoted knowledge flows back into the cats' context

Ours:
  collect   read the visible problems of finished development runs (issues/, feedback/,
            self_checks/), group the ones that recur, and write each group as a draft
            7-slot lesson with its run directories as anchors; the hidden constraints are
            never read, and a run whose case is not in the allowed list is refused
  approve / archive   a person promotes or retires a lesson (status field)
  freeze    lock the file with a hash; after that it may not change
  appendix  the approved lessons as a short reminder for the driver's prompt; only from a
            frozen file, and `check_no_leak` refuses to use it on cases it was learned from

So the evaluation set can never teach the prompt: lessons come only from development
runs, and a frozen file whose sources overlap the cases being run is rejected.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

STATUSES = ("draft", "approved", "archived")
SLOTS = ("坑", "根因", "触发条件", "修复", "防护", "来源锚点", "原理")

# What we know about each family of visible problem: (root cause, the executable guard).
KNOWLEDGE = {
    "时间安排": ("排时间时没有逐项对照营业时间、三餐时段和交通到达时间",
             "交出前调用 check_plan；规则技能 time（load_skill time）"),
    "地点衔接": ("相邻两项地点不同却没有用 goto 连接，或起终点没对上上一项",
             "check_plan 会报出；规则技能 transport"),
    "市内交通": ("交通段没有原样照抄 goto 结果，或自己改了字段",
             "check_plan；规则技能 transport"),
    "城际交通（火车/飞机）": ("车次、票价或起止时间没有照抄查询结果，或首尾不是城际交通",
                     "check_plan；规则技能 structure 和 money"),
    "景点": ("景点不在数据库、价格没照抄、闭园时段或重复安排", "check_plan；候选溯源（ground_candidates）"),
    "餐厅": ("餐厅营业时间、人均价或三餐时段不对，或重复", "check_plan；规则技能 time 和 money"),
    "住宿": ("多天行程缺住宿，或房型、价格、间数算错", "check_plan；规则技能 hotel 和 money"),
    "活动结构": ("活动字段不全或类型写错", "check_plan；输出格式骨架"),
    "需求": ("需求卡里的硬要求（点名地点、交通方式、预算）在排程时被漏掉", "check_plan 的需求卡核对（review.requirement_problems）"),
    "分工": ("司机用了候选清单以外的地点", "check_plan 的分工核对（review.team_problems）；需要新地点时 ask 导游"),
    "交叉审查": ("行程和用户原话的某句话对不上", "交叉审查（crossreview.py）"),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def problem_key(text: str) -> tuple[str, str]:
    """(family, normalised pattern): names, numbers and the official quote are removed."""
    head = text.split("。官方核查原文")[0]
    match = re.match(r"【([^】]+)】", head)
    family = match.group(1) if match else "其他"
    pattern = re.sub(r"「[^」]*」|“[^”]*”", "「…」", head)
    pattern = re.sub(r"\d+(?:\.\d+)?", "N", pattern)
    pattern = re.sub(r"(：|候选中满足的有：|以下[^：]*：).*$", r"\1…", pattern)
    return family, pattern[:120]


def _problems_in(run: Path) -> list[tuple[str, str]]:
    """(text, anchor) for every visible problem a run recorded."""
    found: list[tuple[str, str]] = []
    for path in sorted(run.glob("issues/v*.json")):
        for item in json.loads(path.read_text(encoding="utf-8")):
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                found.append((item["text"], f"{run.name}/{path.relative_to(run).as_posix()}"))
    for folder in ("feedback", "self_checks"):
        for path in sorted(run.glob(f"{folder}/*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            for text in data.get("problems", []) if isinstance(data, dict) else []:
                if isinstance(text, str):
                    found.append((text, f"{run.name}/{path.relative_to(run).as_posix()}"))
    return found


def _run_dirs(sources: Iterable[Path]) -> list[Path]:
    runs: list[Path] = []
    for source in sources:
        source = Path(source)
        if (source / "manifest.json").is_file():
            runs.append(source)
        elif (source / "summary.json").is_file():  # a batch folder: follow its rows
            rows = json.loads((source / "summary.json").read_text(encoding="utf-8")).get("rows", [])
            runs += [Path(row["run_dir"]) for row in rows if row.get("run_dir") and Path(row["run_dir"]).is_dir()]
        else:
            raise ValueError(f"{source} is neither a run directory nor a batch folder")
    return list(dict.fromkeys(runs))


def collect(sources: Iterable[Path], allowed: Iterable[dict[str, str]], *, min_count: int = 2,
            existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Group recurring visible problems of development runs into draft lessons."""
    allowed_uids = {item["uid"] for item in allowed}
    groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {"count": 0, "uids": set(), "anchors": [],
                                                                          "example": ""})
    used: set[str] = set()
    for run in _run_dirs(sources):
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        uid = (manifest.get("summary") or {}).get("uid")
        if uid not in allowed_uids:
            raise ValueError(f"{run.name} is for case {uid!r}, which is not in the allowed (development) list; "
                             "lessons may only come from development runs")
        used.add(uid)
        for text, anchor in _problems_in(run):
            group = groups[problem_key(text)]
            group["count"] += 1
            group["uids"].add(uid)
            if len(group["anchors"]) < 5:
                group["anchors"].append(anchor)
            group["example"] = group["example"] or text.split("。官方核查原文")[0]
    store = existing or {"version": 0, "frozen": False, "lessons": [], "sources": []}
    if store.get("frozen"):
        raise ValueError("the lessons file is frozen; collect into a new file")
    known = {lesson["pattern"]: lesson for lesson in store["lessons"]}
    number = len(store["lessons"])
    for (family, pattern), group in sorted(groups.items(), key=lambda item: -item[1]["count"]):
        if group["count"] < min_count:
            continue
        cause, guard = KNOWLEDGE.get(family, ("（待人工补充）", "check_plan"))
        slots = {
            "坑": group["example"],
            "根因": cause,
            "触发条件": f"开发集里出现 {group['count']} 次，涉及 {len(group['uids'])} 个样本",
            "修复": "按问题清单修改后整份行程复核（修复循环）",
            "防护": guard,
            "来源锚点": group["anchors"],
            "原理": "",
        }
        if pattern in known:
            known[pattern]["slots"]["触发条件"] = slots["触发条件"]
            known[pattern]["slots"]["来源锚点"] = slots["来源锚点"]
            continue
        number += 1
        store["lessons"].append({"id": f"LL-{number:03d}", "status": "draft", "family": family,
                                 "pattern": pattern, "slots": slots, "captured_at": _now()})
    store["sources"] = sorted(set(store.get("sources", [])) | used)
    store["version"] = store.get("version", 0) + 1
    return store


def set_status(store: dict[str, Any], lesson_id: str, status: str) -> dict[str, Any]:
    if store.get("frozen"):
        raise ValueError("the lessons file is frozen; it cannot change any more")
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    for lesson in store["lessons"]:
        if lesson["id"] == lesson_id:
            lesson["status"] = status
            lesson[f"{status}_at"] = _now()
            return lesson
    raise ValueError(f"no lesson {lesson_id}")


def content_hash(store: dict[str, Any]) -> str:
    body = {key: store[key] for key in ("lessons", "sources") if key in store}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def freeze(store: dict[str, Any]) -> dict[str, Any]:
    if store.get("frozen"):
        raise ValueError("already frozen")
    if not any(lesson["status"] == "approved" for lesson in store["lessons"]):
        raise ValueError("approve at least one lesson before freezing")
    store.update(frozen=True, frozen_at=_now(), frozen_hash=content_hash(store))
    return store


def verify(store: dict[str, Any]) -> None:
    if not store.get("frozen"):
        raise ValueError("lessons must be frozen before they are used in a run (travel lessons freeze)")
    if store.get("frozen_hash") != content_hash(store):
        raise ValueError("the lessons file changed after it was frozen")


def check_no_leak(store: dict[str, Any], cases: Iterable[dict[str, str]]) -> None:
    """Refuse to run lessons on the cases they were learned from."""
    overlap = sorted(set(store.get("sources", [])) & {item["uid"] for item in cases})
    if overlap:
        raise ValueError(f"lessons were learned from {len(overlap)} of these cases (e.g. {overlap[0]}); "
                         "they may not be used to evaluate them")


def appendix(store: dict[str, Any], *, limit: int = 8) -> str:
    verify(store)
    approved = [lesson for lesson in store["lessons"] if lesson["status"] == "approved"][:limit]
    if not approved:
        return ""
    lines = ["经验提醒（来自开发样本里反复出现的问题，只作提醒，规则以系统说明为准）："]
    for lesson in approved:
        slots = lesson["slots"]
        lines.append(f"- {lesson['id']} 坑：{slots['坑']}；防护：{slots['防护']}")
    return "\n".join(lines)


def load(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {"version": 0, "frozen": False, "lessons": [], "sources": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save(store: dict[str, Any], path: Path) -> None:
    Path(path).write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
