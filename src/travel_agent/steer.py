"""Experiment: the user changes a requirement in the middle of a run.

This is the case a fixed pipeline cannot handle by design. In the agentic group chat the change
arrives like any interjection from the page: urgent work for all three roles, who adjust what they
already have (the steward re-splits the budget, the guide swaps what no longer fits, the driver keeps
the trains). The workflow (fixed pipeline) has no way to take a message mid-run, so the only honest
equivalent is what a user would do: stop it and run it again with the new requirement written in.

    travel steer [--approaches agentic,workflow] [--after 60] [--workers 1]

For each case in experiments/steer_cases.json the change is checked by code on the final plan
(budget cap, hotel price cap, back at the hotel by a time, leave by a time), next to the official
checks of the original request. Rows go to runs/steer-<time>/rows.jsonl, the table to results.md.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from .config import Config
from .data import BenchmarkCase, load_case
from .review import plan_total_cost

APPROACH_NAMES = {"agentic": "agentic（中途插话）", "workflow": "workflow（停下后带着新要求重跑）"}
Runner = Callable[[Config, BenchmarkCase, threading.Event, dict[str, Any]], dict[str, Any]]


# ---------- what changed, and whether the final plan honours it ----------

def _minutes(text: Any) -> int | None:
    try:
        hours, minutes = str(text).split(":")
        return int(hours) * 60 + int(minutes)
    except (ValueError, AttributeError):
        return None


def change_met(plan: dict[str, Any] | None, change: dict[str, Any]) -> tuple[bool, str]:
    """(met, why) for one change on the final plan."""
    if not isinstance(plan, dict) or not isinstance(plan.get("itinerary"), list):
        return False, "没有最终方案"
    kind = change["kind"]
    days = plan["itinerary"]
    activities = [(day.get("day"), item) for day in days for item in (day.get("activities") or [])]
    if kind == "budget_cap":
        total = plan_total_cost(plan)
        return total <= change["value"] + 1e-6, f"总花费 {total:g} / 上限 {change['value']:g}"
    if kind == "hotel_price_cap":
        prices = [float(item.get("price") or 0) for _, item in activities if item.get("type") == "accommodation"]
        worst = max(prices, default=0.0)
        return worst <= change["value"] + 1e-6, f"住宿最高单价 {worst:g} / 上限 {change['value']:g}"
    if kind == "hotel_by":
        times = [item.get("start_time") for day, item in activities
                 if day == change["day"] and item.get("type") == "accommodation"]
        if not times:
            return False, f"第 {change['day']} 天没有住宿"
        ok = all((_minutes(t) or 24 * 60) <= _minutes(change["time"]) for t in times)
        return ok, f"第 {change['day']} 天 {times[0]} 到酒店 / 要求 {change['time']} 前"
    if kind == "leave_by":
        last = [item for item in (days[-1].get("activities") or []) if item.get("type") in ("train", "airplane")]
        if not last:
            return False, "最后一天没有返程"
        start = last[-1].get("start_time")
        return (_minutes(start) or 24 * 60) <= _minutes(change["time"]), f"返程 {start} 出发 / 要求 {change['time']} 前"
    raise ValueError(f"unknown change kind {kind!r}")


def final_plan(run_dir: str | None) -> dict[str, Any] | None:
    """The last plan a run produced: the newest judged version, else the newest proposal."""
    if not run_dir:
        return None
    folder = Path(run_dir)
    for pattern in ("plans/v*.json", "proposals/v*.json"):
        files = sorted(folder.glob(pattern))
        if files:
            data = json.loads(files[-1].read_text(encoding="utf-8"))
            return data.get("plan", data) if "itinerary" not in data else data
    return None


def amended(case: BenchmarkCase, text: str) -> BenchmarkCase:
    """The request as a user would retype it after changing their mind (hidden constraints unchanged)."""
    planner = replace(case.planner, nature_language=f"{case.planner.nature_language}\n（补充）{text}")
    return replace(case, planner=planner)


def gateway_errors(outcome: dict[str, Any]) -> int:
    """Turns that failed because of the gateway (timeouts, 401/429/5xx, broken bodies), not the agents."""
    from .batch import INFRA_ERROR
    count = 1 if INFRA_ERROR.search(str(outcome.get("error") or "")) else 0
    run_dir = outcome.get("run_dir")
    thread = Path(run_dir) / "chat" / "thread.json" if run_dir else None
    if thread and thread.is_file():
        messages = json.loads(thread.read_text(encoding="utf-8"))
        count += sum(1 for item in messages if item.get("kind") == "error" and INFRA_ERROR.search(item.get("text") or ""))
    return count


def _billed(outcome: dict[str, Any]) -> int:
    return int((outcome.get("total_tokens") or 0) - (outcome.get("cached_tokens") or 0))


# ---------- the two ways of living with the change ----------

def default_runners() -> dict[str, Runner]:
    def run_g(config: Config, case: BenchmarkCase, cancel: threading.Event, steer: dict[str, Any]) -> dict[str, Any]:
        from .chatroom import ChatSettings, chat_roles, run_chat
        settings = ChatSettings(strict_roles=True, steer_after=steer.get("after"), steer_text=steer.get("text"))
        return run_chat(config, case, **chat_roles(config), settings=settings, cancel=cancel)

    def run_d(config: Config, case: BenchmarkCase, cancel: threading.Event, steer: dict[str, Any]) -> dict[str, Any]:
        from .agents import team_roles
        from .team import run_team
        return run_team(config, case, **team_roles(config, collaborate=True), max_repairs=1, cancel=cancel)

    return {"agentic": run_g, "workflow": run_d}


def run_case(config: Config, case: BenchmarkCase, change: dict[str, Any], label: str, runner: Runner, *,
             after: float) -> dict[str, Any]:
    started = time.monotonic()
    row: dict[str, Any] = {"approach": label, "uid": case.planner.uid, "change": change["text"], "kind": change["kind"]}
    if label == "agentic":
        outcome = runner(config, case, threading.Event(), {"after": after, "text": change["text"]})
        runs = [outcome]
        steer_at = outcome.get("steer_at")
        if steer_at is None:  # finished before the change arrived: the user has to ask again
            outcome = runner(config, amended(case, change["text"]), threading.Event(), {})
            runs.append(outcome)
            steer_at = runs[0].get("elapsed_seconds") or after
        row["how"] = "中途插话" if len(runs) == 1 else "先跑完，再带着新要求重跑"
        billed_before = runs[0].get("billed_tokens_at_steer") if len(runs) == 1 else _billed(runs[0])
    else:
        cancel = threading.Event()
        timer = threading.Timer(after, cancel.set)
        timer.start()
        try:
            first = runner(config, case, cancel, {})
        finally:
            timer.cancel()
        steer_at = min(first.get("elapsed_seconds") or after, after)
        second = runner(config, amended(case, change["text"]), threading.Event(), {})
        runs, outcome = [first, second], second
        row["how"] = "停下（或跑完）后带着新要求重跑"
        billed_before = _billed(first)
    met, why = change_met(final_plan(outcome.get("run_dir")), change)
    billed = sum(_billed(item) for item in runs)
    elapsed = round(time.monotonic() - started, 1)
    row.update(change_met=met, change_detail=why, official_passed=bool(outcome.get("plan_passed")),
               both=met and bool(outcome.get("plan_passed")), status=outcome.get("status"),
               elapsed_seconds=elapsed, change_at=steer_at,
               seconds_after_change=round(elapsed - (steer_at or 0), 1),
               billed_tokens=billed, billed_after_change=billed - int(billed_before or 0),
               run_dirs=[Path(item.get("run_dir") or "").name for item in runs],
               gateway_errors=sum(gateway_errors(item) for item in runs))
    row["infra"] = row["gateway_errors"] >= 2 and not row["both"]  # lost to the gateway, not to the agents
    return row


def load_steer_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["cases"]


def run_steer(config: Config, items: list[dict[str, Any]], *, approaches: list[str], after: float = 60.0,
              workers: int = 1, runners: dict[str, Runner] | None = None,
              progress: Callable[[str], None] | None = None, folder: Path | None = None) -> dict[str, Any]:
    runners = runners or default_runners()
    folder = folder or Path(config.runs_dir) / f"steer-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    folder.mkdir(parents=True, exist_ok=False)
    say = progress or (lambda line: None)
    lock = threading.Lock()
    rows: list[dict[str, Any]] = []

    def one(item: dict[str, Any], label: str) -> None:
        case = load_case(config.data_root, item["split"], item["uid"])
        say(f"[{label}] {item['uid']} …（{after:g} 秒后：{item['change']['text']}）")
        try:
            row = run_case(config, case, item["change"], label, runners[label], after=after)
        except Exception as exc:  # one broken case must not hide the others
            row = {"approach": label, "uid": item["uid"], "change": item["change"]["text"], "status": "error",
                   "error": f"{type(exc).__name__}: {exc}", "change_met": False, "official_passed": False,
                   "both": False}
        with lock:
            rows.append(row)
            with (folder / "rows.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        say(f"    [{label}] {item['uid']} -> 改动{'满足' if row.get('change_met') else '没满足'}，"
            f"官方检查{'通过' if row.get('official_passed') else '没通过'}")

    jobs = [(item, label) for item in items for label in approaches]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(lambda job: one(*job), jobs))
    summary = summarize(rows, approaches)
    (folder / "results.json").write_text(json.dumps({"after": after, "summary": summary, "rows": rows},
                                                    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "results.md").write_text(render(summary, rows, after), encoding="utf-8")
    return {"status": "ok", "steer_dir": str(folder), "summary": summary}


def summarize(rows: list[dict[str, Any]], approaches: list[str]) -> dict[str, Any]:
    out = {}
    for label in approaches:
        mine = [row for row in rows if row["approach"] == label]
        n = len(mine) or 1

        def mean(key: str) -> float | None:
            values = [row[key] for row in mine if isinstance(row.get(key), (int, float))]
            return round(sum(values) / len(values), 1) if values else None
        clean = [row for row in mine if not row.get("infra")]
        out[label + "_clean"] = {"cases": len(clean), "both": (sum(1 for r in clean if r.get("both")) / len(clean))
                                 if clean else None}
        out[label] = {"cases": len(mine), "infra": sum(1 for r in mine if r.get("infra")), "change_met": sum(1 for r in mine if r.get("change_met")) / n,
                      "official_passed": sum(1 for r in mine if r.get("official_passed")) / n,
                      "both": sum(1 for r in mine if r.get("both")) / n,
                      "seconds_after_change": mean("seconds_after_change"), "elapsed_seconds": mean("elapsed_seconds"),
                      "billed_tokens": mean("billed_tokens"), "billed_after_change": mean("billed_after_change")}
    return out


def render(summary: dict[str, Any], rows: list[dict[str, Any]], after: float) -> str:
    pct = lambda v: "—" if v is None else f"{v * 100:.0f}%"
    num = lambda v: "—" if v is None else f"{v:,.0f}"
    labels = [label for label in summary if not label.endswith("_clean")]
    lines = [f"# 中途改需求对照（开始后约 {after:g} 秒改需求）", "",
             "| 指标 | " + " | ".join(APPROACH_NAMES.get(label, label) for label in labels) + " |",
             "|---|" + "---|" * len(labels)]
    for name, key, fmt in (("改动被满足", "change_met", pct), ("官方检查通过（原需求）", "official_passed", pct),
                           ("两者都满足", "both", pct), ("改需求后到交出方案（秒）", "seconds_after_change", num),
                           ("总耗时（秒）", "elapsed_seconds", num), ("计费 token（不含缓存）", "billed_tokens", num),
                           ("改需求后的计费 token", "billed_after_change", num)):
        lines.append(f"| {name} | " + " | ".join(fmt(summary[label][key]) for label in labels) + " |")
    lines.append("| 因网关故障失败（条） | " + " | ".join(str(summary[label]["infra"]) for label in labels) + " |")
    lines.append("| 排除网关故障后两者都满足 | " + " | ".join(
        f"{pct(summary[label + '_clean']['both'])}（{summary[label + '_clean']['cases']} 条）" for label in labels) + " |")
    lines += ["", "| 样本 | 做法 | 改动 | 怎么处理 | 改动满足 | 依据 | 官方检查 | 改后耗时 | 网关故障 | 运行目录 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in sorted(rows, key=lambda r: (r["uid"], r["approach"])):
        lines.append(f"| {row['uid']} | {row['approach']} | {row['change']} | {row.get('how', '')} | "
                     f"{'是' if row.get('change_met') else '否'} | {row.get('change_detail', row.get('error', ''))} | "
                     f"{'通过' if row.get('official_passed') else '没通过'} | {num(row.get('seconds_after_change'))} | "
                     f"{row.get('gateway_errors', 0)} | "
                     f"{' / '.join(row.get('run_dirs') or [])} |")
    return "\n".join(lines) + "\n"
