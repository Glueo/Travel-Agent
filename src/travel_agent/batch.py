"""Run every case of a list and summarise (step 2.6): `travel batch`.

Every case counts in the denominator, including ones that produced no plan or hit an
error; a batch never stops early because one case failed.

Step 6.5: `workers` > 1 runs cases in parallel threads (each run has its own directory,
and llm.set_concurrency caps the calls in flight to the gateway).
Step 6.6: every finished case is appended to rows.jsonl at once, so an interrupted batch
can be resumed with `resume=<its folder>`: finished cases are kept, the rest (and any
case that ended cancelled or error) run again, and the summary covers the whole list.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

from .config import Config
from .data import load_case

RunOne = Callable[[Config, Any], dict[str, Any]]
RERUN_STATUSES = frozenset({"cancelled", "error"})  # infrastructure or interruption, not the model's answer

# A case that died because the gateway did not answer (timeout, overload, quota/auth) says
# nothing about the agent: it is marked "error" so summaries can leave it out and --resume
# runs it again. HTTP 400 is not here: that is a bad request, i.e. our own problem.
INFRA_ERROR = re.compile(r"gateway unreachable|gateway returned HTTP (401|403|408|429|5\d\d)"
                         r"|gateway returned non-JSON|timed out")


def classify(row: dict[str, Any]) -> dict[str, Any]:
    """Turn an infrastructure failure into status "error" (idempotent; older rows are fixed on resume)."""
    if row.get("plan_passed") or row.get("status") not in ("failed", "error"):
        return row
    if not INFRA_ERROR.search(str(row.get("error") or "")):
        return row
    return {**row, "status": "error", "infra_error": True,
            "agent_status": row.get("agent_status", row.get("status"))}


def _key(item: dict[str, Any]) -> tuple[str, str]:
    return item["split"], item["uid"]


def _finished_rows(folder: Path, cases: list[dict[str, str]]) -> tuple[dict[str, Any], dict[tuple, dict]]:
    """Read a batch folder for resuming; refuse if it was started for a different case list."""
    meta_path = folder / "batch.json"
    if not meta_path.is_file():
        raise ValueError(f"{folder} is not a resumable batch folder (no batch.json)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if [_key(item) for item in meta.get("cases", [])] != [_key(item) for item in cases]:
        raise ValueError(f"{folder} was started with a different case list; cannot resume it with this one")
    done: dict[tuple, dict] = {}
    rows_path = folder / "rows.jsonl"
    lines = rows_path.read_text(encoding="utf-8").splitlines() if rows_path.is_file() else []
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut off by the interruption
        row = classify(row)
        if row.get("status") not in RERUN_STATUSES:
            done[_key(row)] = row
    return meta, done


def _accepts_cancel(run_one: RunOne) -> bool:
    try:
        parameters = inspect.signature(run_one).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "cancel" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def run_batch(config: Config, cases: list[dict[str, str]], run_one: RunOne, *,
              label: str = "", progress: Callable[[str], None] | None = None,
              folder: Path | None = None, workers: int = 1, resume: Path | None = None,
              stop: threading.Event | None = None) -> dict[str, Any]:
    """Run every case; Ctrl+C stops the whole batch (running cases are told to stop too).

    An interrupted batch returns status "interrupted": its rates are written down for the
    record but must not be read as a result (compare leaves such runs out of the means).
    A second Ctrl+C while waiting for running cases gives up waiting ("forced": True);
    the caller should then exit the process at once.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    stop = stop or threading.Event()
    if resume is not None:
        folder = Path(resume)
        meta, done = _finished_rows(folder, cases)
        label = label or meta.get("label", "")
    else:
        folder = folder or Path(config.runs_dir) / f"batch-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        folder.mkdir(parents=True, exist_ok=False)
        done = {}
        (folder / "batch.json").write_text(json.dumps({
            "label": label, "cases": cases, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    started = time.monotonic()
    rows: dict[int, dict[str, Any]] = {index: done[_key(item)] for index, item in enumerate(cases)
                                       if _key(item) in done}
    todo = [(index, item) for index, item in enumerate(cases) if index not in rows]
    lock = threading.Lock()
    say = progress or (lambda line: None)
    pass_cancel = _accepts_cancel(run_one)
    if resume is not None:
        say(f"续跑 {folder.name}：已完成 {len(rows)} 条，还剩 {len(todo)} 条")

    def record(index: int, row: dict[str, Any]) -> None:
        with lock:
            rows[index] = row
            with (folder / "rows.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            say(f"    [{index + 1}/{len(cases)}] {row['split']}/{row['uid']} -> {row.get('status')}")

    def one(index: int, item: dict[str, str]) -> None:
        if stop.is_set():
            return  # interrupted before this case started: leave it for --resume
        say(f"[{index + 1}/{len(cases)}] {item['split']}/{item['uid']} …")
        try:
            case = load_case(config.data_root, item["split"], item["uid"])
            outcome = run_one(config, case, cancel=stop) if pass_cancel else run_one(config, case)
        except Exception as exc:  # one broken case must not hide the others
            outcome = {"status": "error", "plan_passed": False, "error": str(exc)}
        record(index, classify({**item, **outcome}))

    interrupted = forced = False
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="travel-batch") if workers > 1 else None
    try:
        if pool is None:
            for index, item in todo:
                one(index, item)
        else:
            futures = [pool.submit(one, index, item) for index, item in todo]
            for future in as_completed(futures):
                future.result()
    except KeyboardInterrupt:
        interrupted = True
        stop.set()  # every running case stops at its next check; none of the rest start
        if pool is not None:
            say("已中断：不再开始新样本，正在让进行中的样本停下（最多等当前这次模型调用返回）。"
                "再按一次 Ctrl+C 立即退出。")
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except KeyboardInterrupt:
                forced = True
    finally:
        if pool is not None and not interrupted:
            pool.shutdown(wait=False, cancel_futures=True)
    if not interrupted and stop.is_set() and len(rows) < len(cases):
        interrupted = True  # stopped from another thread (the web page), not by Ctrl+C

    if interrupted:
        with lock:
            for index, _ in todo:
                rows.setdefault(index, {**cases[index], "status": "cancelled", "plan_passed": False})
        say(f"已中断；用 --resume {folder} 可以接着跑（中断的样本会重跑）")

    ordered = [rows[index] for index in sorted(rows)]
    summary = summarise(ordered, total=len(cases))
    summary.update(label=label, elapsed_seconds=round(time.monotonic() - started, 3), workers=workers,
                   resumed=resume is not None, interrupted=interrupted)
    (folder / "summary.json").write_text(
        json.dumps({"summary": summary, "rows": ordered}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "summary.md").write_text(render_summary(summary, ordered), encoding="utf-8")
    result = {"status": "interrupted" if interrupted else "ok", "batch_dir": str(folder), **summary}
    if forced:
        result["forced"] = True
    return result


def _mean(values: list[Any]) -> float | None:
    numbers = [value for value in values if isinstance(value, (int, float))]
    return round(sum(numbers) / len(numbers), 1) if numbers else None


def summarise(rows: list[dict[str, Any]], *, total: int) -> dict[str, Any]:
    """Rates use `total` (all listed cases) as the denominator, never only the finished ones."""
    def rate(count: int) -> float:
        return round(count / total, 3) if total else 0.0

    passed = sum(1 for row in rows if row.get("plan_passed"))
    infra = sum(1 for row in rows if row.get("infra_error"))
    valid = total - infra
    first = sum(1 for row in rows if row.get("first_passed"))
    visible = sum(1 for row in rows if row.get("final_visible_passed"))
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[row.get("status", "error")] = statuses.get(row.get("status", "error"), 0) + 1
    return {
        "cases": total, "finished": len(rows),
        "passed": passed, "pass_rate": rate(passed),
        # the same rate without the cases the gateway killed (timeouts, quota): the agent's own score
        "infra_errors": infra, "valid_cases": valid,
        "valid_pass_rate": round(passed / valid, 3) if valid else None,
        "first_passed": first, "first_pass_rate": rate(first),
        "visible_passed": visible, "visible_pass_rate": rate(visible),
        "schema_passed": sum(1 for row in rows if row.get("schema_passed")),
        "commonsense_passed": sum(1 for row in rows if row.get("commonsense_passed")),
        "hard_passed": sum(1 for row in rows if row.get("hard_passed")),
        "repaired_to_pass": sum(1 for row in rows if row.get("plan_passed") and not row.get("first_passed")),
        "statuses": statuses,
        "schema_pass_rate": rate(sum(1 for row in rows if row.get("schema_passed"))),
        "commonsense_pass_rate": rate(sum(1 for row in rows if row.get("commonsense_passed"))),
        "hard_pass_rate": rate(sum(1 for row in rows if row.get("hard_passed"))),
        "mean_model_calls": _mean([row.get("model_calls") for row in rows]),
        "mean_tool_calls": _mean([row.get("tool_calls") for row in rows]),
        "mean_total_tokens": _mean([row.get("total_tokens") for row in rows]),
        "mean_elapsed_seconds": _mean([row.get("elapsed_seconds") for row in rows]),
        "mean_self_checks": _mean([row.get("self_checks") for row in rows]),
        "mean_asks": _mean([row.get("asks") for row in rows]),
        "mean_cross_reviews": _mean([row.get("cross_reviews") for row in rows]),
        "mean_review_findings": _mean([row.get("review_findings") for row in rows]),
        # stage 8 (chat mode only; None for the other modes)
        **_chat_summary(rows, rate),
    }


def _chat_summary(rows: list[dict[str, Any]], rate: Callable[[int], float]) -> dict[str, Any]:
    chat = [row for row in rows if "consensus" in row]
    if not chat:
        return {"consensus_rate": None, "mean_turns": None, "mean_hops": None, "mean_proposals": None,
                "pingpong_blocks": None, "mean_friction": None, "mean_hints": None, "mean_holds": None,
                "mean_session_seals": None}
    return {"consensus_rate": rate(sum(1 for row in chat if row.get("consensus"))),
            "mean_turns": _mean([row.get("turns") for row in chat]),
            "mean_hops": _mean([row.get("hops") for row in chat]),
            "mean_proposals": _mean([row.get("proposals") for row in chat]),
            "pingpong_blocks": sum(row.get("pingpong_blocks") or 0 for row in chat),
            # stage 9
            "mean_friction": _mean([row.get("friction") for row in chat]),
            "mean_hints": _mean([row.get("hints") for row in chat]),
            "mean_holds": _mean([row.get("holds_used") for row in chat]),
            "mean_session_seals": _mean([row.get("session_seals") for row in chat])}


def _mark(value: Any) -> str:
    return "—" if value is None else "✓" if value else "✗"


def render_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    total = summary["cases"]
    lines = [
        f"# 批量运行结果 {summary.get('label', '')}".rstrip(), "",
        *(["> **这一轮被中断，没有跑完，下面的通过率不能当作结果。**", ""] if summary.get("interrupted") else []),
        f"- 样本数：{total}（完成 {summary['finished']}）",
        f"- 整例通过（含隐藏约束）：{summary['passed']}/{total} = {summary['pass_rate']:.1%}",
        *([f"- 网关/额度出错：{summary['infra_errors']} 条（不是 Agent 的问题，--resume 会重跑）；"
           f"排除后通过 {summary['passed']}/{summary['valid_cases']}"
           + (f" = {summary['valid_pass_rate']:.1%}" if summary['valid_pass_rate'] is not None else "")]
          if summary.get("infra_errors") else []),
        f"- 修复前（v001）通过：{summary['first_passed']}/{total} = {summary['first_pass_rate']:.1%}",
        f"- 靠修复变成通过：{summary['repaired_to_pass']}",
        f"- 最终版可见检查（格式+八项）通过：{summary['visible_passed']}/{total} = {summary['visible_pass_rate']:.1%}",
        f"- 状态分布：{json.dumps(summary['statuses'], ensure_ascii=False)}",
        f"- 平均每例：模型 {summary['mean_model_calls']} 轮，工具 {summary['mean_tool_calls']} 次，"
        f"token {summary['mean_total_tokens']}，耗时 {summary['mean_elapsed_seconds']} 秒", "",
        "| 样本 | 说明 | v001 通过 | 最终状态 | 修复次数 | 模型轮 | 工具次 | token | 秒 | 运行目录 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        run_dir = Path(row["run_dir"]).name if row.get("run_dir") else row.get("error", "")
        lines.append(
            f"| {row['split']}/{row['uid']} | {row.get('purpose', '')} | {_mark(row.get('first_passed'))} | "
            f"{row.get('status')} | {row.get('repairs_used', 0)} | {row.get('model_calls', '—')} | "
            f"{row.get('tool_calls', '—')} | {row.get('total_tokens', '—')} | "
            f"{row.get('elapsed_seconds', '—')} | {run_dir} |")
    lines += ["", "通过率的分母是全部样本；没交出行程或出错的样本按未通过计。", ""]
    return "\n".join(lines)
