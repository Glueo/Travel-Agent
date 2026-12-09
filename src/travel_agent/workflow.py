"""One case, one planner, bounded repair: the workflow behind `travel run` (steps 1.8, 2.3).

The provider only ever receives `case.planner` plus, when repairing, the previous plan and
the user-visible problem list. The hidden constraints go straight from the case to the
official checks; in the default "user" feedback mode they decide only the final score,
never whether a repair happens or what the repairing model is told.

Final status:
  passed     the final plan passes every check, hidden constraints included
  exhausted  the repair budget is used up (or a repair produced nothing) and it still fails
  invalid    the final plan fails, but the visible checks found nothing left to repair
  failed     the planner never produced a usable plan
  cancelled  stopped by the user
  error      environment or evaluator problem; says nothing about the model
"""

from __future__ import annotations

import time
from threading import Event
from typing import Any, Callable, Literal

from .artifacts import RunArtifacts
from .config import Config
from .contracts import AgentResult, AgentTask, Provider
from .data import BenchmarkCase
from .diagnostics import doctor
from .experiment import render_report
from .itinerary import render_itinerary
from .feedback import ORACLE_LABEL, USER_LABEL, render_feedback, user_feedback, visible_passed
from .official import validate_plan
from .tools import ToolService

FeedbackMode = Literal["user", "oracle"]
USAGE_KEYS = ("model_calls", "tool_calls", "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")


def report_flags(report: dict[str, Any] | None) -> dict[str, bool]:
    """The final plan's result per check family, for comparison tables (step 4.2)."""
    report = report or {}
    ok = report.get("status") == "ok"
    return {
        "schema_passed": ok and bool(report.get("schema", {}).get("passed")),
        "commonsense_passed": ok and bool(report.get("commonsense"))
        and all(item.get("passed") for item in report.get("commonsense", [])),
        "hard_passed": ok and bool(report.get("hard_constraints", {}).get("passed")),
    }


def add_usage(total: dict[str, Any], usage: dict[str, Any]) -> None:
    """Sum usage over invocations; a token count stays None until some call reports it."""
    for key in USAGE_KEYS:
        value = usage.get(key)
        if isinstance(value, int):
            total[key] = (total.get(key) or 0) + value
        else:
            total.setdefault(key, None if "tokens" in key else 0)


def run_single(
    config: Config,
    case: BenchmarkCase,
    provider: Provider,
    *,
    max_repairs: int = 1,
    feedback_mode: FeedbackMode = "user",
    tools: Any = None,
    validate: Callable[..., dict[str, Any]] = validate_plan,
    check_environment: Callable[[Config], dict[str, Any]] = doctor,
    cancel: Event | None = None,
) -> dict[str, Any]:
    if max_repairs < 0:
        raise ValueError("max_repairs must be >= 0")
    if feedback_mode not in ("user", "oracle"):
        raise ValueError("feedback_mode must be user or oracle")
    run = RunArtifacts(config.runs_dir, mode="single" if max_repairs == 0 else "single+repair")
    started = time.monotonic()
    request = case.planner
    cancel = cancel or Event()
    model = getattr(provider, "model", None)
    usage: dict[str, Any] = {key: (None if "tokens" in key else 0) for key in USAGE_KEYS}
    invocations: list[dict[str, Any]] = []
    versions: list[dict[str, Any]] = []
    state: dict[str, Any] = {"planner_status": None, "repairs_used": 0, "stop_reason": None}

    final: dict[str, Any] = {}

    def outcome(status: str, *, plan_passed: bool = False, error: str | None = None) -> dict[str, Any]:
        summary = {
            "uid": request.uid, "split": case.split, "model": model,
            "feedback_mode": feedback_mode, "max_repairs": max_repairs,
            "planner_status": state["planner_status"], "plan_passed": plan_passed,
            "first_passed": versions[0]["passed"] if versions else None,
            "repairs_used": state["repairs_used"], "final_version": len(versions) or None,
            "stop_reason": state["stop_reason"], "versions": versions, "invocations": invocations,
            **usage, "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        if error:
            summary["error"] = error
        run.finish(status, summary)
        return {"status": status, "plan_passed": plan_passed, "first_passed": summary["first_passed"],
                "final_visible_passed": versions[-1]["visible_passed"] if versions else False,
                **report_flags(final.get("report")),
                "repairs_used": state["repairs_used"], "planner_status": state["planner_status"],
                "model_calls": usage["model_calls"], "tool_calls": usage["tool_calls"],
                "total_tokens": usage["total_tokens"], "cached_tokens": usage.get("cached_tokens"),
                "elapsed_seconds": summary["elapsed_seconds"],
                "run_dir": str(run.path), **({"error": error} if error else {})}

    def invoke(stage: str, task: AgentTask) -> AgentResult:
        run.event(f"{stage}_started", {"role": task.role, "model": model, "base_version": task.base_version})
        result = provider.invoke(task, tools, cancel=cancel)
        add_usage(usage, result.usage)
        proposal = result.proposal
        invocations.append({"stage": stage, "status": result.status,
                            **{key: result.usage.get(key) for key in USAGE_KEYS}})
        run.write_json(f"{stage}/result.json", {
            "status": result.status, "usage": result.usage, "error": proposal.get("error"),
            "text": proposal.get("text"), "trace": proposal.get("trace", []),
        })
        run.write_json(f"{stage}/messages.json", proposal.get("messages", []))
        run.event(f"{stage}_completed", {"status": result.status, **result.usage})
        return result

    plans: list[dict[str, Any]] = []

    def check(plan: dict[str, Any]) -> dict[str, Any]:
        number = len(versions) + 1
        plans.append(plan)
        run.write_json(f"plans/v{number:03d}.json", plan)
        run.event("validation_started", {"version": number})
        report = validate(upstream_root=config.upstream_root, query=request.to_dict(),
                          constraints=list(case.constraints), plan=plan, timeout=config.timeout_seconds)
        run.write_json(f"reports/v{number:03d}.json", report)
        versions.append({"version": number, "status": report.get("status"),
                         "passed": bool(report.get("passed")), "visible_passed": visible_passed(report)})
        run.event("validation_completed", {"version": number, "passed": bool(report.get("passed"))})
        return report

    def finish_with(report: dict[str, Any], status: str) -> dict[str, Any]:
        final["report"] = report
        run.write_json("report.json", report)
        run.write_text("itinerary.md", render_itinerary(plans[-1]))
        text = render_report(report, run.manifest["mode"], request.nature_language,
                             model_calls=usage["model_calls"])
        run.write_text("report.md", text + render_history(versions, state, invocations))
        return outcome(status, plan_passed=bool(report.get("passed")))

    try:
        provenance = check_environment(config)
        run.write_json("provenance.json", provenance)
        if not provenance.get("ready"):
            raise ValueError("environment is not ready; inspect provenance.json checks")
        run.write_json("planner/input.json", request.to_dict())
        run.write_json("evaluator/case.json", {
            "uid": request.uid, "split": case.split, "source": str(case.source),
            "hard_logic_py": list(case.constraints), "visibility": "evaluation_only",
        })
        tools = tools or ToolService(config.upstream_root, role="planner", timeout=config.timeout_seconds)

        result = invoke("planner", AgentTask(role="planner", request=request, base_version=0))
        state["planner_status"] = result.status
        plan = result.proposal.get("output")
        if result.status != "completed" or plan is None:
            error = result.proposal.get("error") or "planner returned no plan"
            state["stop_reason"] = "no_plan"
            run.write_text("report.md", render_no_plan(request.nature_language, result.status, error, usage))
            return outcome("cancelled" if result.status == "cancelled" else "failed", error=error)

        report = check(plan)
        while True:
            if report.get("status") != "ok":
                state["stop_reason"] = "evaluator_error"
                run.write_json("report.json", report)
                return outcome("error", error=f"validation {report.get('status')}: {report.get('error')}")
            if report["passed"]:
                state["stop_reason"] = "passed"
                return finish_with(report, "passed")
            needs_repair = not report["passed"] if feedback_mode == "oracle" else not visible_passed(report)
            if not needs_repair:
                state["stop_reason"] = "no_visible_problems"
                return finish_with(report, "invalid")
            if state["repairs_used"] >= max_repairs:
                state["stop_reason"] = "repair_budget_used"
                return finish_with(report, "exhausted")
            if cancel.is_set():
                state["stop_reason"] = "cancelled"
                return finish_with(report, "cancelled")

            version = len(versions)
            problems = user_feedback(report, oracle=feedback_mode == "oracle",
                                     constraints=case.constraints if feedback_mode == "oracle" else None)
            run.write_json(f"feedback/v{version:03d}.json", {
                "label": ORACLE_LABEL if feedback_mode == "oracle" else USER_LABEL,
                "version": version, "problems": problems,
            })
            state["repairs_used"] += 1
            stage = f"repair_{state['repairs_used']}"
            materials = {"repair": {"version": version, "plan": plan, "feedback": render_feedback(problems)}}
            run.write_json(f"{stage}/input.json", {"base_version": version, "materials": materials})
            result = invoke(stage, AgentTask(role="planner", request=request, base_version=version,
                                             materials=materials))
            repaired = result.proposal.get("output")
            if result.status != "completed" or repaired is None:
                # Keep the last checked plan as the answer; the repair attempt still counts.
                state["stop_reason"] = f"repair_{result.status}"
                return finish_with(report, "cancelled" if result.status == "cancelled" else "exhausted")
            plan = repaired
            report = check(plan)
    except KeyboardInterrupt:
        state["stop_reason"] = "interrupted"
        return outcome("cancelled", error="interrupted")
    except Exception as exc:
        run.event("error", {"type": type(exc).__name__, "message": str(exc)})
        return outcome("error", error=str(exc))


def render_history(versions: list[dict[str, Any]], state: dict[str, Any],
                   invocations: list[dict[str, Any]]) -> str:
    lines = ["## 版本与修复", "",
             f"共 {len(versions)} 版，修复 {state['repairs_used']} 次，结束原因：{state['stop_reason']}。", ""]
    for item in versions:
        lines.append(f"- v{item['version']:03d}：可见检查 {'通过' if item['visible_passed'] else '未通过'}；"
                     f"整体 {'通过' if item['passed'] else '未通过'}")
    lines.append("")
    for item in invocations:
        lines.append(f"- {item['stage']}：{item['status']}，模型 {item['model_calls']} 轮，"
                     f"工具 {item['tool_calls']} 次，token {item['total_tokens']}")
    lines.append("")
    return "\n".join(lines)


def render_no_plan(request: str, planner_status: str, error: str, usage: dict[str, Any]) -> str:
    lines = [
        "# 行程核查报告", "",
        f"运行材料：single；本次模型调用：{usage.get('model_calls', 0)}；工具调用：{usage.get('tool_calls', 0)}。", "",
        request, "",
        f"规划师没有给出可核查的行程（状态：{planner_status}）。", "",
        f"原因：{error}", "",
        "对话记录见 planner/messages.json，每次工具调用见 planner/result.json 的 trace。", "",
    ]
    return "\n".join(lines)
