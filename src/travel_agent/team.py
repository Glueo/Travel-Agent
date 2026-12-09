"""Step 3.7: the three-role scheduler behind `travel run --mode team`.

    steward -> requirement card
    guide   -> candidates (each tied to the query that returned it)
    driver  -> plan v001
    check (official) + review (card, team rule) -> issues, each owned by guide or driver
    repair once: guide revises candidates if it owns any issue, then driver revises the plan
    check again in full

Stage 6 (`--mode collab`, approach D) keeps that skeleton and gives the driver two
extra tools (collab.py): check_plan, to see the visible problems before handing the
plan over, and ask, to put one question to the guide or the steward. Both are
bounded per driver invocation; the hidden constraints are never evaluated by either.

Serial on purpose: every hand-over is one JSON artifact, so each role's context is
small and each step can be replayed and tested on its own. Every proposal names the
plan version it was based on (base_version); one based on a stale version is rejected.
Final statuses match workflow.run_single (passed / exhausted / invalid / failed /
cancelled / error).
"""

from __future__ import annotations

import threading
import time
from threading import Event
from typing import Any, Callable

from .agents import NoTools, enforce_basics, ground_candidates
from .collab import CollabLimits, DriverDesk, merge_candidates
from .crossreview import ground_findings, review_task
from .parallel import DONE, MultiAsk, RoleSlots, as_completed
from .artifacts import RunArtifacts
from .config import Config
from .contracts import AgentResult, AgentTask, Provider, RequirementCard
from .data import BenchmarkCase
from .diagnostics import doctor
from .experiment import render_report
from .feedback import visible_passed
from .itinerary import render_itinerary
from .official import validate_plan
from .review import Issue, render_issues, review
from .skills import SkillDesk
from .tools import ToolService
from .workflow import USAGE_KEYS, add_usage, render_history, render_no_plan, report_flags


class StaleProposal(Exception):
    """A role answered for a plan version that is no longer current."""


def accept(result: AgentResult, current_version: int) -> AgentResult:
    if result.base_version != current_version:
        raise StaleProposal(f"{result.role} proposal is based on v{result.base_version:03d}, "
                            f"current is v{current_version:03d}")
    return result


def run_team(
    config: Config,
    case: BenchmarkCase,
    *,
    steward: Provider,
    guide: Provider,
    driver: Provider,
    max_repairs: int = 1,
    guide_tools: Any = None,
    driver_tools: Any = None,
    validate: Callable[..., dict[str, Any]] = validate_plan,
    check_environment: Callable[[Config], dict[str, Any]] = doctor,
    cancel: Event | None = None,
    collaborate: bool = False,
    guide_answerer: Provider | None = None,
    steward_answerer: Provider | None = None,
    collab_limits: CollabLimits = CollabLimits(),
    # -- stage 7 (all off by default; see features.py) --
    parallel_ask: bool = False,
    ask_timeout: float = 240.0,
    drafts: list[Provider] | None = None,
    cross_reviewer: Provider | None = None,
    skills: bool = False,
    lessons_text: str | None = None,
    features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if max_repairs < 0:
        raise ValueError("max_repairs must be >= 0")
    mode = "collab" if collaborate else "team"
    run = RunArtifacts(config.runs_dir, mode=mode)
    started = time.monotonic()
    request = case.planner
    cancel = cancel or Event()
    providers = {"steward": steward, "guide": guide, "driver": driver}
    models = {role: getattr(provider, "model", None) for role, provider in providers.items()}
    usage: dict[str, Any] = {key: (None if "tokens" in key else 0) for key in USAGE_KEYS}
    invocations: list[dict[str, Any]] = []
    versions: list[dict[str, Any]] = []
    plans: list[dict[str, Any]] = []
    state: dict[str, Any] = {"planner_status": None, "repairs_used": 0, "stop_reason": None, "report": None,
                             "candidates": None, "self_checks": 0, "asks": 0,
                             "drafts": None, "cross_reviews": 0, "review_findings": 0, "review_dropped": 0,
                             "ask_teams": 0}
    # Stage 7: roles may run in parallel threads inside this case. `lock` guards the shared
    # counters and lists above; `slots` keeps one role from running twice at once.
    lock = threading.RLock()
    slots = RoleSlots()
    if drafts and len(drafts) > 1:
        models["drafts"] = [getattr(provider, "model", None) for provider in drafts]
    if cross_reviewer is not None:
        models["cross_reviewer"] = getattr(cross_reviewer, "model", None)
    answerers = {role: provider for role, provider in (("guide", guide_answerer), ("steward", steward_answerer))
                 if provider is not None}

    def outcome(status: str, *, plan_passed: bool = False, error: str | None = None) -> dict[str, Any]:
        summary = {
            "uid": request.uid, "split": case.split, "mode": mode, "models": models,
            "model": models["driver"], "max_repairs": max_repairs, "feedback_mode": "user",
            "planner_status": state["planner_status"], "plan_passed": plan_passed,
            "first_passed": versions[0]["passed"] if versions else None,
            "repairs_used": state["repairs_used"], "final_version": len(versions) or None,
            "stop_reason": state["stop_reason"], "versions": versions, "invocations": invocations,
            "self_checks": state["self_checks"], "asks": state["asks"], **usage, "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        if features:
            summary.update(features=features, drafts=state["drafts"], cross_reviews=state["cross_reviews"],
                           review_findings=state["review_findings"], review_dropped=state["review_dropped"],
                           ask_teams=state["ask_teams"],
                           parallel={"max_roles_at_once": slots.max_parallel, "slot_waits": slots.waits})
        if error:
            summary["error"] = error
        run.finish(status, summary)
        return {"status": status, "plan_passed": plan_passed, "first_passed": summary["first_passed"],
                "final_visible_passed": versions[-1]["visible_passed"] if versions else False,
                **report_flags(state["report"]),
                "repairs_used": state["repairs_used"], "planner_status": state["planner_status"],
                "model_calls": usage["model_calls"], "tool_calls": usage["tool_calls"],
                "total_tokens": usage["total_tokens"], "cached_tokens": usage.get("cached_tokens"),
                "elapsed_seconds": summary["elapsed_seconds"],
                "self_checks": state["self_checks"], "asks": state["asks"],
                **({"features": sorted(key for key, value in features.items() if value not in (None, False, 1, "none")
                                       and key not in ("ask_timeout", "context_budget")),
                    "cross_reviews": state["cross_reviews"], "review_findings": state["review_findings"],
                    "ask_teams": state["ask_teams"]} if features else {}),
                "run_dir": str(run.path), **({"error": error} if error else {})}

    def invoke(stage: str, role: str, task: AgentTask, tools: Any, provider: Provider | None = None, *,
               slot: str | None = None, stop: Event | None = None) -> AgentResult:
        provider = provider or providers[role]
        model = getattr(provider, "model", None)
        run.write_json(f"{stage}/input.json", {"role": role, "base_version": task.base_version,
                                               "materials": task.materials})
        run.event(f"{stage}_started", {"role": role, "model": model, "base_version": task.base_version})
        result = slots.run(run.path.name, slot or role,
                           lambda: provider.invoke(task, tools, cancel=stop or cancel))
        proposal = result.proposal
        with lock:
            add_usage(usage, result.usage)
            invocations.append({"stage": stage, "role": role, "status": result.status,
                                **({"model": model} if slot else {}),
                                **{key: result.usage.get(key) for key in USAGE_KEYS}})
        run.write_json(f"{stage}/result.json", {
            "status": result.status, "usage": result.usage, "error": proposal.get("error"),
            "text": proposal.get("text"), "output": proposal.get("output"), "trace": proposal.get("trace", []),
        })
        run.write_json(f"{stage}/messages.json", proposal.get("messages", []))
        run.event(f"{stage}_completed", {"status": result.status, **result.usage})
        return result

    def stopped(result: AgentResult, stage: str) -> dict[str, Any] | None:
        """The run cannot continue when a first-round role produced nothing usable."""
        if result.status == "completed" and result.proposal.get("output") is not None:
            return None
        error = f"{stage}: " + (result.proposal.get("error") or "no usable output")
        state["stop_reason"] = f"{stage}_{result.status}"
        run.write_text("report.md", render_no_plan(request.nature_language, result.status, error, usage))
        return outcome("cancelled" if result.status == "cancelled" else "failed", error=error)

    def grounded(result: AgentResult) -> dict[str, Any]:
        state["candidate_versions"] = number = state.get("candidate_versions", 0) + 1
        candidates, dropped = ground_candidates(result.proposal["output"], result.proposal.get("messages", []))
        run.write_json(f"candidates/v{number:03d}.json", {"candidates": candidates, "dropped": dropped})
        if dropped:
            run.event("candidates_dropped", {"version": number, "dropped": dropped})
        return candidates

    def check(plan: dict[str, Any], card: RequirementCard, candidates: dict[str, Any]) -> tuple[dict, list[Issue]]:
        number = len(versions) + 1
        plans.append(plan)
        run.write_json(f"plans/v{number:03d}.json", plan)
        run.event("validation_started", {"version": number})
        report = validate(upstream_root=config.upstream_root, query=request.to_dict(),
                          constraints=list(case.constraints), plan=plan, timeout=config.timeout_seconds)
        run.write_json(f"reports/v{number:03d}.json", report)
        issues = review(plan, report, card, candidates) if report.get("status") == "ok" else []
        reviewed = 0
        if cross_reviewer is not None and report.get("status") == "ok":
            found = cross_review(number, plan, card)
            reviewed = len(found)
            issues += found
        run.write_json(f"issues/v{number:03d}.json", [issue.to_dict() for issue in issues])
        versions.append({"version": number, "status": report.get("status"), "passed": bool(report.get("passed")),
                         "visible_passed": visible_passed(report), "issues": len(issues),
                         "guide_issues": sum(issue.owner == "guide" for issue in issues),
                         **({"review_issues": reviewed} if cross_reviewer is not None else {})})
        run.event("validation_completed", {"version": number, "passed": bool(report.get("passed")),
                                           "issues": len(issues)})
        return report, issues

    def finish_with(report: dict[str, Any], status: str) -> dict[str, Any]:
        state["report"] = report
        run.write_json("report.json", report)
        run.write_text("itinerary.md", render_itinerary(plans[-1]))
        text = render_report(report, mode, request.nature_language, model_calls=usage["model_calls"])
        run.write_text("report.md", text + render_history(versions, state, invocations))
        return outcome(status, plan_passed=bool(report.get("passed")))

    # -- stage 6: the driver's desk (check_plan + ask) ----------------------------
    def self_check(plan: dict[str, Any], card: RequirementCard) -> dict[str, Any]:
        """Visible problems only: constraints=[] means the hidden DSL is never even run."""
        with lock:
            state["self_checks"] += 1
            number = state["self_checks"]
        report = validate(upstream_root=config.upstream_root, query=request.to_dict(),
                          constraints=[], plan=plan, timeout=config.timeout_seconds)
        if report.get("status") != "ok":
            problems = [f"核查程序没能完成（{report.get('status')}），这次自查不作数"]
            passed = False
        else:
            issues = review(plan, report, card, state["candidates"])
            problems = [issue.text for issue in issues]
            passed = visible_passed(report) and not issues
        run.write_json(f"self_checks/{number:03d}.json", {
            "plan": plan, "passed": passed, "problems": problems})
        run.event("self_check", {"number": number, "passed": passed, "problems": len(problems)})
        return {"passed": passed, "problems": problems}

    def next_ask(role: str, question: str, **extra: Any) -> int:
        with lock:
            state["asks"] = number = state["asks"] + 1
        run.event("ask", {"number": number, "from": "driver", "to": role, "question": question, **extra})
        return number

    def ask_invoke(role: str, question: str, card: RequirementCard, number: int,
                   stop: Event | None = None) -> AgentResult:
        materials: dict[str, Any] = {"card": card.to_dict(), "question": question}
        if role == "guide":
            with lock:
                materials["candidates"] = state["candidates"]
        return invoke(f"ask_{number}_{role}", role, AgentTask(role=role, request=request, base_version=len(versions),
                                                              materials=materials),
                      guide_tools if role == "guide" else NoTools(), provider=answerers[role], stop=stop)

    def ask_teammate(role: str, question: str, card: RequirementCard) -> dict[str, Any]:
        """One question from the driver, answered in a fresh short conversation (depth 1)."""
        number = next_ask(role, question)
        return ask_apply(role, question, number, ask_invoke(role, question, card, number))

    def ask_apply(role: str, question: str, number: int, result: AgentResult) -> dict[str, Any]:
        """Turn an answer into the reply the driver sees; a guide's new candidates are merged here."""
        output = result.proposal.get("output")
        if result.status != "completed" or output is None:
            reply = {"status": "error", "error": f"{role} 没能回答（{result.status}）：{result.proposal.get('error')}"}
            run.write_json(f"asks/{number:03d}.json", {"role": role, "question": question, **reply})
            return reply
        reply = {"status": "ok", "answer": output["answer"]}
        record: dict[str, Any] = {"role": role, "question": question, "answer": output["answer"]}
        if role == "guide":
            grounded_items, dropped = ground_candidates(output, result.proposal.get("messages", []))
            with lock:
                state["candidates"], added = merge_candidates(state["candidates"], grounded_items)
            reply.update(added={group: items for group, items in added.items() if items}, dropped=dropped)
            record.update(added=added, dropped=dropped,
                          candidates_after={group: len(state["candidates"].get(group, []))
                                            for group in ("attractions", "restaurants", "hotels")})
        run.write_json(f"asks/{number:03d}.json", record)
        run.event("ask_answered", {"number": number, "role": role, "answer": output["answer"],
                                   "added": sum(len(items) for items in reply.get("added", {}).values())})
        return reply

    def ask_team(roles: list[str], question: str, card: RequirementCard) -> dict[str, Any]:
        """Stage 7.1: one question to several roles, answered in parallel threads.

        Cat Café multi_mention: every target is dispatched at once, the request moves
        pending -> running -> partial -> done, or to timeout at the deadline; an answer that
        comes after the deadline is written down as late and never merged into the candidates.
        """
        with lock:
            state["ask_teams"] += 1
            team_number = state["ask_teams"]
        request_state = MultiAsk(tuple(roles), question)
        numbers = {role: next_ask(role, question, team=team_number) for role in request_state.targets}
        stops = {role: Event() for role in request_state.targets}
        run.event("ask_team", {"number": team_number, "targets": list(request_state.targets), "question": question})
        request_state.start()
        answers: dict[str, dict[str, Any]] = {}

        def late(finished: Any) -> None:
            request_state.record(finished.key, {"late": True})
            note = (finished.error and str(finished.error)) or finished.value.status
            run.write_json(f"asks/{numbers[finished.key]:03d}-late.json", {
                "role": finished.key, "question": question, "late": True, "result": note})
            run.event("ask_late", {"number": numbers[finished.key], "role": finished.key})

        jobs = {role: (lambda role=role: ask_invoke(role, question, card, numbers[role], stops[role]))
                for role in request_state.targets}
        for finished in as_completed(jobs, timeout=ask_timeout, on_late=late):
            if finished.error is not None:
                reply = {"status": "error", "error": f"{finished.key} 没能回答：{finished.error}"}
            else:
                reply = ask_apply(finished.key, question, numbers[finished.key], finished.value)
            if request_state.record(finished.key, reply):
                answers[finished.key] = reply
        if request_state.status != DONE:
            request_state.expire()
            for role in request_state.missing:
                stops[role].set()  # cooperative cancel: its tool loop stops at the next check
        summary = request_state.summary()
        run.write_json(f"asks/team-{team_number:03d}.json", {**summary, "answers": answers})
        run.event("ask_team_finished", {"number": team_number, "status": summary["status"],
                                        "answered": summary["answered"], "missing": summary["missing"]})
        return {"status": "ok" if summary["status"] == DONE else summary["status"], "answers": answers,
                "missing": summary["missing"], "request": {"status": summary["status"],
                                                           "history": summary["history"]}}

    def cross_review(number: int, plan: dict[str, Any], card: RequirementCard) -> list[Issue]:
        """Stage 7.6: the steward's model reviews the plan against the user's words."""
        result = invoke(f"cross_review_{number}_steward", "steward", review_task(request, number, card.to_dict(), plan),
                        NoTools(), provider=cross_reviewer, slot="reviewer")
        with lock:
            state["cross_reviews"] += 1
        output = result.proposal.get("output")
        if result.status != "completed" or output is None:
            run.write_json(f"reviews/v{number:03d}.json", {"status": result.status, "error": result.proposal.get("error")})
            return []
        kept, dropped = ground_findings(output, request.nature_language)
        with lock:
            state["review_findings"] += len(kept)
            state["review_dropped"] += len(dropped)
        run.write_json(f"reviews/v{number:03d}.json", {"verdict": output["verdict"], "kept": [issue.to_dict() for issue in kept],
                                                       "dropped": dropped})
        run.event("cross_review", {"version": number, "verdict": output["verdict"], "kept": len(kept),
                                   "dropped": len(dropped)})
        return kept

    def driver_tools_for(card: RequirementCard) -> tuple[Any, dict[str, Any]]:
        """Plain tools in team mode; a fresh desk (fresh per-invocation budget) in collab mode."""
        base = SkillDesk(driver_tools) if skills else driver_tools  # stage 7.5: + load_skill
        extra: dict[str, Any] = {"lessons": lessons_text} if lessons_text else {}
        if not collaborate:
            return base, extra
        team = (lambda roles, question: ask_team(roles, question, card)) if parallel_ask and answerers else None
        desk = DriverDesk(base, check=lambda plan: self_check(plan, card),
                          ask=(lambda role, question: ask_teammate(role, question, card)) if answerers else None,
                          limits=collab_limits, ask_team=team)
        return desk, {**extra, "collaboration": {"max_checks": collab_limits.max_checks,
                                                 "max_asks": collab_limits.max_asks if answerers else 0,
                                                 **({"ask_team": True} if team else {})}}

    def draft_in_parallel(card: RequirementCard, candidates: dict[str, Any]) -> AgentResult:
        """Stage 7.2: several drivers draft at once; the program picks one by visible checks only.

        Cat Café route-parallel: the cats @-ed together start at the same time and their
        replies are merged in the order they finish (stream-merge). Here each finished
        draft is announced the moment it lands; then every draft gets the same visible
        check (constraints=[]: the hidden ones never run), and the draft with the fewest
        visible problems wins (ties: the earlier draft in the list). The ballot is saved.
        """
        def one(index: int, provider: Provider) -> AgentResult:
            desk, extra = driver_tools_for(card)
            return invoke(f"draft_{index}_driver", "driver", AgentTask(role="driver", request=request, base_version=0,
                                                                     materials={"card": card.to_dict(),
                                                                                "candidates": candidates, **extra}),
                          desk, provider=provider, slot=f"driver#{index}")

        jobs = {str(index): (lambda index=index, provider=provider: one(index, provider))
                for index, provider in enumerate(drafts or [], 1)}
        results: dict[int, AgentResult] = {}
        order: list[int] = []
        for finished in as_completed(jobs):
            index = int(finished.key)
            order.append(index)
            if finished.error is None:
                results[index] = finished.value
            run.event("draft_finished", {"draft": index, "seconds": finished.seconds,
                                         "status": finished.value.status if finished.error is None else "error"})
        ballot = []
        for index in sorted(jobs, key=int):
            index = int(index)
            result = results.get(index)
            entry: dict[str, Any] = {"draft": index, "model": getattr(drafts[index - 1], "model", None),
                                     "finished_order": order.index(index) + 1 if index in order else None,
                                     "status": result.status if result else "error"}
            plan = result.proposal.get("output") if result and result.status == "completed" else None
            if plan is not None:
                report = validate(upstream_root=config.upstream_root, query=request.to_dict(), constraints=[],
                                  plan=plan, timeout=config.timeout_seconds)
                found = review(plan, report, card, state["candidates"]) if report.get("status") == "ok" else None
                entry.update(visible_passed=visible_passed(report) if found is not None else False,
                             problems=len(found) if found is not None else None,
                             total_tokens=result.usage.get("total_tokens"))
            ballot.append(entry)
        usable = [entry for entry in ballot if entry.get("problems") is not None]
        winner = min(usable, key=lambda entry: (not entry["visible_passed"], entry["problems"], entry["draft"]),
                     default=None)
        state["drafts"] = {"ballot": ballot, "winner": winner["draft"] if winner else None}
        run.write_json("drafts/ballot.json", state["drafts"])
        run.event("drafts_ballot", {"winner": state["drafts"]["winner"],
                                    "problems": {entry["draft"]: entry.get("problems") for entry in ballot}})
        if winner is not None:
            return results[winner["draft"]]
        return next((results[index] for index in sorted(results)), None) or AgentResult(
            role="driver", base_version=0, proposal={"error": "every draft failed"}, status="failed")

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
        guide_tools = guide_tools or ToolService(config.upstream_root, role="guide", timeout=config.timeout_seconds)
        driver_tools = driver_tools or ToolService(config.upstream_root, role="driver",
                                                   timeout=config.timeout_seconds)

        # 1. steward: the user's words -> requirement card (no tools)
        result = invoke("steward", "steward", AgentTask(role="steward", request=request, base_version=0), NoTools())
        if (stop := stopped(result, "steward")) is not None:
            return stop
        card, corrected = enforce_basics(RequirementCard.from_dict(result.proposal["output"]), request)
        run.write_json("card.json", {"card": card.to_dict(), "corrected": corrected})

        # 2. guide: card -> grounded candidates
        result = invoke("guide", "guide", AgentTask(role="guide", request=request, base_version=0,
                                                    materials={"card": card.to_dict()}), guide_tools)
        if (stop := stopped(result, "guide")) is not None:
            return stop
        candidates = state["candidates"] = grounded(result)
        if not candidates["attractions"] or not candidates["restaurants"]:
            state["stop_reason"] = "no_grounded_candidates"
            error = "guide: no candidate survived grounding (every name must appear in its cited query)"
            run.write_text("report.md", render_no_plan(request.nature_language, "failed", error, usage))
            return outcome("failed", error=error)

        # 3. driver: card + candidates -> plan v001 (in collab mode it may self-check and ask)
        if drafts and len(drafts) > 1:
            result = draft_in_parallel(card, candidates)
        else:
            desk, extra = driver_tools_for(card)
            result = invoke("driver", "driver", AgentTask(role="driver", request=request, base_version=0, materials={
                "card": card.to_dict(), "candidates": candidates, **extra}), desk)
        candidates = state["candidates"]  # the guide may have added some while answering
        state["planner_status"] = result.status
        if (stop := stopped(result, "driver")) is not None:
            return stop
        plan = result.proposal["output"]
        report, issues = check(plan, card, candidates)

        while True:
            if report.get("status") != "ok":
                state["stop_reason"] = "evaluator_error"
                run.write_json("report.json", report)
                return outcome("error", error=f"validation {report.get('status')}: {report.get('error')}")
            if report["passed"]:
                state["stop_reason"] = "passed"
                return finish_with(report, "passed")
            if not issues:
                state["stop_reason"] = "no_visible_problems"
                return finish_with(report, "invalid")
            if state["repairs_used"] >= max_repairs:
                state["stop_reason"] = "repair_budget_used"
                return finish_with(report, "exhausted")
            if cancel.is_set():
                state["stop_reason"] = "cancelled"
                return finish_with(report, "cancelled")

            version = len(versions)
            state["repairs_used"] += 1
            prefix = f"repair_{state['repairs_used']}"
            guide_issues = [issue for issue in issues if issue.owner == "guide"]
            try:
                # 4a. the guide fixes its own problems first, so the driver repairs with fresh candidates
                if guide_issues:
                    result = invoke(f"{prefix}_guide", "guide", AgentTask(
                        role="guide", request=request, base_version=version, materials={
                            "card": card.to_dict(),
                            "repair": {"candidates": candidates, "feedback": render_issues(guide_issues)}}),
                        guide_tools)
                    accept(result, version)
                    if result.status == "completed" and result.proposal.get("output") is not None:
                        revised = grounded(result)
                        if revised["attractions"] and revised["restaurants"]:
                            candidates = state["candidates"] = revised
                # 4b. the driver always repairs: it owns the plan and sees every issue
                desk, extra = driver_tools_for(card)
                result = invoke(f"{prefix}_driver", "driver", AgentTask(
                    role="driver", request=request, base_version=version, materials={
                        "card": card.to_dict(), "candidates": candidates, **extra,
                        "repair": {"version": version, "plan": plan, "feedback": render_issues(issues)}}),
                    desk)
                candidates = state["candidates"]
                accept(result, version)
            except StaleProposal as exc:
                run.event("proposal_rejected", {"reason": str(exc)})
                state["stop_reason"] = "stale_proposal"
                return finish_with(report, "exhausted")
            repaired = result.proposal.get("output")
            if result.status != "completed" or repaired is None:
                state["stop_reason"] = f"repair_{result.status}"
                return finish_with(report, "cancelled" if result.status == "cancelled" else "exhausted")
            plan = repaired
            report, issues = check(plan, card, candidates)
    except KeyboardInterrupt:
        state["stop_reason"] = "interrupted"
        return outcome("cancelled", error="interrupted")
    except Exception as exc:
        run.event("error", {"type": type(exc).__name__, "message": str(exc)})
        return outcome("error", error=str(exc))
