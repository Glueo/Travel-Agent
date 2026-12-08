"""Offline experiment runner. Fixture success means the harness behaved correctly."""

import json
from pathlib import Path
import time

from .artifacts import RunArtifacts
from .config import Config
from .data import load_case
from .diagnostics import doctor, file_hash
from .official import validate_plan
from .tools import ToolService


def evaluate_file(config: Config, plan_file: Path, *, mode: str = "replay", probe_tools: bool = False) -> dict:
    run = RunArtifacts(config.runs_dir, mode=mode)
    started = time.monotonic()
    try:
        provenance = doctor(config)
        run.write_json("provenance.json", provenance)
        if not provenance["ready"]:
            raise ValueError("environment is not ready; inspect provenance.json checks")
        case = load_case(config.data_root, config.split, config.uid)
        run.write_json("planner/input.json", case.planner.to_dict())
        run.write_json("evaluator/case.json", {
            "uid": case.planner.uid, "split": case.split, "source": str(case.source),
            "hard_logic_py": list(case.constraints), "visibility": "evaluation_only",
        })
        plan_file = Path(plan_file).resolve()
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        run.write_json("plans/v001.json", plan)
        run.write_json("input_source.json", {"path": str(plan_file), "sha256": file_hash(plan_file), "kind": mode})
        if probe_tools:
            tools = ToolService(config.upstream_root, timeout=config.timeout_seconds)
            probes = [
                ("attractions_select", {"city": "杭州", "key": "name", "op": "contains", "value": "西湖"}),
                ("restaurants_with_recommended_food", {"city": "杭州", "food": "西湖醋鱼"}),
                ("accommodations_select", {"city": "杭州", "key": "price", "op": "le", "value": 500}),
                ("intercity_transport_select", {"start_city": "上海", "end_city": "杭州", "intercity_type": "train"}),
                ("goto", {"city": "苏州", "start": "苏州站", "end": "拙政园", "start_time": "09:00", "transport_type": "walk"}),
            ]
            for number, (name, args) in enumerate(probes, 1):
                result = tools.call(name, args, limit=3)
                run.write_json(f"tools/{number:02d}-{name}.json", {"arguments": args, "result": result})
                run.event("tool_completed", {"tool": name, "status": result["status"]})
                if result["status"] != "ok":
                    raise RuntimeError(f"tool probe failed: {name}: {result['status']}")
        run.event("validation_started", {"version": 1})
        report = validate_plan(
            upstream_root=config.upstream_root, query=case.planner.to_dict(),
            constraints=list(case.constraints), plan=plan, timeout=config.timeout_seconds,
        )
        run.write_json("report.json", report)
        run.write_text("report.md", render_report(report, mode, case.planner.nature_language))
        status = "passed" if report["passed"] else "invalid" if report["status"] == "ok" else report["status"]
        summary = {"uid": config.uid, "split": config.split, "plan_passed": report["passed"],
                   "model_calls": 0, "elapsed_seconds": time.monotonic() - started}
        run.event("validation_completed", {"version": 1, "status": status})
        run.finish(status, summary)
        return {"status": report["status"], "plan_passed": report["passed"], "run_dir": str(run.path)}
    except KeyboardInterrupt:
        run.finish("cancelled", {"model_calls": 0, "elapsed_seconds": time.monotonic() - started})
        return {"status": "cancelled", "plan_passed": False, "run_dir": str(run.path)}
    except Exception as exc:
        run.event("error", {"type": type(exc).__name__, "message": str(exc)})
        run.finish("error", {"error": str(exc), "model_calls": 0, "elapsed_seconds": time.monotonic() - started})
        return {"status": "error", "error": str(exc), "plan_passed": False, "run_dir": str(run.path)}


def smoke(config: Config) -> dict:
    outcome = evaluate_file(config, config.project_root / "fixtures/empty_day.json", mode="fixture", probe_tools=True)
    if outcome["status"] == "ok" and outcome["plan_passed"]:
        return {**outcome, "status": "error", "error": "negative fixture was incorrectly accepted"}
    return outcome


def render_report(report: dict, mode: str, request: str, *, model_calls: int = 0) -> str:
    lines = ["# 行程核查报告", "", f"运行材料：{mode}；本次模型调用：{model_calls}。", "", request, "",
             f"项目通过：{report['passed']}；执行状态：{report['status']}。", "",
             "## 项目完整性", "", *[f"- {message}" for message in report["preflight"]["errors"]]]
    if "schema" in report:
        lines += ["", f"## 官方格式检查：{report['schema']['passed']}", ""]
        lines += [f"- {item['path']}: {item['message']}" for item in report["schema"]["errors"]]
        lines += ["", "## 官方事实、费用与时空检查", ""]
        for item in report["commonsense"]:
            lines.append(f"- {item['name']}: {item['status']} / passed={item['passed']}")
            lines += [f"  - {message}" for message in item["messages"]]
        hard = report["hard_constraints"]
        lines += ["", f"## 隐藏约束（评测侧）：{hard['status']}", "",
                  f"逐条结果：{hard['results']}。False 可表示约束违反或上游 DSL 求值错误。"]
        if "error" in hard:
            lines += ["", f"约束核查错误：{hard['error']}"]
    else:
        lines += ["", f"执行错误：{report.get('error', '')}", report.get("diagnostics", "")]
    lines += ["", "结果解释限于 ChinaTravel 静态沙盒；偏好语义、实时房态、预约、天气和现实拥堵未覆盖。", ""]
    return "\n".join(lines)
