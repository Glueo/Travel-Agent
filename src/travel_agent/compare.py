"""Freeze the evaluation set and compare the three kinds of system on it.

    单 Agent   one planner model in a tool loop, one bounded repair
    Workflow   steward -> guide -> driver in a fixed order; the driver may self-check and ask the others
    Agentic    the three roles in one group chat, narrow per-role tools, judged only after they agree

Each kind also has ablations (see APPROACHES): e.g. workflow-basic-budget is workflow without self-check
and asking but with the same driver budget, which tells how much of workflow's gain is budget alone.

`repeats` runs every approach several times on the same cases; the table then shows
the mean and the range, because one run of 20 cases moves by a case or two by chance.

Every approach runs the same frozen cases with the same per-call budgets; every case
counts in every denominator.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Callable

from .batch import RunOne, run_batch
from .config import Config

# Three kinds of system, each with its main setting first and its ablations after it.
APPROACHES = {
    # 单 agent: one planner model in a tool loop
    "single": {"mode": "single", "max_repairs": 1, "name": "单 Agent",
               "driver_budget": "team-total"},  # the three roles' combined budget (32 rounds / 100 tools)
    "single-norepair": {"mode": "single", "max_repairs": 0, "name": "单 Agent（不修复）"},
    "single-small": {"mode": "single", "max_repairs": 1, "name": "单 Agent（12 轮额度）"},
    # workflow: steward -> guide -> driver in a fixed order, checks, one repair by the owner of the problem
    "workflow": {"mode": "collab", "max_repairs": 1, "name": "Workflow"},  # driver may self-check and ask
    "workflow-basic": {"mode": "team", "max_repairs": 1, "name": "Workflow（司机不自查、不提问）"},
    "workflow-basic-budget": {"mode": "team", "max_repairs": 1, "driver_budget": "collab",
                              "name": "Workflow（司机不自查、不提问，额度同 Workflow）"},
    "workflow-parallel-ask": {"mode": "collab", "max_repairs": 1, "name": "Workflow + 并行互问与交叉审查",
                              "features": {"parallel_ask": True, "cross_review": True}},
    "workflow-handoff": {"mode": "collab", "max_repairs": 1, "name": "Workflow + 会话交接（上下文预算）",
                         "features": {"context": "handoff"}},
    "workflow-drafts": {"mode": "collab", "max_repairs": 1, "name": "Workflow + 三份草稿并行择优",
                        "features": {"drafts": 3}},
    # agentic: the three roles in one group chat, no fixed order; the judge runs only on an agreed version
    "agentic": {"mode": "chat", "max_repairs": 1, "name": "Agentic",
                "chat": {"workers": 3, "strict_roles": True}},  # narrow per-role tools, division of labour
    "agentic-open": {"mode": "chat", "max_repairs": 1, "name": "Agentic（不收窄职责）", "chat": {"workers": 3}},
    "agentic-open-serial": {"mode": "chat", "max_repairs": 1, "name": "Agentic（不收窄职责，固定发言顺序）",
                            "chat": {"workers": 1}},
    "agentic-open-fresh": {"mode": "chat", "max_repairs": 1, "name": "Agentic（不收窄职责，每轮冷启动）",
                           "chat": {"workers": 3, "session": "fresh"}},
    "agentic-open-gated": {"mode": "chat", "max_repairs": 1, "name": "Agentic（不收窄职责，加门禁与交付前审查）",
                           "chat": {"workers": 3, "gate": True, "review": True, "strict_objections": True}},
}
# Older runs and notes used letters; they still resolve so old result folders read correctly.
LEGACY_APPROACHES = {"A": "single-norepair", "B": "single-small", "B32": "single", "C": "workflow-basic",
                     "C16": "workflow-basic-budget", "D": "workflow", "E": "workflow-parallel-ask",
                     "DS": "workflow-handoff", "DP3": "workflow-drafts", "F": "agentic-open",
                     "F1": "agentic-open-serial", "F0": "agentic-open-fresh", "F+": "agentic-open-gated",
                     "G": "agentic"}


def resolve_approach(label: str) -> str:
    """A current name, or an old letter mapped to its current name."""
    label = label.strip()
    if label in APPROACHES:
        return label
    old = LEGACY_APPROACHES.get(label.upper()) or LEGACY_APPROACHES.get(label)
    if old:
        return old
    raise ValueError(f"unknown approach {label!r}; choose from {list(APPROACHES)}")


def approach_name(label: str) -> str:
    try:
        return APPROACHES[resolve_approach(label)]["name"]
    except ValueError:
        return label


METRICS = [
    ("schema_pass_rate", "格式通过率", "rate"), ("commonsense_pass_rate", "八项常识全过率", "rate"),
    ("hard_pass_rate", "隐藏约束全过率", "rate"), ("pass_rate", "整例通过率", "rate"),
    ("infra_errors", "网关/额度出错（条）", "number"), ("valid_pass_rate", "排除网关出错后的通过率", "rate"),
    ("first_pass_rate", "修复前通过率", "rate"), ("mean_model_calls", "平均模型轮数", "number"),
    ("mean_tool_calls", "平均工具次数", "number"), ("mean_total_tokens", "平均 token", "number"),
    ("mean_elapsed_seconds", "平均耗时（秒）", "number"),
    ("mean_self_checks", "平均自查次数", "number"), ("mean_asks", "平均提问次数", "number"),
    ("mean_cross_reviews", "平均交叉审查次数", "number"), ("mean_review_findings", "平均审查意见（保留）", "number"),
    ("consensus_rate", "三人达成一致率", "rate"), ("mean_turns", "平均发言次数", "number"),
    ("mean_hops", "平均互相 @ / 提问次数", "number"), ("mean_proposals", "平均提案版数", "number"),
    ("pingpong_blocks", "乒乓拦截（次）", "number"),
    ("mean_friction", "平均摩擦分（越低越顺）", "number"), ("mean_hints", "平均路由提示", "number"),
    ("mean_holds", "平均持球次数", "number"), ("mean_session_seals", "平均会话封存", "number"),
]


def fingerprint(package_root: Path) -> dict[str, Any]:
    """Hashes of every prompt and of all Python source, so a frozen result names its exact code."""
    root = Path(package_root)
    prompts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:16]
               for path in sorted((root / "prompts").glob("*.md"))}
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return {"prompts": prompts, "source_sha256": digest.hexdigest()[:16]}


def freeze(cases_path: Path, package_root: Path, *, source: str = "development") -> dict[str, Any]:
    """Step 4.1: copy a case list into frozen_evaluation once; refuse to freeze twice."""
    path = Path(cases_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("frozen"):
        raise ValueError(f"{path} is already frozen at {document.get('frozen_at')}; edit it by hand to unfreeze")
    cases = document.get(source)
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{path} has no nonempty list {source!r} to freeze")
    document.update(frozen_evaluation=cases, frozen=True,
                    frozen_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    frozen_from=source, frozen_code=fingerprint(package_root))
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": "ok", "frozen_cases": len(cases), **document["frozen_code"]}


def _format(value: float, kind: str) -> str:
    return f"{value:.1%}" if kind == "rate" else f"{value:g}"


def _cell(value: Any, kind: str, spread: Any = None) -> str:
    if value is None:
        return "—"
    text = _format(value, kind)
    if spread and spread[0] != spread[1]:
        text += f"（{_format(spread[0], kind)}–{_format(spread[1], kind)}）"
    return text


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of each metric over repeated runs, plus its (min, max) under '<metric>_range'."""
    result: dict[str, Any] = {"repeats": len(runs), "runs": runs}
    for key, _, kind in METRICS:
        values = [run.get(key) for run in runs if isinstance(run.get(key), (int, float))]
        if not values:
            result[key] = None
            continue
        mean = sum(values) / len(values)
        result[key] = round(mean, 3) if kind == "rate" else round(mean, 1)
        result[f"{key}_range"] = [min(values), max(values)]
    result["passed_per_run"] = [run.get("passed") for run in runs]
    return result


def case_outcomes(result: dict[str, Any]) -> list[bool] | None:
    """Per-case pass/fail of an approach (first run when repeated), in case order."""
    folder = result.get("batch_dir") or ((result.get("runs") or [{}])[0].get("batch_dir"))
    if not folder:
        return None
    path = Path(folder) / "summary.json"
    if not path.is_file():
        return None
    rows = json.loads(path.read_text(encoding="utf-8")).get("rows", [])
    return [bool(row.get("plan_passed")) for row in rows]


def significance(results: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    from .stats import bootstrap_ci, mcnemar

    outcomes = {label: case_outcomes(value) for label, value in results.items()}
    outcomes = {label: value for label, value in outcomes.items() if value}
    if not outcomes:
        return None
    ci = {label: bootstrap_ci(value) for label, value in outcomes.items()}
    labels = list(outcomes)
    pairs = {}
    reference = next((label for label in labels if label in ("workflow", "D")), labels[0])
    for label in labels:
        if label != reference and len(outcomes[label]) == len(outcomes[reference]):
            pairs[f"{reference} vs {label}"] = mcnemar(outcomes[reference], outcomes[label])
    return {"ci": {label: value for label, value in ci.items() if value}, "mcnemar": pairs}


def render_comparison(results: dict[str, dict[str, Any]], cases: int, code: dict[str, Any] | None, *,
                      interrupted: bool = False) -> str:
    labels = list(results)
    repeats = max((results[label].get("repeats", 1) for label in labels), default=1)
    lines = ["# 对照实验结果", "", f"样本数：{cases}（分母为全部样本，没交出行程或出错按未通过计）", ""]
    if interrupted:
        lines += ["> **这次对照被中断，没有跑完。** 被中断的那一轮不计入平均；"
                  "完全没跑完的做法显示为「—」。不要把这张表当作结论。", ""]
    partial = [f"{label}（只完成 {results[label].get('complete_runs', 0)} 轮）" for label in labels
               if results[label].get("incomplete")]
    if partial:
        lines += ["未完成：" + "、".join(partial), ""]
    if repeats > 1:
        lines += [f"每种做法跑 {repeats} 次，表中是平均值，括号里是最低–最高。", ""]
    lines += [
             "| 指标 | " + " | ".join(f"{label} {approach_name(label)}" for label in labels) + " |",
             "|---|" + "---|" * len(labels)]
    for key, title, kind in METRICS:
        lines.append(f"| {title} | " + " | ".join(_cell(results[label].get(key), kind,
                                                          results[label].get(f"{key}_range"))
                                                    for label in labels) + " |")
    tests = significance(results)
    if tests:
        lines += ["", "## 统计检验（阶段 9）", "",
                  "95% 置信区间：对样本有放回重抽 2000 次得到的整例通过率区间。McNemar：同一批样本逐例配对，"
                  "b = 前者过后者没过，c = 反过来；p < 0.05 才说差异不是偶然。", ""]
        lines += [f"- {label}：通过率 95% 区间 {_format(low, 'rate')}–{_format(high, 'rate')}"
                  for label, (low, high) in tests["ci"].items()]
        lines += [f"- {pair}：b={test['b']}，c={test['c']}，p={test['p_value']}"
                  for pair, test in tests["mcnemar"].items()]
    lines += ["", "各做法的逐例结果见同目录下 " + "、".join(f"{label}/" for label in labels) + " 的 summary.md。"]
    if code:
        lines += ["", f"代码指纹：source {code.get('source_sha256')}；prompts "
                      + json.dumps(code.get("prompts", {}), ensure_ascii=False)]
    lines.append("")
    return "\n".join(lines)


def run_compare(config: Config, cases: list[dict[str, str]], runners: dict[str, RunOne], *,
                code: dict[str, Any] | None = None,
                progress: Callable[[str], None] | None = None, workers: int = 1,
                repeats: int = 1, resume: Path | None = None, folder: Path | None = None,
                stop: threading.Event | None = None) -> dict[str, Any]:
    """resume=<compare folder>: keep every finished case, rerun only interrupted and
    gateway-failed ones (status "error"), then rebuild the table from all rows.
    folder: where a new comparison is written (default runs/compare-<time>).
    stop: set it from another thread (the web page's stop button) to end the comparison
    like a Ctrl+C: running cases stop, the rest are left for resume."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if resume is not None:
        folder = Path(resume)
        if not folder.is_dir():
            raise ValueError(f"{folder} is not a compare folder")
    else:
        folder = Path(folder or Path(config.runs_dir) / f"compare-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}")
        folder.mkdir(parents=True, exist_ok=False)
    results: dict[str, dict[str, Any]] = {}
    stop = stop or threading.Event()  # one Ctrl+C stops every remaining run and approach
    interrupted = forced = False
    for label, run_one in runners.items():
        name = f"{label} {approach_name(label)}"
        complete, broken = [], []
        for number in range(1, repeats + 1):
            if progress:
                progress(f"== 做法 {name}" + (f"，第 {number}/{repeats} 次" if repeats > 1 else ""))
            batch_folder = folder / label / f"run{number}" if repeats > 1 else folder / label
            earlier = resume is not None and (batch_folder / "batch.json").is_file()
            run = run_batch(config, cases, run_one, label=name + (f" · 第 {number} 次" if repeats > 1 else ""),
                            progress=progress, workers=workers, stop=stop,
                            folder=None if earlier else batch_folder, resume=batch_folder if earlier else None)
            if run.get("status") == "interrupted":
                broken.append(run["batch_dir"])
                interrupted, forced = True, bool(run.get("forced"))
                break
            complete.append(run)
        if complete:  # an interrupted run never enters the means
            results[label] = complete[0] if repeats == 1 else aggregate(complete)
        else:
            results[label] = {"repeats": 0, **{key: None for key, _, _ in METRICS}}
        if broken or len(complete) < repeats:
            results[label].update(incomplete=True, complete_runs=len(complete), interrupted_runs=broken)
        if interrupted:
            break
    (folder / "results.json").write_text(json.dumps({"cases": len(cases), "repeats": repeats, "code": code,
                                                     "interrupted": interrupted, "results": results},
                                                    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "results.md").write_text(render_comparison(results, len(cases), code, interrupted=interrupted),
                                       encoding="utf-8")
    result = {"status": "interrupted" if interrupted else "ok", "compare_dir": str(folder),
              "pass_rate": {label: (None if value.get("incomplete") and not value.get("complete_runs")
                                    else value["pass_rate"]) for label, value in results.items()}}
    if interrupted:
        result["note"] = ("中断了：只有跑完的轮次算进通过率；没跑完的做法记为 null。"
                          "这次的结果不完整，请重新跑一遍完整的 compare。")
        result["incomplete"] = {label: value.get("complete_runs", 0) for label, value in results.items()
                                if value.get("incomplete")}
    if forced:
        result["forced"] = True
    return result
