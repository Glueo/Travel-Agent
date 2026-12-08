"""Run the official ChinaTravel checks in an isolated Python process."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from .process import run_json_process
from .validation import preflight_plan


def call_worker(upstream_root: Path, payload: dict, timeout: float = 30) -> dict:
    root = Path(upstream_root).resolve()
    result = run_json_process(
        [sys.executable, "-B", str(Path(__file__).with_name("_worker.py"))],
        {**payload, "upstream_root": str(root)}, root, timeout,
        env={"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(root), "CHINATRAVEL_LANG": "zh"},
    )
    if result["status"] != "ok":
        return {"status": result["status"], "error": result.get("error", result["status"]), "diagnostics": result["diagnostics"]}
    return {"status": "ok", **result["result"], "diagnostics": result["diagnostics"]}


def validate_plan(
    *, upstream_root: Path, query: dict[str, Any], constraints: list[str], plan: dict[str, Any],
    timeout: float = 30,
) -> dict[str, Any]:
    """Return an auditable report; official code stays out of this process."""
    preflight = preflight_plan(plan, query)
    report = call_worker(
        upstream_root,
        {"operation": "evaluate", "query": query, "constraints": constraints, "plan": plan},
        timeout,
    )
    return {**report, "preflight": preflight, "passed": preflight["passed"] and report.get("official_passed", False)}
