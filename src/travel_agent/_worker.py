"""Trusted local ChinaTravel worker. stdout is exactly one JSON response."""

import contextlib
from copy import deepcopy
import json
from pathlib import Path
import sys


CHECK_NAMES = (
    "Is_activity_grounded", "Is_intercity_transport_correct", "Is_attractions_correct",
    "Is_hotels_correct", "Is_restaurants_correct", "Is_transport_correct",
    "Is_time_correct", "Is_space_correct",
)


def evaluate(payload):
    from jsonschema.validators import validator_for
    from chinatravel.symbol_verification import commonsense_constraint as common
    from chinatravel.symbol_verification import hard_constraint as hard

    root = Path(payload["upstream_root"])
    plan, query, codes = payload["plan"], payload["query"], payload["constraints"]
    schema = json.loads((root / "chinatravel/evaluation/output_schema.json").read_text())
    validator_type = validator_for(schema)
    validator_type.check_schema(schema)
    errors = [
        {"path": "/" + "/".join(map(str, error.absolute_path)), "message": error.message}
        for error in validator_type(schema).iter_errors(plan)
    ]
    report = {"schema": {"passed": not errors, "errors": errors}, "commonsense": []}
    common._set_tool_lang("zh")
    hard._set_tool_lang("zh")
    for name in CHECK_NAMES:
        if errors:
            result = {"name": name, "status": "not_evaluated", "passed": False, "messages": ["schema failed"]}
        else:
            try:
                table, messages = getattr(common, name)(query, deepcopy(plan), verbose=False)
                flags = {str(key): int(value) for key, value in table.iloc[0].items()}
                result = {
                    "name": name, "status": "evaluated", "passed": bool(flags) and all(v == 0 for v in flags.values()),
                    "flags": flags, "messages": messages,
                }
            except Exception as exc:
                result = {"name": name, "status": "error", "passed": False, "messages": [f"{type(exc).__name__}: {exc}"]}
        report["commonsense"].append(result)
    if codes and not errors:
        evaluated_plan = deepcopy(plan)
        results = hard.evaluate_constraints_py(codes, evaluated_plan, verbose=False)
        input_unchanged = evaluated_plan == plan
        report["hard_constraints"] = {
            "status": "evaluated" if input_unchanged else "error",
            "passed": input_unchanged and len(results) == len(codes) and all(results),
            "count": len(codes), "results": results,
            "input_unchanged": input_unchanged,
            "semantics": "False means violation or official DSL evaluation error",
        }
        if not input_unchanged:
            report["hard_constraints"]["error"] = "official DSL changed the plan during evaluation"
    else:
        report["hard_constraints"] = {
            "status": "not_evaluated", "passed": False, "count": len(codes), "results": [],
            "reason": "schema failed" if errors else "no benchmark constraints supplied",
        }
    report["official_passed"] = (
        report["schema"]["passed"] and report["hard_constraints"]["passed"]
        and all(check["passed"] for check in report["commonsense"])
    )
    return report


def main():
    try:
        payload = json.load(sys.stdin)
        sys.path.insert(0, payload["upstream_root"])
        with contextlib.redirect_stdout(sys.stderr):
            if payload["operation"] == "evaluate":
                result = evaluate(payload)
            elif payload["operation"] == "tool_catalog":
                from _tool_worker import catalog
                result = catalog()
            elif payload["operation"] == "tool":
                from _tool_worker import execute_tool
                result = execute_tool(payload)
            else:
                raise ValueError("unknown worker operation")
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
