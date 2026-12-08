"""Official tool execution inside the trusted worker process."""

import hashlib
import json
import math

from roles import ROLE_TOOLS


def catalog():
    from agent_env.tools import TOOL_SPECS
    return {"tools": [TOOL_SPECS[name].to_mcp_tool() for name in sorted(ROLE_TOOLS["planner"])]}


def execute_tool(payload):
    from agent_env.tools import TOOL_SPECS, normalize_arguments
    from chinatravel.environment.world_env import WorldEnv
    from jsonschema import Draft7Validator
    import pandas as pd

    name = payload["name"]
    if name not in ROLE_TOOLS["planner"]:
        return {"status": "forbidden", "error": "only inventory tools are exposed"}
    spec = TOOL_SPECS[name]
    if not isinstance(payload["arguments"], dict):
        return {"status": "invalid_input", "error": "arguments must be an object"}
    arguments = normalize_arguments(spec, payload["arguments"])
    errors = [error.message for error in Draft7Validator(spec.input_schema).iter_errors(arguments)]
    if errors:
        return {"status": "invalid_input", "error": "; ".join(errors)}
    try:
        env = WorldEnv(lang="zh")
        # Resolve named POIs first; upstream strings can otherwise masquerade as success.
        names = [arguments[key] for key in ("point", "name", "start", "end") if key in arguments]
        if "city" in arguments:
            for point in names:
                found = env.poi.search(arguments["city"], point)
                if isinstance(found, str):
                    return {"status": "not_found", "error": found}
        output = spec.executor(env, arguments)
        if isinstance(output, str):
            return {"status": "invalid_input", "error": output}
        filters = payload["filters"]
        if not isinstance(filters, list):
            raise ValueError("filters must be a list")
        query = {"name": name, "arguments": arguments, "filters": filters, "sort_by": payload["sort_by"]}
        query_id = hashlib.sha256(json.dumps(query, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        base = {"query_id": query_id, "source": "ChinaTravel sandbox zh", "tool": name}
        if isinstance(output, pd.DataFrame):
            frame = apply_filters(output, filters, payload["sort_by"])
            total = len(frame)
            price_column = "price" if "price" in frame.columns else "Cost" if "Cost" in frame.columns else None
            missing = int(frame[price_column].isna().sum()) if price_column else 0
            page = frame.iloc[payload["offset"]:payload["offset"] + payload["limit"]]
            return {
                **base, "status": "ok" if len(page) else "empty", "data": json_safe(page.to_dict("records")),
                "columns": list(frame.columns), "total_count": total, "returned_count": len(page),
                "offset": payload["offset"], "limit": payload["limit"],
                "has_more": payload["offset"] + len(page) < total,
                "missing_price_count": missing,
            }
        if filters or payload["sort_by"] is not None or payload["offset"]:
            raise ValueError("filter/sort/offset require a tabular result")
        return {**base, "status": "ok", "data": json_safe(output)}
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        return {"status": "invalid_input", "error": f"{type(exc).__name__}: {exc}"}


OPS = ("eq", "ne", "le", "lt", "ge", "gt", "contains")


def apply_filters(frame, filters, sort_by):
    """Our filters and sort on a tool's table, with errors the model can act on.

    Fixed after the 12/2 comparison run: a numeric column compared with a string
    ("800") raised a pandas TypeError the model could not understand, and an unknown
    column ("price" on train results, whose column is "Cost") raised a bare KeyError.
    Numeric strings are now converted; anything else names the field and the
    available columns, so the model can correct itself.
    """
    import pandas as pd

    frame = frame.copy()
    columns = list(frame.columns)
    for rule in filters:
        if not isinstance(rule, dict) or set(rule) != {"field", "op", "value"}:
            raise ValueError("each filter needs field, op, value")
        field, op, value = rule["field"], rule["op"], rule["value"]
        if field not in frame.columns:
            raise ValueError(f"filter field {field!r} is not a column of this result; columns: {columns}")
        if op not in OPS:
            raise ValueError(f"unsupported filter op {op!r}; use one of {list(OPS)}")
        column = frame[field]
        if op != "contains" and pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            if isinstance(value, str):
                try:
                    value = float(value.strip())
                except ValueError:
                    raise ValueError(f"filter field {field!r} is numeric; value must be a number, got {value!r}") from None
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"filter field {field!r} is numeric; value must be a number, got {value!r}")
        if op == "contains":
            mask = column.astype(str).str.contains(str(value), regex=False)
        else:
            try:
                mask = getattr(column, op)(value)
            except TypeError:
                raise ValueError(f"cannot compare field {field!r} with {value!r} using {op}") from None
        frame = frame[column.notna() & mask]
    if sort_by is not None:
        if sort_by not in frame.columns:
            raise ValueError(f"sort_by {sort_by!r} is not a column of this result; columns: {columns}")
        frame = frame.sort_values(sort_by, kind="stable", na_position="last")
    return frame


def json_safe(value):
    if isinstance(value, type):  # e.g. the column types that *_keys returns; check before .tolist
        return value.__name__
    if any(cls.__name__ == "dtype" for cls in type(value).__mro__):  # numpy dtype instances
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
