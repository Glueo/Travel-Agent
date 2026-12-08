"""Stateless, role-scoped access to the official inventory."""

from pathlib import Path
from .official import call_worker
from .roles import ROLE_TOOLS


class ToolService:
    def __init__(self, upstream_root: Path, *, role: str = "planner", timeout: float = 30):
        if role not in ROLE_TOOLS:
            raise ValueError(f"unknown role: {role}")
        self.upstream_root = Path(upstream_root)
        self.role = role
        self.timeout = timeout

    def catalog(self) -> dict:
        result = call_worker(self.upstream_root, {"operation": "tool_catalog"}, self.timeout)
        if result["status"] == "ok":
            result["tools"] = [tool for tool in result["tools"] if tool["name"] in ROLE_TOOLS[self.role]]
        return result

    def call(self, name: str, arguments: dict, *, offset: int = 0, limit: int = 10,
             filters: list[dict] | None = None, sort_by: str | None = None) -> dict:
        if name not in ROLE_TOOLS[self.role]:
            return {"status": "forbidden", "error": f"{self.role} cannot call {name}"}
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 500:
            return {"status": "invalid_input", "error": "offset >= 0 and 1 <= limit <= 500 required"}
        if filters is not None and not isinstance(filters, list):
            return {"status": "invalid_input", "error": "filters must be a list"}
        return call_worker(self.upstream_root, {
            "operation": "tool", "name": name, "arguments": arguments,
            "offset": offset, "limit": limit, "filters": filters or [], "sort_by": sort_by,
        }, self.timeout)
