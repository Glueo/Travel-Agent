from pathlib import Path

import pytest

from travel_agent import provider
from travel_agent.roles import ROLE_TOOLS

UPSTREAM = Path(__file__).resolve().parents[2] / "data/upstream/ChinaTravel/ChinaTravel-main"

SELECT = {
    "name": "attractions_select",
    "description": "Filter city attractions with a structured predicate.",
    "inputSchema": {"type": "object", "required": ["city", "key", "op", "value"],
                    "properties": {"city": {"type": "string"}, "key": {"type": "string"},
                                   "op": {"type": "string"}, "value": {}},
                    "additionalProperties": False},
}
GOTO = {
    "name": "goto",
    "description": "Route between two POIs.",
    "inputSchema": {"type": "object", "required": ["city", "start", "end"],
                    "properties": {"city": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"}}},
}


class FakeService:
    def __init__(self, result):
        self.result = result

    def catalog(self):
        return self.result


def test_catalog_entry_becomes_openai_function_with_paging():
    tool = provider.to_openai_tool(SELECT)
    assert tool["type"] == "function"
    function = tool["function"]
    assert function["name"] == "attractions_select"
    assert function["parameters"]["required"] == ["city", "key", "op", "value"]
    assert {"offset", "limit", "filters", "sort_by"} <= set(function["parameters"]["properties"])


def test_conversion_does_not_modify_the_catalog():
    provider.to_openai_tool(SELECT)
    assert "limit" not in SELECT["inputSchema"]["properties"]


def test_non_tabular_tool_gets_no_paging():
    properties = provider.to_openai_tool(GOTO)["function"]["parameters"]["properties"]
    assert set(properties) == {"city", "start", "end"}


def test_paging_name_clash_is_rejected():
    clash = {**SELECT, "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer"}}}}
    with pytest.raises(ValueError, match="collide"):
        provider.to_openai_tool(clash)


def test_tool_schemas_reports_unavailable_catalog():
    with pytest.raises(RuntimeError, match="unavailable"):
        provider.tool_schemas(FakeService({"status": "timeout", "error": "worker timed out"}))


def test_tool_schemas_converts_every_tool():
    schemas = provider.tool_schemas(FakeService({"status": "ok", "tools": [SELECT, GOTO]}))
    assert [s["function"]["name"] for s in schemas] == ["attractions_select", "goto"]


def test_split_arguments_applies_defaults_and_caps_limit():
    args = {"city": "杭州", "key": "price", "op": "le", "value": 500, "limit": 999, "sort_by": "price"}
    tool_args, paging = provider.split_arguments("accommodations_select", args)
    assert tool_args == {"city": "杭州", "key": "price", "op": "le", "value": 500}
    assert paging == {"offset": 0, "limit": provider.MAX_LIMIT, "filters": None, "sort_by": "price"}


def test_split_arguments_for_route_tool_has_no_paging():
    tool_args, paging = provider.split_arguments("goto", {"city": "杭州", "start": "a", "end": "b", "limit": 5})
    assert tool_args == {"city": "杭州", "start": "a", "end": "b"}
    assert paging == {}


@pytest.mark.integration
@pytest.mark.parametrize("role", ["guide", "driver", "steward", "planner"])
def test_real_catalog_matches_role_permissions(role):
    from travel_agent.tools import ToolService
    schemas = provider.tool_schemas(ToolService(UPSTREAM, role=role))
    names = {s["function"]["name"] for s in schemas}
    assert names == set(ROLE_TOOLS[role])
    for schema in schemas:
        function = schema["function"]
        assert function["description"]
        assert function["parameters"]["type"] == "object"
