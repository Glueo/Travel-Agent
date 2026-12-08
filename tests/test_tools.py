import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
UPSTREAM = Path(__file__).resolve().parents[2] / "data/upstream/ChinaTravel/ChinaTravel-main"


def service(role="planner"):
    assert importlib.util.find_spec("travel_agent.tools") is not None, "tool service missing"
    from travel_agent.tools import ToolService
    return ToolService(UPSTREAM, role=role)


def test_queries_have_explicit_independent_pages():
    tools = service()
    args = {"city": "苏州", "key": "type", "op": "eq", "value": "园林"}
    page1 = tools.call("attractions_select", args, limit=10)
    tools.call("accommodations_select", {"city": "杭州", "key": "price", "op": "le", "value": 500})
    page2 = tools.call("attractions_select", args, offset=10, limit=10)
    assert page1["status"] == page2["status"] == "ok"
    assert page1["total_count"] == page2["total_count"] == 30
    assert page1["query_id"] == page2["query_id"]
    assert page1["has_more"] is True
    assert page2["returned_count"] == 10
    assert not ({r["id"] for r in page1["data"]} & {r["id"] for r in page2["data"]})


def test_multi_condition_filter_uses_full_result_before_paging():
    result = service().call(
        "accommodations_select", {"city": "杭州", "key": "price", "op": "le", "value": 500},
        filters=[{"field": "featurehoteltype", "op": "eq", "value": "湖景房"}],
        sort_by="price", limit=2,
    )
    assert result["status"] == "ok"
    assert result["total_count"] == 6
    assert len(result["data"]) == 2
    assert all(r["price"] <= 500 and r["featurehoteltype"] == "湖景房" for r in result["data"])
    assert result["data"][0]["price"] <= result["data"][1]["price"]


def test_failures_and_permissions_are_explicit():
    tools = service("guide")
    assert tools.call("china_travel_load_query", {})["status"] == "forbidden"
    assert tools.call("next_page", {})["status"] == "forbidden"
    assert tools.call("goto", {})["status"] == "forbidden"
    assert tools.call("attractions_select", {"city": "杭州", "key": "missing", "op": "eq", "value": 1})["status"] == "invalid_input"
    assert tools.call("poi_lat_lon_search", {"city": "杭州", "name": "__absent__"})["status"] == "not_found"
    assert tools.call("attractions_select", {"city": "杭州", "key": "name", "op": "eq", "value": "__absent__"})["status"] == "empty"
    names = {tool["name"] for tool in tools.catalog()["tools"]}
    assert "attractions_select" in names
    assert "china_travel_load_query" not in names
    assert "goto" not in names


def test_train_missing_prices_are_null_and_counted():
    result = service("driver").call("intercity_transport_select", {
        "start_city": "上海", "end_city": "杭州", "intercity_type": "train",
    }, limit=500)
    assert result["status"] == "ok"
    assert result["total_count"] == 229
    assert result["missing_price_count"] == 1
    assert sum(r["Cost"] is None for r in result["data"]) == 1


@pytest.mark.parametrize("filters", [False, {}, "wrong"])
def test_malformed_filters_fail_without_becoming_unfiltered_query(filters):
    result = service().call(
        "attractions_select", {"city": "杭州", "key": "price", "op": "le", "value": 50},
        filters=filters,
    )
    assert result["status"] == "invalid_input"
