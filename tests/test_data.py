import importlib
import importlib.util
from pathlib import Path

import csv
import pytest


@pytest.mark.integration
def test_real_query_has_a_separate_planner_view():
    assert importlib.util.find_spec("travel_agent.data") is not None, "query loader is missing"
    data = importlib.import_module("travel_agent.data")
    root = Path(__file__).resolve().parents[2] / "data"
    case = data.load_case(root, "easy", "e20241028160248698752")
    view = case.planner.to_dict()
    assert view == {
        "uid": "e20241028160248698752",
        "nature_language": "当前位置上海。我一个人想去杭州玩一天，预算1500人民币，请给我一个旅行规划。",
        "start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 1,
    }
    assert len(case.constraints) == 5
    assert all(isinstance(code, str) for code in case.constraints)
    view["days"] = 9
    assert case.planner.days == 1


def write_records(tmp_path, rows):
    folder = tmp_path / "raw"
    folder.mkdir()
    with (folder / "easy.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


def record(**changes):
    return {
        "uid": "example", "nature_language": " 原话保留 ",
        "start_city": "上海", "target_city": "杭州", "days": "1", "people_number": "1",
        "hard_logic_py": "['result=True']", "future_hidden_field": "secret",
        **changes,
    }


@pytest.mark.parametrize("changes", [
    {"days": "0"}, {"people_number": "-1"}, {"days": "1.5"},
    {"hard_logic_py": "__import__('os').getcwd()"},
    {"hard_logic_py": "[1]"}, {"hard_logic_py": "[]"},
    {"nature_language": ""},
])
def test_reject_invalid_records(tmp_path, changes):
    from travel_agent.data import load_case
    with pytest.raises(ValueError):
        load_case(write_records(tmp_path, [record(**changes)]), "easy", "example")


def test_exact_lookup_and_duplicate_rejection(tmp_path):
    from travel_agent.data import load_case
    root = write_records(tmp_path, [record(), record()])
    with pytest.raises(ValueError, match="duplicate"):
        load_case(root, "easy", "example")
    with pytest.raises(ValueError, match="not found"):
        load_case(root, "easy", "absent")
    with pytest.raises(ValueError, match="split"):
        load_case(root, "../../other", "example")


def test_unknown_source_columns_never_enter_planner_input(tmp_path):
    from travel_agent.data import load_case
    case = load_case(write_records(tmp_path, [record()]), "easy", "example")
    assert "future_hidden_field" not in case.planner.to_dict()
    assert case.planner.nature_language == " 原话保留 "
