"""Steps 4.1-4.2: freezing the evaluation set and the comparison table, without models."""

import json
from pathlib import Path

import pytest

from travel_agent.compare import fingerprint, freeze, run_compare
from tests_helpers import fake_config

ROOT = Path(__file__).resolve().parents[1]

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "travel_agent"


def write_cases(path):
    path.write_text(json.dumps({"development": [{"split": "easy", "uid": "a1"}, {"split": "human", "uid": "h1"}],
                                "frozen_evaluation": [], "frozen": False}), encoding="utf-8")


def test_freeze_copies_the_list_records_code_and_refuses_twice(tmp_path):
    path = tmp_path / "cases.json"
    write_cases(path)
    result = freeze(path, PACKAGE)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert result["frozen_cases"] == 2 and document["frozen"] is True
    assert document["frozen_evaluation"] == document["development"]
    assert "planner.md" in document["frozen_code"]["prompts"] and document["frozen_code"]["source_sha256"]
    with pytest.raises(ValueError, match="already frozen"):
        freeze(path, PACKAGE)


def test_fingerprint_changes_when_a_prompt_changes(tmp_path):
    package = tmp_path / "pkg"
    (package / "prompts").mkdir(parents=True)
    (package / "a.py").write_text("x = 1")
    (package / "prompts" / "p.md").write_text("one")
    before = fingerprint(package)
    (package / "prompts" / "p.md").write_text("two")
    after = fingerprint(package)
    assert before["prompts"] != after["prompts"] and before["source_sha256"] == after["source_sha256"]


def outcome(passed, first=False, schema=True, common=True, hard=True, calls=10):
    return {"status": "passed" if passed else "exhausted", "plan_passed": passed, "first_passed": first,
            "schema_passed": schema, "commonsense_passed": common, "hard_passed": hard,
            "model_calls": calls, "tool_calls": 20, "total_tokens": 1000, "elapsed_seconds": 50.0}


def test_compare_counts_every_case_for_every_approach(tmp_path):
    config = fake_config(tmp_path)
    cases = [{"split": "easy", "uid": "a1"}, {"split": "human", "uid": "h1"}]
    runners = {
        "A": lambda config, case: outcome(False, common=False, hard=False),
        "B": lambda config, case: outcome(case.planner.uid == "a1"),
        "C": lambda config, case: (_ for _ in ()).throw(RuntimeError("boom")),
    }
    result = run_compare(config, cases, runners, code={"source_sha256": "abc"})
    assert result["pass_rate"] == {"A": 0.0, "B": 0.5, "C": 0.0}
    folder = Path(result["compare_dir"])
    table = (folder / "results.md").read_text(encoding="utf-8")
    assert "| 整例通过率 | 0.0% | 50.0% | 0.0% |" in table
    assert "| 格式通过率 | 100.0% | 100.0% | 0.0% |" in table
    assert (folder / "C" / "summary.md").is_file() and "abc" in table
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert data["results"]["C"]["statuses"] == {"error": 2}


def test_repeats_report_mean_and_range(tmp_path):
    config = fake_config(tmp_path)
    cases = [{"split": "easy", "uid": "a1"}, {"split": "human", "uid": "h1"}]
    calls = {"n": 0}

    def flaky(config, case):  # passes a1 only on the first of two runs
        calls["n"] += 1
        return outcome(case.planner.uid == "a1" and calls["n"] <= 2)

    result = run_compare(config, cases, {"B": flaky, "D": lambda config, case: outcome(True)}, repeats=2)
    folder = Path(result["compare_dir"])
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    b = data["results"]["B"]
    assert data["repeats"] == 2 and b["repeats"] == 2 and b["passed_per_run"] == [1, 0]
    assert b["pass_rate"] == 0.25 and b["pass_rate_range"] == [0.0, 0.5]
    assert result["pass_rate"] == {"B": 0.25, "D": 1.0}
    table = (folder / "results.md").read_text(encoding="utf-8")
    assert "跑 2 次" in table and "| 整例通过率 | 25.0%（0.0%–50.0%） | 100.0% |" in table
    assert (folder / "B" / "run2" / "summary.md").is_file()


def test_workflow_basic_budget_is_plain_team_with_the_collab_driver_budget(tmp_path, monkeypatch):
    from travel_agent import cli
    from travel_agent.compare import APPROACHES
    from travel_agent.config import load_config
    seen = {}
    monkeypatch.setattr(cli, "run_team", lambda config, case, **kw: seen.update(kw) or {"status": "passed"})
    config = load_config(ROOT / "travel.toml")
    spec = APPROACHES["workflow-basic-budget"]
    cli.make_runner(spec["mode"], spec["max_repairs"], "user", None, spec["driver_budget"])(config, None)
    assert "collaborate" not in seen and seen["driver"].limits.max_model_calls == 16
    assert seen["driver"].limits.max_tool_calls == 50
    assert cli.parser().parse_args(["compare", "--approaches", "single,workflow-basic-budget,workflow", "--repeats", "3"]).repeats == 3
    from travel_agent.compare import resolve_approach
    assert resolve_approach("C16") == "workflow-basic-budget" and resolve_approach("g") == "agentic"  # old letters still read
