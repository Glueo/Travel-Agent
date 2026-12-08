import importlib.util
import json
from pathlib import Path
from dataclasses import replace

import pytest

pytestmark = pytest.mark.integration


def test_offline_smoke_records_truthful_negative_fixture_and_provenance(tmp_path):
    assert importlib.util.find_spec("travel_agent.experiment") is not None, "experiment harness missing"
    from travel_agent.config import load_config
    from travel_agent.experiment import smoke
    config = replace(load_config(Path(__file__).resolve().parents[1] / "travel.toml"), runs_dir=tmp_path / "runs")
    outcome = smoke(config)
    assert outcome["status"] == "ok"
    path = Path(outcome["run_dir"])
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["mode"] == "fixture"
    assert manifest["status"] == "invalid"
    assert manifest["summary"]["model_calls"] == 0
    assert json.loads((path / "report.json").read_text())["passed"] is False
    assert json.loads((path / "provenance.json").read_text())["source_fingerprint"]["raw_files"]["easy.csv"]
    planner = json.loads((path / "planner/input.json").read_text())
    assert "hard_logic_py" not in planner
    assert "constraints" not in planner
    assert (path / "report.md").is_file()
    assert (path / "events.jsonl").is_file()


def test_markdown_report_includes_dsl_input_mutation_error():
    from travel_agent.experiment import render_report
    report = {
        "passed": False, "status": "ok", "preflight": {"errors": []},
        "schema": {"passed": True, "errors": []}, "commonsense": [],
        "hard_constraints": {"status": "error", "results": [True],
                             "error": "official DSL changed the plan during evaluation"},
    }
    assert report["hard_constraints"]["error"] in render_report(report, "fixture", "测试")
