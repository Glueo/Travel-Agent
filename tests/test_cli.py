import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(*args, cwd=ROOT):
    return subprocess.run(
        [sys.executable, "-m", "travel_agent", "--config", str(ROOT / "travel.toml"), *args],
        cwd=cwd, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, timeout=30,
    )


@pytest.mark.integration
def test_cli_works_from_another_directory(tmp_path):
    result = invoke("query", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    planner = json.loads(result.stdout)
    assert planner["uid"] == "e20241028160248698752"
    assert "hard_logic_py" not in planner
    assert planner["days"] == 1


@pytest.mark.integration
def test_cli_reports_bad_uid_without_traceback():
    result = invoke("query", "--uid", "absent")
    assert result.returncode == 2
    assert "not found" in json.loads(result.stdout)["error"]
    assert "Traceback" not in result.stderr


@pytest.mark.integration
def test_cli_catalog_filters_unsafe_tools():
    result = invoke("tools", "--role", "driver")
    assert result.returncode == 0, result.stderr
    names = {item["name"] for item in json.loads(result.stdout)["tools"]}
    assert "goto" in names
    assert "china_travel_load_query" not in names


@pytest.mark.integration
def test_cli_run_with_unknown_uid_stops_before_any_model_call():
    result = invoke("run", "--uid", "absent")
    assert result.returncode == 2
    assert "not found" in json.loads(result.stdout)["error"]
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("status, passed, code", [
    ("passed", True, 0), ("exhausted", False, 1), ("invalid", False, 1), ("failed", False, 1),
    ("cancelled", False, 130), ("error", False, 2),
])
def test_run_exit_codes(status, passed, code):
    from travel_agent.cli import run_exit_code
    assert run_exit_code({"status": status, "plan_passed": passed}) == code


def test_batch_and_run_accept_repair_options():
    from travel_agent.cli import parser
    args = parser().parse_args(["batch", "--max-repairs", "0", "--feedback", "oracle"])
    assert (args.case_set, args.max_repairs, args.feedback) == ("development", 0, "oracle")
    assert parser().parse_args(["run"]).max_repairs == 1


def test_team_mode_and_comparison_commands_parse():
    from travel_agent.cli import parser
    args = parser().parse_args(["batch", "--mode", "team"])
    assert (args.mode, args.max_repairs, args.model) == ("team", 1, None)
    assert parser().parse_args(["compare", "--approaches", "single,workflow"]).case_set == "frozen_evaluation"
    assert parser().parse_args(["freeze"]).source == "development"


def test_team_mode_refuses_oracle_feedback():
    from travel_agent.cli import make_runner
    with pytest.raises(ValueError, match="team"):
        make_runner("team", 1, "oracle", None)


def test_runner_builds_role_providers_from_config(tmp_path, monkeypatch):
    from travel_agent import cli
    from travel_agent.config import load_config
    seen = {}
    monkeypatch.setattr(cli, "run_team", lambda config, case, **kw: seen.update(
        {role: kw[role].model for role in ("steward", "guide", "driver")}) or {"status": "passed"})
    config = load_config(ROOT / "travel.toml")
    cli.make_runner("team", 1, "user", None)(config, None)
    assert seen == {"steward": "auto/deepseek-v4.1-flash", "guide": "auto/kimi-k3", "driver": "auto/glm-5.3"}
