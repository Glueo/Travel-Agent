"""Single-case workflow (steps 1.8, 2.3) with a fake provider, fake checks and a temporary run folder."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from travel_agent.config import Config, load_config
from travel_agent.contracts import AgentResult
from travel_agent.data import BenchmarkCase, PlannerInput
from travel_agent.workflow import run_single

REQUEST = PlannerInput(uid="u1", nature_language="上海去杭州玩一天", start_city="上海",
                       target_city="杭州", days=1, people_number=1)
CASE = BenchmarkCase(REQUEST, ("result = True",), Path("easy.csv"), "easy")
PLAN = {"people_number": 1, "start_city": "上海", "target_city": "杭州",
        "itinerary": [{"day": 1, "activities": [{"type": "attraction"}]}]}
USAGE = {"model_calls": 3, "tool_calls": 5, "prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100}
TRACE = [{"round": 1, "tool": "attractions_select", "arguments": {"city": "杭州"}, "status": "ok", "error": None}]


def config(tmp_path):
    return Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1")


def ready(_config):
    return {"ready": True, "checks": []}


def report(passed):
    return {"status": "ok", "passed": passed, "preflight": {"passed": True, "errors": []},
            "schema": {"passed": True, "errors": []}, "commonsense": [],
            "hard_constraints": {"status": "ok", "results": [passed]}}


class FakeProvider:
    model = "fake-model"

    def __init__(self, status="completed", output=PLAN, error=None):
        self.status, self.output, self.error = status, output, error
        self.tasks = []

    def invoke(self, task, tools, *, cancel):
        self.tasks.append((task, tools))
        proposal = {"text": "最终行程", "output": self.output, "error": self.error, "trace": TRACE,
                    "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]}
        return AgentResult(role=task.role, base_version=task.base_version, proposal=proposal,
                           status=self.status, usage=dict(USAGE))


class RecordingCheck:
    def __init__(self, passed=True):
        self.passed = passed
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return report(self.passed)


def run(tmp_path, provider=None, check=None, environment=ready):
    provider = provider or FakeProvider()
    check = check or RecordingCheck()
    outcome = run_single(config(tmp_path), CASE, provider, tools="fake-tools",
                         validate=check, check_environment=environment)
    return outcome, Path(outcome["run_dir"]), provider, check


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_completed_run_writes_every_artifact(tmp_path):
    outcome, path, _, _ = run(tmp_path)
    assert outcome["status"] == "passed" and outcome["plan_passed"] is True
    for name in ("manifest.json", "events.jsonl", "provenance.json", "planner/input.json",
                 "planner/result.json", "planner/messages.json", "evaluator/case.json",
                 "plans/v001.json", "reports/v001.json", "report.json", "report.md"):
        assert (path / name).is_file(), name
    manifest = read(path / "manifest.json")
    assert manifest["mode"] == "single+repair" and manifest["status"] == "passed"
    assert manifest["summary"]["model_calls"] == 3 and manifest["summary"]["tool_calls"] == 5
    assert manifest["summary"]["model"] == "fake-model"
    assert read(path / "plans/v001.json") == PLAN
    assert read(path / "planner/result.json")["trace"] == TRACE
    assert "本次模型调用：3" in (path / "report.md").read_text(encoding="utf-8")


def test_provider_sees_only_planner_input_and_checks_get_hidden_constraints(tmp_path):
    _, path, provider, check = run(tmp_path)
    task, tools = provider.tasks[0]
    assert (task.role, task.request, task.base_version, task.materials) == ("planner", REQUEST, 0, {})
    assert tools == "fake-tools"
    assert check.calls[0]["constraints"] == ["result = True"] and check.calls[0]["plan"] == PLAN
    assert "hard_logic_py" not in read(path / "planner/input.json")
    assert read(path / "evaluator/case.json")["visibility"] == "evaluation_only"


def test_invalid_plan_is_recorded_not_raised(tmp_path):
    outcome, path, _, _ = run(tmp_path, check=RecordingCheck(passed=False))
    assert outcome["status"] == "invalid" and outcome["plan_passed"] is False
    assert read(path / "manifest.json")["status"] == "invalid"


@pytest.mark.parametrize("status, output, expected", [
    ("failed", None, "failed"),
    ("budget_exhausted", None, "failed"),
    ("cancelled", None, "cancelled"),
])
def test_planner_without_plan_skips_checks_and_explains(tmp_path, status, output, expected):
    provider = FakeProvider(status=status, output=output, error="same tool error repeated 3 times")
    outcome, path, _, check = run(tmp_path, provider=provider)
    assert outcome["status"] == expected and outcome["planner_status"] == status
    assert check.calls == [] and not (path / "plans/v001.json").exists()
    assert "same tool error repeated 3 times" in (path / "report.md").read_text(encoding="utf-8")
    assert read(path / "manifest.json")["summary"]["model_calls"] == 3


def test_environment_not_ready_stops_before_model(tmp_path):
    outcome, path, provider, _ = run(tmp_path, environment=lambda _: {"ready": False, "checks": []})
    assert outcome["status"] == "error" and "not ready" in outcome["error"]
    assert provider.tasks == []
    assert read(path / "manifest.json")["summary"]["model_calls"] == 0


@pytest.mark.integration
def test_real_checks_with_fake_provider(tmp_path):
    root = Path(__file__).resolve().parents[1]
    real = replace(load_config(root / "travel.toml"), runs_dir=tmp_path / "runs")
    from travel_agent.data import load_case
    case = load_case(real.data_root, real.split, real.uid)
    empty_day = read(root / "fixtures/empty_day.json")
    outcome = run_single(real, case, FakeProvider(output=empty_day))
    assert outcome["status"] == "exhausted", outcome  # the fake "repairs" to the same empty day
    path = Path(outcome["run_dir"])
    assert read(path / "report.json")["passed"] is False
    assert "本次模型调用：6" in (path / "report.md").read_text(encoding="utf-8")
    problems = read(path / "feedback/v001.json")["problems"]
    assert any("城际交通" in problem for problem in problems)


# ---------------------------------------------------------------------------
# Step 2.3: bounded repair
# ---------------------------------------------------------------------------

BAD_PLAN = {**PLAN, "itinerary": [{"day": 1, "activities": []}]}
FIXED_PLAN = {**PLAN, "fixed": True}


def visible_failure():
    """An empty first day: preflight and the intercity check fail; hidden constraints pass."""
    return {"status": "ok", "passed": False,
            "preflight": {"passed": False, "errors": ["day 1 activities must be a nonempty list"]},
            "schema": {"passed": True, "errors": []},
            "commonsense": [{"name": "Is_intercity_transport_correct", "status": "evaluated", "passed": False,
                             "flags": {"Intercity transportation events must occur": 1},
                             "messages": ["It must contain intecity transport"]}],
            "hard_constraints": {"status": "evaluated", "passed": True, "results": [True]}}


def hidden_failure():
    """Every visible check passes; only the hidden constraint fails."""
    return {**report(False), "hard_constraints": {"status": "evaluated", "passed": False, "results": [False]}}


class ScriptedProvider(FakeProvider):
    """Returns the scripted outputs in order, one per invocation."""

    def __init__(self, *outputs, statuses=None):
        super().__init__()
        self.outputs = list(outputs)
        self.statuses = list(statuses or ["completed"] * len(outputs))

    def invoke(self, task, tools, *, cancel):
        self.output = self.outputs[len(self.tasks)]
        self.status = self.statuses[len(self.tasks)]
        return super().invoke(task, tools, cancel=cancel)


class ScriptedCheck(RecordingCheck):
    def __init__(self, *reports):
        super().__init__()
        self.reports = list(reports)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.reports[len(self.calls) - 1]


def repair_run(tmp_path, provider, check, **options):
    outcome = run_single(config(tmp_path), CASE, provider, tools="fake-tools", validate=check,
                         check_environment=ready, **options)
    return outcome, Path(outcome["run_dir"])


def test_wrong_then_right_passes_after_one_repair(tmp_path):
    provider = ScriptedProvider(BAD_PLAN, FIXED_PLAN)
    check = ScriptedCheck(visible_failure(), report(True))
    outcome, path = repair_run(tmp_path, provider, check)
    assert outcome["status"] == "passed" and outcome["first_passed"] is False and outcome["repairs_used"] == 1
    assert read(path / "plans/v001.json") == BAD_PLAN and read(path / "plans/v002.json") == FIXED_PLAN
    assert [call["plan"] for call in check.calls] == [BAD_PLAN, FIXED_PLAN]  # v002 gets a full re-check
    manifest = read(path / "manifest.json")
    assert manifest["status"] == "passed" and manifest["summary"]["final_version"] == 2
    assert manifest["summary"]["model_calls"] == 6 and manifest["summary"]["total_tokens"] == 200
    assert [item["stage"] for item in manifest["summary"]["invocations"]] == ["planner", "repair_1"]
    assert (path / "repair_1/messages.json").is_file() and read(path / "report.json")["passed"] is True


def test_repair_is_a_fresh_task_with_previous_plan_and_visible_problems(tmp_path):
    provider = ScriptedProvider(BAD_PLAN, FIXED_PLAN)
    repair_run(tmp_path, provider, ScriptedCheck(visible_failure(), report(True)))
    task, _ = provider.tasks[1]
    assert task.base_version == 1 and task.request == REQUEST
    repair = task.materials["repair"]
    assert repair["version"] == 1 and repair["plan"] == BAD_PLAN
    assert "第 1 天的 activities 必须是非空列表" in repair["feedback"]
    assert "result = True" not in str(task.materials) and "隐藏约束" not in repair["feedback"]


def test_wrong_twice_is_exhausted_and_keeps_both_versions(tmp_path):
    provider = ScriptedProvider(BAD_PLAN, BAD_PLAN)
    outcome, path = repair_run(tmp_path, provider, ScriptedCheck(visible_failure(), visible_failure()))
    assert outcome["status"] == "exhausted" and outcome["repairs_used"] == 1
    assert (path / "plans/v001.json").is_file() and (path / "plans/v002.json").is_file()
    assert read(path / "manifest.json")["summary"]["stop_reason"] == "repair_budget_used"
    assert len(provider.tasks) == 2  # max_repairs=1 means one repair, never a third invocation


def test_hidden_only_failure_does_not_trigger_repair_in_user_mode(tmp_path):
    provider = ScriptedProvider(PLAN)
    outcome, path = repair_run(tmp_path, provider, ScriptedCheck(hidden_failure()))
    assert outcome["status"] == "invalid" and len(provider.tasks) == 1
    assert read(path / "manifest.json")["summary"]["stop_reason"] == "no_visible_problems"
    assert not (path / "feedback").exists()


def test_oracle_mode_repairs_hidden_failure_and_labels_feedback(tmp_path):
    provider = ScriptedProvider(PLAN, FIXED_PLAN)
    outcome, path = repair_run(tmp_path, provider, ScriptedCheck(hidden_failure(), report(True)),
                               feedback_mode="oracle")
    assert outcome["status"] == "passed" and outcome["repairs_used"] == 1
    feedback = read(path / "feedback/v001.json")
    assert feedback["label"] == "oracle verifier feedback" and "result = True" in feedback["problems"][0]


def test_zero_repairs_is_the_stage_one_baseline(tmp_path):
    provider = ScriptedProvider(BAD_PLAN)
    outcome, path = repair_run(tmp_path, provider, ScriptedCheck(visible_failure()), max_repairs=0)
    assert outcome["status"] == "exhausted" and len(provider.tasks) == 1
    assert read(path / "manifest.json")["mode"] == "single"


def test_repair_without_plan_keeps_v001_as_the_answer(tmp_path):
    provider = ScriptedProvider(BAD_PLAN, None, statuses=["completed", "budget_exhausted"])
    outcome, path = repair_run(tmp_path, provider, ScriptedCheck(visible_failure()))
    assert outcome["status"] == "exhausted" and outcome["repairs_used"] == 1
    assert not (path / "plans/v002.json").exists() and read(path / "report.json")["passed"] is False
    assert read(path / "manifest.json")["summary"]["stop_reason"] == "repair_budget_exhausted"


def test_evaluator_error_is_not_repaired(tmp_path):
    provider = ScriptedProvider(PLAN)
    broken = {"status": "timeout", "error": "worker timed out", "passed": False,
              "preflight": {"passed": True, "errors": []}}
    outcome, _ = repair_run(tmp_path, provider, ScriptedCheck(broken))
    assert outcome["status"] == "error" and len(provider.tasks) == 1
