"""Ctrl+C during batch / compare: one interrupt stops everything, and half-finished runs are not results."""

import _thread
import json
import threading
from pathlib import Path

from travel_agent.batch import run_batch
from travel_agent.compare import run_compare
from tests_helpers import fake_config

CASES = [{"split": "easy", "uid": f"a{index}"} for index in range(1, 5)] + [{"split": "human", "uid": "h1"}]


def outcome(passed, cancelled=False):
    return {"status": "cancelled" if cancelled else "passed" if passed else "exhausted", "plan_passed": passed,
            "model_calls": 3, "tool_calls": 5, "total_tokens": 100, "elapsed_seconds": 1.0}


def interrupting_runner(on_uid="a2"):
    """Passes every case; on `on_uid` it presses Ctrl+C, then behaves like a loop that honours cancel."""
    seen = []

    def run_one(config, case, cancel=None):
        seen.append(case.planner.uid)
        if case.planner.uid == on_uid:
            _thread.interrupt_main()
            assert cancel is not None and cancel.wait(5)  # the batch told this running case to stop
            return outcome(False, cancelled=True)
        return outcome(True)
    return run_one, seen


def test_parallel_batch_stops_starting_cases_and_tells_running_ones_to_stop(tmp_path):
    run_one, seen = interrupting_runner()
    result = run_batch(fake_config(tmp_path), CASES, run_one, folder=tmp_path / "b", workers=2)
    assert result["status"] == "interrupted" and result["interrupted"] is True
    assert len(seen) < len(CASES)  # cases after the interrupt never started
    assert "被中断" in (tmp_path / "b/summary.md").read_text(encoding="utf-8")
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("travel-batch")]


def test_serial_batch_interrupt_is_reported(tmp_path):
    run_one, seen = interrupting_runner("a1")

    def serial(config, case, cancel=None):  # in the main thread, Ctrl+C lands in the case itself
        if case.planner.uid == "a1":
            raise KeyboardInterrupt
        return outcome(True)

    result = run_batch(fake_config(tmp_path), CASES, serial, folder=tmp_path / "s")
    assert result["status"] == "interrupted" and result["finished"] == len(CASES)
    assert result["statuses"] == {"cancelled": len(CASES)}


def test_compare_stops_at_the_first_interrupt_and_leaves_broken_runs_out(tmp_path):
    run_d, _ = interrupting_runner("a3")
    runners = {"A": lambda config, case, cancel=None: outcome(case.planner.uid != "a1"),
               "D": run_d,
               "E": lambda config, case, cancel=None: outcome(True)}
    result = run_compare(fake_config(tmp_path), CASES, runners, workers=2, repeats=2)
    assert result["status"] == "interrupted"
    assert result["pass_rate"]["A"] == round(4 / 5, 3)  # both A runs finished and count
    assert result["pass_rate"]["D"] is None  # D's only run was cut short: no number at all
    assert "E" not in result["pass_rate"]  # E never started
    folder = Path(result["compare_dir"])
    saved = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert saved["interrupted"] is True and saved["results"]["D"]["incomplete"] is True
    assert not (folder / "D" / "run2").exists()
    assert "被中断" in (folder / "results.md").read_text(encoding="utf-8")


def test_old_two_argument_runners_still_work(tmp_path):
    result = run_batch(fake_config(tmp_path), CASES[:2], lambda config, case: outcome(True),
                       folder=tmp_path / "o", workers=2)
    assert result["status"] == "ok" and result["pass_rate"] == 1.0


def test_gateway_failures_are_errors_left_out_of_the_valid_rate_and_resumed(tmp_path):
    config = fake_config(tmp_path)
    calls, attempts = [], []

    def flaky(config, case, cancel=None):
        calls.append(case.planner.uid)
        attempts.append(case.planner.uid)
        if case.planner.uid in ("a1", "a2") and attempts.count(case.planner.uid) == 1:
            error = ("driver: model call failed: gateway unreachable: timed out (after 3 attempts)"
                     if case.planner.uid == "a1" else "steward: model call failed: gateway returned HTTP 401")
            return {"status": "failed", "plan_passed": False, "error": error}
        if case.planner.uid == "a3":
            return {"status": "failed", "plan_passed": False, "error": "driver: reached 16 model calls"}
        return outcome(True)

    first = run_compare(config, CASES, {"D": flaky})
    folder = Path(first["compare_dir"])
    summary = json.loads((folder / "results.json").read_text(encoding="utf-8"))["results"]["D"]
    assert summary["infra_errors"] == 2 and summary["valid_cases"] == 3
    assert summary["pass_rate"] == 0.4 and summary["valid_pass_rate"] == round(2 / 3, 3)
    assert "网关/额度出错" in (folder / "results.md").read_text(encoding="utf-8")

    calls.clear()
    again = run_compare(config, CASES, {"D": flaky}, resume=folder)
    assert sorted(calls) == ["a1", "a2"]  # only the gateway failures ran again; a3 is the agent's own failure
    assert again["compare_dir"] == str(folder) and again["pass_rate"]["D"] == 0.8


def test_old_rows_saved_as_failed_are_reclassified_on_resume():
    from travel_agent.batch import classify
    old = {"status": "failed", "plan_passed": False, "error": "driver: model call failed: gateway unreachable: x"}
    assert classify(old)["status"] == "error" and classify(classify(old))["agent_status"] == "failed"
    bad_request = {"status": "failed", "plan_passed": False, "error": "gateway returned HTTP 400 (after 1 attempts)"}
    assert classify(bad_request)["status"] == "failed"
