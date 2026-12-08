import importlib.util
import sys

import pytest


def run(source, tmp_path, timeout=5):
    assert importlib.util.find_spec("travel_agent.process") is not None, "process runner missing"
    from travel_agent.process import run_json_process
    return run_json_process([sys.executable, "-c", source], {"value": "你好"}, tmp_path, timeout)


def test_subprocess_drains_both_pipes_and_sends_json(tmp_path):
    result = run("import json,sys; print('x'*100000, file=sys.stderr); print(json.dumps(json.load(sys.stdin)))", tmp_path)
    assert result["status"] == "ok"
    assert result["result"] == {"value": "你好"}
    assert result["diagnostics"]


@pytest.mark.parametrize("source,status", [
    ("import sys; sys.exit(7)", "error"),
    ("print('not json')", "error"),
    ("import time; time.sleep(20)", "timeout"),
])
def test_process_failure_is_explicit(tmp_path, source, status):
    assert run(source, tmp_path, timeout=0.3)["status"] == status


def test_cancellation_reaps_the_child(tmp_path):
    from threading import Event, Timer
    from travel_agent.process import run_json_process
    stop = Event()
    timer = Timer(0.15, stop.set)
    timer.start()
    try:
        result = run_json_process(
            [sys.executable, "-c", "import time; time.sleep(20)"], {}, tmp_path, 5, cancel=stop,
        )
    finally:
        timer.join()
    assert result["status"] == "cancelled"
    assert result["returncode"] is not None


def test_nonfinite_json_is_rejected(tmp_path):
    assert run("print('{\"value\": NaN}')", tmp_path)["status"] == "error"
