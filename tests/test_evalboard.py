"""Model settings from the page and batch evaluation (evalboard.py), without models or network."""

import json
from http.client import HTTPConnection
import os
from pathlib import Path
import threading
import time

import pytest

from travel_agent import evalboard, llm, server
from travel_agent.compare import run_compare
from travel_agent.config import Config
from tests_helpers import fake_config


def outcome(passed):
    return {"status": "passed" if passed else "exhausted", "plan_passed": passed, "first_passed": passed,
            "schema_passed": True, "commonsense_passed": True, "hard_passed": passed,
            "model_calls": 10, "tool_calls": 20, "total_tokens": 1000, "elapsed_seconds": 50.0}


# -- thinking level travels with the model name ---------------------------------------

def test_effort_suffix_becomes_reasoning_effort():
    body = json.loads(llm.build_request("auto/x#high", [{"role": "user", "content": "hi"}]).data)
    assert body["model"] == "auto/x" and body["reasoning_effort"] == "high"
    plain = json.loads(llm.build_request("auto/x", [{"role": "user", "content": "hi"}]).data)
    assert "reasoning_effort" not in plain


def test_unknown_effort_is_rejected_and_default_leaves_the_name_plain():
    with pytest.raises(ValueError):
        llm.build_request("auto/x#turbo", [{"role": "user", "content": "hi"}])
    assert llm.with_effort("auto/x#low", "default") == "auto/x"
    assert llm.with_effort("auto/x", "medium") == "auto/x#medium"


def test_apply_settings_sets_models_efforts_and_gateway(tmp_path, monkeypatch):
    monkeypatch.delenv(llm.BASE_URL_ENV, raising=False)
    config = Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1",
                    {"steward": "s", "guide": "g", "driver": "d", "planner": "p"})
    changed = evalboard.apply_settings(config, {"gateway": "http://127.0.0.1:9999/v1",
                                                "models": {"driver": "auto/terra"}, "efforts": {"driver": "high"}})
    assert changed.models == {"steward": "s", "guide": "g", "driver": "auto/terra#high", "planner": "p"}
    assert config.models["driver"] == "d"  # the server's own config is untouched
    assert os.environ[llm.BASE_URL_ENV] == "http://127.0.0.1:9999/v1"
    with pytest.raises(ValueError):
        evalboard.apply_settings(config, {"models": {"driver": "bad name; rm"}})
    with pytest.raises(ValueError):
        evalboard.apply_settings(config, {"efforts": {"driver": "max"}})
    assert evalboard.plain_settings(changed)["efforts"]["driver"] == "high"


# -- stopping a comparison from another thread ------------------------------------------

def test_external_stop_ends_the_comparison_as_interrupted(tmp_path):
    config = fake_config(tmp_path)
    cases = [{"split": "easy", "uid": "a1"}, {"split": "human", "uid": "h1"}]
    stop = threading.Event()

    def first_then_stop(config, case):
        stop.set()
        return outcome(True)

    folder = tmp_path / "runs" / "compare-mine"
    result = run_compare(config, cases, {"A": first_then_stop, "B": lambda c, k: outcome(True)},
                         folder=folder, stop=stop)
    assert result["status"] == "interrupted" and result["compare_dir"] == str(folder)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert data["interrupted"] is True and "B" not in data["results"]


# -- reading compare folders and the HTTP routes ---------------------------------------

def write_compare(runs: Path, name: str, rows: dict, ui: dict | None = None, done: bool = True):
    folder = runs / name
    for label, items in rows.items():
        (folder / label).mkdir(parents=True)
        (folder / label / "rows.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in items), encoding="utf-8")
    if ui:
        (folder / "ui.json").write_text(json.dumps(ui), encoding="utf-8")
    if done:
        (folder / "results.json").write_text(json.dumps({"cases": 2, "repeats": 1, "interrupted": False}),
                                             encoding="utf-8")
    return folder


def row(uid, passed):
    return {"split": "easy", "uid": uid, "purpose": "上海→杭州", "constraints": 3, "run_dir": f"/x/run-{uid}",
            **outcome(passed)}


def test_state_counts_all_planned_runs_and_lists_cases(tmp_path):
    runs = tmp_path / "runs"
    write_compare(runs, "compare-20261201T000000", {"D": [row("a1", True)]},
                  ui={"approaches": ["D"], "cases": 2, "repeats": 1, "models": {"driver": "auto/t"}}, done=False)
    board = evalboard.Batches(Config(tmp_path, tmp_path / "data", runs, 5.0, "easy", "u"), tmp_path / "cases.json")
    state = board.state("compare-20261201T000000", detail=True)
    assert state["progress"] == {"done": 1, "total": 2}
    assert state["summary"]["D"]["passed"] == 0.5  # unfinished cases count as not passed
    assert state["status"] == "stopped"  # no results.json and nothing running here
    assert state["case_rows"][0]["runs"]["D"][0]["run_id"] == "run-a1"
    with pytest.raises(FileNotFoundError):
        board.state("../etc")


def test_batches_routes_list_and_show_cli_comparisons(tmp_path):
    runs = tmp_path / "runs"
    write_compare(runs, "compare-20261202T115254", {"C16": [row("a1", True), row("h1", False)]})
    config = Config(tmp_path, tmp_path / "data", runs, 5.0, "easy", "u", {"steward": "s#low"})
    app = server.App(config, cases_path=tmp_path / "cases.json")
    httpd = server.make_server(app, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        def get(path):
            conn = HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            conn.request("GET", path)
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        status, listed = get("/api/batches")
        assert status == 200 and listed[0]["name"] == "compare-20261202T115254"
        assert listed[0]["approaches"] == ["C16"] and listed[0]["status"] == "done" and listed[0]["source"] == "cli"
        status, one = get("/api/batches/compare-20261202T115254")
        assert one["summary"]["C16"]["passed"] == 0.5 and len(one["case_rows"]) == 2
        assert get("/api/batches/compare-nope")[0] == 404
        status, meta = get("/api/meta")
        assert meta["settings"]["models"]["steward"] == "s" and meta["settings"]["efforts"]["steward"] == "low"
        assert meta["baseline"] == "compare-20261202T115254" and "workflow" in meta["approaches"] and meta["approach_names"]["C16"].startswith("Workflow")
    finally:
        httpd.shutdown()


def test_active_runs_lists_running_folders_started_after_the_batch(tmp_path):
    runs = tmp_path / "runs"
    for name, status, started in (("r-old", "running", "2026-12-01T00:00:00+00:00"),
                                  ("r-new", "running", "2026-12-09T05:00:01+00:00"),
                                  ("r-done", "passed", "2026-12-09T05:00:02+00:00")):
        (runs / name / "planner").mkdir(parents=True)
        (runs / name / "manifest.json").write_text(json.dumps({"status": status, "started_at": started, "mode": "collab"}))
        (runs / name / "planner" / "input.json").write_text(json.dumps({"uid": "u-" + name, "nature_language": "去杭州"}))
    board = evalboard.Batches(Config(tmp_path, tmp_path / "data", runs, 5.0, "easy", "u"), tmp_path / "cases.json")
    active = board.active_runs("2026-12-09T05:00:00+00:00")
    assert [run["run_id"] for run in active] == ["r-new"] and active[0]["uid"] == "u-r-new"


def test_a_running_run_without_new_events_is_listed_as_interrupted(tmp_path):
    from travel_agent.timeline import STALE_SECONDS, list_runs
    for name in ("20261201T000000-old", "20261201T000001-new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.json").write_text(json.dumps({"status": "running"}))
        (tmp_path / name / "events.jsonl").write_text("")
    old = tmp_path / "20261201T000000-old" / "events.jsonl"
    os.utime(old, (time.time() - STALE_SECONDS - 60,) * 2)
    status = {row["run_id"]: row["status"] for row in list_runs(tmp_path)}
    assert status == {"20261201T000000-old": "interrupted", "20261201T000001-new": "running"}


def test_single_gives_the_single_planner_the_three_roles_budget(monkeypatch):
    from travel_agent import cli, planner, workflow
    from travel_agent.compare import APPROACHES
    seen = {}
    monkeypatch.setattr(cli, "make_planner", lambda model, **options: seen.update(options) or "p")
    monkeypatch.setattr(cli, "run_single", lambda *args, **kwargs: {"status": "passed"})
    spec = APPROACHES["single"]
    run_one = cli.make_runner(spec["mode"], spec["max_repairs"], "user", "m", spec.get("driver_budget"))
    run_one(None, None)
    assert seen["limits"] == planner.TEAM_TOTAL_LIMITS and seen["limits"].max_model_calls == 32


def test_the_page_cannot_switch_gateways_under_a_running_batch(tmp_path, monkeypatch):
    monkeypatch.setenv(llm.BASE_URL_ENV, "http://127.0.0.1:8787/v1")
    app = server.App(Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u"),
                     cases_path=tmp_path / "cases.json")
    job = evalboard.Job("compare-x", tmp_path / "runs" / "compare-x")
    job.thread = threading.Thread(target=time.sleep, args=(1,))
    job.thread.start()
    app.batches.jobs["compare-x"] = job
    with pytest.raises(ValueError, match="暂时不能换网关"):
        app.start({"text": "去杭州", "start_city": "上海", "target_city": "杭州", "days": 1, "people_number": 1,
                   "settings": {"gateway": "http://127.0.0.1:9999/v1"}})
    assert os.environ[llm.BASE_URL_ENV] == "http://127.0.0.1:8787/v1"
    job.thread.join()
