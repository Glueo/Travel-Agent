"""Stage 5: live observer, chat timeline, and the local server, with scripted models (no network, no data)."""

import json
from http.client import HTTPConnection
from pathlib import Path
import threading

import pytest

from travel_agent import live, server
from travel_agent.agents import make_driver, make_guide, make_steward
from travel_agent.artifacts import RunArtifacts
from travel_agent.cli import parser
from travel_agent.config import Config
from travel_agent.team import run_team
from travel_agent.timeline import Timeline, list_runs, replay, summarize_report

from test_loop import CATALOG, FakeTools, ScriptedChat, text, tools_call
from test_team import CARD, CASE, Checks, failing, ok_report, plan

TOOL_RESULT = {"status": "ok", "query_id": "q1", "data": [{"name": "西湖风景名胜区"}, {"name": "楼外楼"}]}
CANDIDATES = {"attractions": [{"name": "西湖风景名胜区", "query_id": "q1", "info": {}}],
              "restaurants": [{"name": "楼外楼", "query_id": "q1", "info": {}}], "hotels": [], "notes": "西湖边"}


def block(value):
    return text("```json\n" + json.dumps(value, ensure_ascii=False) + "\n```")


def scripted_team(config, case, *, mode="team", max_repairs=1, cancel=None, validate=None, repair=True):
    """run_team with real ChatProvider loops driven by scripted model replies."""
    v1 = ok_report(False, failing("Is_time_correct", "Does not follow Chronological Order"))
    driver_replies = [tools_call(("goto", {"city": "杭州"})), block(plan())]
    if repair:
        driver_replies.append(block(plan(tag="v2")))
    steward = make_steward("fake-steward", chat=ScriptedChat(block(CARD)))
    guide = make_guide("fake-guide", chat=ScriptedChat(tools_call(("attractions_select", {"city": "杭州"})),
                                                     block(CANDIDATES)))
    driver = make_driver("fake-driver", chat=ScriptedChat(*driver_replies))
    tools = FakeTools({"attractions_select": TOOL_RESULT, "goto": {"status": "empty", "data": []}}, catalog=CATALOG)
    checks = Checks(v1, ok_report()) if repair else Checks(ok_report())
    return run_team(config, case, steward=steward, guide=guide, driver=driver, guide_tools=tools,
                    driver_tools=tools, validate=checks, check_environment=lambda _: {"ready": True},
                    max_repairs=max_repairs, cancel=cancel)


def config_for(tmp_path):
    return Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "u1",
                  {"steward": "s", "guide": "g", "driver": "d", "planner": "p"})


def strip(ops):
    return json.loads(json.dumps(ops, ensure_ascii=False))


# -- 5.1 observer --------------------------------------------------------------------

def test_emit_without_observer_does_nothing_and_observer_errors_are_swallowed():
    live.emit("event", x=1)  # no observer installed: no error

    def broken(kind, data):
        raise RuntimeError("viewer crashed")

    with live.observe(broken):
        live.emit("event", x=1)


def test_observer_sees_files_events_messages_in_order(tmp_path):
    seen = []
    with live.observe(lambda kind, data: seen.append((kind, data))):
        outcome = scripted_team(config_for(tmp_path), CASE, repair=False)
    assert outcome["status"] == "passed"
    kinds = [kind for kind, _ in seen]
    assert kinds[0] == "run_created" and kinds[-1] == "finished"
    roles = [data["role"] for kind, data in seen if kind == "message"]
    assert roles[0] == "steward" and "guide" in roles and roles[-1] == "driver"
    names = [data["name"] for kind, data in seen if kind == "file"]
    assert names.index("card.json") < names.index("candidates/v001.json") < names.index("plans/v001.json")
    finished = [data for kind, data in seen if kind == "loop_finished"]
    assert [item["status"] for item in finished] == ["completed"] * 3


def test_observer_is_per_thread(tmp_path):
    seen = []
    with live.observe(lambda kind, data: seen.append(kind)):
        worker = threading.Thread(target=lambda: RunArtifacts(tmp_path / "runs", mode="team"))
        worker.start()
        worker.join()
    assert seen == []


# -- 5.2 timeline ----------------------------------------------------------------------

def test_live_and_replay_give_the_same_chat(tmp_path):
    timeline, ops = Timeline(), []
    with live.observe(lambda kind, data: ops.extend(timeline.feed(kind, data))):
        outcome = scripted_team(config_for(tmp_path), CASE)
    assert outcome["status"] == "passed" and outcome["repairs_used"] == 1
    replayed = replay(Path(outcome["run_dir"]))
    assert strip(replayed) == strip(ops)

    items = [op["item"] for op in ops if op["op"] == "add"]
    kinds = [(item["kind"], item["role"]) for item in items]
    assert kinds[0] == ("user", "user") and kinds[-1] == ("final", "system")
    says = [item for item in items if item["kind"] == "say"]
    assert says[0]["role"] == "steward" and "@导游" in says[0]["text"]
    assert says[1]["role"] == "guide" and "@司机" in says[1]["text"] and "西湖风景名胜区" in says[1]["text"]
    assert any(item["role"] == "checker" and "@司机" in item["text"] for item in says)
    checks = [item for item in items if item["kind"] == "check"]
    assert [item["status"] for item in checks] == ["failed", "passed"]
    tools = [item for item in items if item["kind"] == "tool"]
    assert {item["text"] for item in tools} == {"attractions_select", "goto"}
    updates = [op for op in ops if op["op"] == "update"]
    assert len(updates) == len(tools) and all(op["append"][0]["label"] == "结果" for op in updates)
    assert any(item["kind"] == "stage" and "修复" in item["text"] for item in items)
    final = items[-1]
    assert final["status"] == "passed" and final["detail"][0]["label"] == "中文行程表"


def test_replay_of_a_half_written_run_does_not_crash(tmp_path):
    run = RunArtifacts(tmp_path / "runs", mode="team")
    run.write_json("planner/input.json", CASE.planner.to_dict())
    run.event("steward_started", {"role": "steward", "model": "m", "base_version": 0})
    ops = replay(run.path)
    assert [op["item"]["kind"] for op in ops] == ["user", "stage"]
    rows = list_runs(tmp_path / "runs")
    assert rows[0]["status"] == "running" and rows[0]["request"] == CASE.planner.nature_language


def test_report_summary_mentions_free_requests():
    report = ok_report(True)
    assert summarize_report(report) == (True, "✅ 通过：格式 ✓，常识八项 0/0，隐藏约束 1/1")
    free = {**ok_report(True), "hard_constraints": {"status": "not_evaluated", "reason": "no benchmark constraints supplied"}}
    assert "自由输入" in summarize_report(free)[1]


# -- 5.3 server --------------------------------------------------------------------------

@pytest.fixture
def site(tmp_path):
    app = server.App(config_for(tmp_path), runner=scripted_team)
    httpd = server.make_server(app, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield app, httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, body=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body=json.dumps(body) if body is not None else None,
                       headers={"Content-Type": "application/json"})
    response = connection.getresponse()
    data = response.read().decode("utf-8")
    return response.status, data


def stream(port, run_id):
    status, data = call(port, "GET", f"/api/runs/{run_id}/stream")
    assert status == 200 and data.rstrip().endswith("event: end\ndata: {}")
    return [json.loads(line[len("data: "):]) for line in data.splitlines()
            if line.startswith("data: ") and line != "data: {}"]


FREE = {"mode": "team", "max_repairs": 1, "text": "两个人从上海去杭州玩一天，想去西湖", "start_city": "上海",
        "target_city": "杭州", "days": 1, "people_number": 2}


def test_server_runs_streams_and_replays(site, tmp_path):
    app, port = site
    status, page = call(port, "GET", "/")
    assert status == 200 and "旅行规划群聊" in page
    status, data = call(port, "POST", "/api/runs", FREE)
    assert status == 201
    run_id = json.loads(data)["run_id"]
    ops = stream(port, run_id)
    items = [op["item"] for op in ops if op["op"] == "add"]
    assert items[0]["text"] == FREE["text"] and items[-1]["kind"] == "final" and items[-1]["status"] == "passed"
    request = json.loads((tmp_path / "runs" / run_id / "planner/input.json").read_text(encoding="utf-8"))
    assert request["uid"].startswith("free-") and request["days"] == 1

    rows = json.loads(call(port, "GET", "/api/runs")[1])
    assert rows[0]["run_id"] == run_id and rows[0]["live"] is False and rows[0]["status"] == "passed"

    # a fresh server knows nothing in memory: the same chat comes from the files on disk
    fresh = server.App(app.config, runner=scripted_team)
    assert strip(replay(fresh.run_dir(run_id))) == strip(ops)


def test_server_rejects_bad_requests(site):
    _, port = site
    assert call(port, "POST", "/api/runs", {**FREE, "target_city": "火星"})[0] == 400
    assert call(port, "POST", "/api/runs", {**FREE, "text": " "})[0] == 400
    assert call(port, "POST", "/api/runs", {**FREE, "mode": "swarm"})[0] == 400
    assert call(port, "GET", "/api/runs/../../etc/stream")[0] == 404
    assert call(port, "GET", "/api/runs/nope/timeline")[0] == 404
    assert call(port, "POST", "/api/runs/nope/cancel")[0] == 409


def test_cancel_stops_a_live_run(tmp_path):
    released = threading.Event()

    def waiting_runner(config, case, *, mode, max_repairs, cancel, validate):
        run = RunArtifacts(config.runs_dir, mode=mode)
        run.write_json("planner/input.json", case.planner.to_dict())
        released.set()
        cancel.wait(5)
        run.finish("cancelled" if cancel.is_set() else "error", {"model_calls": 0, "tool_calls": 0})
        return {"status": "cancelled"}

    app = server.App(config_for(tmp_path), runner=waiting_runner)
    httpd = server.make_server(app, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        run_id = json.loads(call(port, "POST", "/api/runs", FREE)[1])["run_id"]
        assert released.wait(5)
        assert json.loads(call(port, "GET", "/api/runs")[1])[0]["live"] is True
        assert call(port, "POST", f"/api/runs/{run_id}/cancel")[0] == 200
        items = [op["item"] for op in stream(port, run_id) if op["op"] == "add"]
        assert items[-1]["kind"] == "final" and items[-1]["status"] == "cancelled"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_runner_crash_before_the_run_exists_is_reported(tmp_path):
    def broken(config, case, **_):
        raise ValueError("travel.toml [models] has no model for role 'guide'")

    app = server.App(config_for(tmp_path), runner=broken)
    with pytest.raises(RuntimeError, match="no model for role"):
        app.start(FREE, wait_seconds=5)


def test_free_requests_are_judged_by_visible_checks(monkeypatch):
    hidden_missing = {**ok_report(False), "hard_constraints": {"status": "not_evaluated", "passed": False}}
    monkeypatch.setattr(server, "validate_plan", lambda **_: dict(hidden_missing))
    report = server.validate_free(plan={})
    assert report["passed"] is True and report["free_request"] is True
    failing_report = {**hidden_missing, "commonsense": [failing("Is_time_correct", "x")]}
    monkeypatch.setattr(server, "validate_plan", lambda **_: dict(failing_report))
    assert server.validate_free(plan={})["passed"] is False


def test_cli_has_serve():
    args = parser().parse_args(["serve", "--port", "9000"])
    assert args.command == "serve" and args.port == 9000 and args.host == "127.0.0.1"
