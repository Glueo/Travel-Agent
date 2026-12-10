"""Step 5.3: a small local web server for the group-chat UI (`travel serve`).

Standard library only (http.server). Each run started from the page runs in its own
thread with a live.observe() callback, so every model message, tool call and artifact
reaches the page through Server-Sent Events while the run is still going. Runs on
disk (finished, or started from the CLI) are replayed with timeline.replay(); a run
still marked "running" on disk is re-replayed every two seconds so it can be watched too.

    GET  /                          the page (web/index.html)
    GET  /api/meta                  models, cities, sample cases, gateway URL
    GET  /api/runs                  run directories, newest first
    POST /api/runs                  start a run: {"mode", "max_repairs", "uid"+"split" | "text"+basics}
    GET  /api/runs/<id>/stream      SSE: {"op": "add"|"update", ...} items, then event "end"
    GET  /api/runs/<id>/timeline    the same items as one JSON list
    POST /api/runs/<id>/cancel      ask a live run to stop at its next model call
  model settings and batch evaluation (evalboard.py):
    GET  /api/gateway/models?url=   model ids the gateway offers
    POST /api/gateway/ping          {"url", "model", "effort"}: one tiny call to see whether a model answers
    POST /api/runs and /api/batches take "settings": {"gateway", "models": {role}, "efforts": {role}}
    GET  /api/batches               runs/compare-* folders, newest first, with progress and pass rates
    POST /api/batches               {"settings", "approaches", "set", "repeats", "workers", "name"}
    GET  /api/batches/<name>        one comparison with every case
    POST /api/batches/<name>/stop   stop a running comparison (like Ctrl+C)
  stage 9 (chat mode, live runs only):
    GET  /api/runs/<id>/status      queues, who is speaking, holds, votes, session sizes, counters
    POST /api/runs/<id>/interject   {"text", "to": [roles]?}: the user speaks mid-run (urgent, Cat Café steer)
    POST /api/runs/<id>/stop-role   {"role"}: stop one role's current turn (its work is not retried)
"""

from __future__ import annotations

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from . import llm
from .cases import load_case_list
from .compare import APPROACHES, LEGACY_APPROACHES
from .config import Config
from .evalboard import BOARD_APPROACHES, DEFAULT_BASELINE, EFFORT_CHOICES, Batches, apply_settings, \
    gateway_models, gateway_ping, plain_settings
from .data import BenchmarkCase, PlannerInput, load_case
from .feedback import visible_passed
from .live import observe
from .official import validate_plan
from .timeline import STALE_SECONDS, Timeline, list_runs, replay

CITIES = ("上海", "北京", "深圳", "广州", "重庆", "苏州", "成都", "杭州", "武汉", "南京")
RUN_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
KEEPALIVE_SECONDS = 15
DISK_POLL_SECONDS = 2.0

Runner = Callable[..., dict[str, Any]]


def validate_free(**kwargs: Any) -> dict[str, Any]:
    """A request typed into the page has no hidden constraints: judge it by the visible checks only."""
    report = validate_plan(**kwargs)
    if report.get("status") == "ok":
        report["free_request"] = True
        report["passed"] = visible_passed(report)
    return report


def default_runner(config: Config, case: BenchmarkCase, *, mode: str, max_repairs: int, cancel: threading.Event,
                   validate: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    """The same workflows the CLI runs; only cancel and validate are passed in."""
    if mode in ("chat", "chat_strict"):  # chat = Agentic without narrow roles; chat_strict = Agentic
        from .chatroom import ChatSettings, chat_roles, run_chat
        settings = ChatSettings(max_submissions=max_repairs + 1, strict_roles=mode == "chat_strict")
        return run_chat(config, case, **chat_roles(config), settings=settings, validate=validate, cancel=cancel)
    if mode in ("team", "collab"):
        from .agents import team_roles
        from .team import run_team
        return run_team(config, case, **team_roles(config, collaborate=mode == "collab"),
                        max_repairs=max_repairs, validate=validate, cancel=cancel)
    from .planner import TEAM_TOTAL_LIMITS, make_planner
    from .workflow import run_single
    return run_single(config, case, make_planner(config.model_for("planner"), limits=TEAM_TOTAL_LIMITS),
                      max_repairs=max_repairs,
                      validate=validate, cancel=cancel)


class LiveRun:
    """One run started from the page: its chat items so far, and who is waiting for more."""

    def __init__(self) -> None:
        self.ops: list[dict[str, Any]] = []
        self.timeline = Timeline()
        self.cond = threading.Condition()
        self.cancel = threading.Event()
        self.created = threading.Event()
        self.run_id: str | None = None
        self.done = False
        self.outcome: dict[str, Any] | None = None
        self.room: Any = None  # stage 9: the live chat room (chat mode)

    def observe(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "chat_room":
            self.room = data.get("room")
            return
        with self.cond:
            if kind == "run_created" and self.run_id is None:
                self.run_id = data["run_id"]
                self.created.set()
            self.ops.extend(self.timeline.feed(kind, data))
            self.cond.notify_all()

    def close(self, outcome: dict[str, Any] | None, error: str | None = None) -> None:
        with self.cond:
            self.outcome = outcome
            if error:
                self.ops.extend(self.timeline.feed("event", {"event": "error", "data": {
                    "type": "ServerError", "message": error}}))
            self.done = True
            self.cond.notify_all()
        self.created.set()

    def wait(self, start: int, timeout: float) -> tuple[list[dict[str, Any]], bool]:
        with self.cond:
            if len(self.ops) <= start and not self.done:
                self.cond.wait(timeout)
            return self.ops[start:], self.done


class App:
    def __init__(self, config: Config, *, runner: Runner = default_runner, cases_path: Path | None = None):
        self.config = config
        self.runner = runner
        self.cases_path = cases_path or config.project_root / "experiments/cases.json"
        self.live: dict[str, LiveRun] = {}
        self.lock = threading.Lock()
        self.batches = Batches(config, self.cases_path)

    # -- requests -> cases -----------------------------------------------------
    def case_from(self, body: dict[str, Any]) -> tuple[BenchmarkCase, Callable[..., dict[str, Any]]]:
        if body.get("uid"):
            return load_case(self.config.data_root, body.get("split") or "easy", str(body["uid"])), validate_plan
        text = str(body.get("text") or "").strip()
        if not text:
            raise ValueError("请输入旅行需求，或选一条数据集样本")
        start, target = body.get("start_city"), body.get("target_city")
        if start not in CITIES or target not in CITIES:
            raise ValueError(f"出发城市和目的城市必须是数据集里的城市：{'、'.join(CITIES)}")
        if start == target:
            raise ValueError("出发城市和目的城市不能相同")
        try:
            days, people = int(body.get("days")), int(body.get("people_number"))
        except (TypeError, ValueError):
            raise ValueError("天数和人数必须是整数") from None
        if not 1 <= days <= 7 or not 1 <= people <= 10:
            raise ValueError("天数需在 1–7 之间，人数需在 1–10 之间")
        request = PlannerInput(uid=f"free-{datetime.now():%Y%m%d%H%M%S}", nature_language=text,
                               start_city=start, target_city=target, days=days, people_number=people)
        return BenchmarkCase(request, (), Path("free"), "free"), validate_free

    def start(self, body: dict[str, Any], *, wait_seconds: float = 30) -> str:
        mode = body.get("mode") or "team"
        if mode not in ("team", "collab", "chat", "chat_strict", "single"):
            raise ValueError("mode 只能是 team、collab、chat、chat_strict 或 single")
        max_repairs = int(body.get("max_repairs", 1))
        if not 0 <= max_repairs <= 3:
            raise ValueError("修复次数需在 0–3 之间")
        case, validate = self.case_from(body)
        settings = body.get("settings") or {}
        gateway = (settings.get("gateway") or "").rstrip("/") if isinstance(settings, dict) else ""
        if gateway and gateway != llm.resolve_base_url().rstrip("/") and any(
                job.alive() for job in list(self.batches.jobs.values())):
            # the gateway address is process-wide: switching it would move a running batch's calls too
            raise ValueError("批量评测正在进行，暂时不能换网关；等它结束，或沿用当前网关 " + llm.resolve_base_url())
        config = apply_settings(self.config, settings)
        live = LiveRun()

        def target() -> None:
            outcome, error = None, None
            with observe(live.observe):
                try:
                    outcome = self.runner(config, case, mode=mode, max_repairs=max_repairs,
                                          cancel=live.cancel, validate=validate)
                except Exception as exc:  # noqa: BLE001 - shown in the chat instead of killing the thread
                    error = f"{type(exc).__name__}: {exc}"
            live.close(outcome, error)

        threading.Thread(target=target, name="travel-run", daemon=True).start()
        if not live.created.wait(wait_seconds) or live.run_id is None:
            raise RuntimeError("运行没有启动：" + (live.ops[-1]["item"]["text"] if live.ops else "超时"))
        with self.lock:
            self.live[live.run_id] = live
        return live.run_id

    def run_dir(self, run_id: str) -> Path:
        if not RUN_ID.match(run_id) or not (self.config.runs_dir / run_id / "manifest.json").is_file():
            raise FileNotFoundError(run_id)
        return self.config.runs_dir / run_id

    def meta(self) -> dict[str, Any]:
        samples, seen = [], set()
        for case_set in ("development", "frozen_evaluation"):
            try:
                items = load_case_list(self.cases_path, case_set)
            except (OSError, ValueError, KeyError):
                continue
            for item in items:
                if item["uid"] in seen:
                    continue
                seen.add(item["uid"])
                entry = {"split": item["split"], "uid": item["uid"], "purpose": item.get("purpose", ""), "set": case_set}
                try:
                    request = load_case(self.config.data_root, item["split"], item["uid"]).planner
                    entry.update(request.to_dict())
                except (OSError, ValueError, KeyError):
                    pass
                samples.append(entry)
        baseline = DEFAULT_BASELINE if (self.config.runs_dir / DEFAULT_BASELINE).is_dir() else None
        return {"models": self.config.models, "cities": list(CITIES), "samples": samples,
                "gateway": llm.resolve_base_url(), "runs_dir": str(self.config.runs_dir),
                "settings": plain_settings(self.config), "efforts": list(EFFORT_CHOICES),
                "approaches": {label: APPROACHES[label]["name"] for label in BOARD_APPROACHES},
                "approach_names": {**{old: APPROACHES[new]["name"] for old, new in LEGACY_APPROACHES.items()},
                                   **{label: spec["name"] for label, spec in APPROACHES.items()}},
                "case_sets": self.batches.case_sets(), "baseline": baseline}


class Handler(BaseHTTPRequestHandler):
    app: App  # set by make_server
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # quieter console
        if "/stream" not in (args[0] if args else ""):
            super().log_message(format, *args)

    # -- plumbing ---------------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(length) or b"{}") if length else {}
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    # -- routes -------------------------------------------------------------------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                page = (Path(__file__).parent / "web" / "index.html").read_bytes()
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/api/meta":
                return self._json(self.app.meta())
            if path == "/api/gateway/models":
                url = (parse_qs(urlparse(self.path).query).get("url") or [llm.resolve_base_url()])[0]
                try:
                    return self._json({"models": gateway_models(url)})
                except (OSError, ValueError) as exc:
                    return self._error(502, f"连不上网关：{getattr(exc, 'reason', exc)}")
            if path == "/api/batches":
                return self._json(self.app.batches.list())
            match = re.fullmatch(r"/api/batches/([^/]+)", path)
            if match:
                return self._json(self.app.batches.state(match.group(1), detail=True))
            if path == "/api/runs":
                rows = list_runs(self.app.config.runs_dir)
                with self.app.lock:
                    for row in rows:
                        row["live"] = row["run_id"] in self.app.live and not self.app.live[row["run_id"]].done
                return self._json(rows)
            match = re.fullmatch(r"/api/runs/([^/]+)/status", path)
            if match:
                live = self._live_room(match.group(1))
                if live is None:
                    return self._json({"live": False})
                return self._json({"live": True, **live.room.status_view()})
            match = re.fullmatch(r"/api/runs/([^/]+)/(stream|timeline)", path)
            if match:
                run_id, what = match.groups()
                with self.app.lock:
                    live = self.app.live.get(run_id)
                if live is None:
                    self.app.run_dir(run_id)  # 404 when missing
                if what == "timeline":
                    return self._json(live.ops[:] if live else replay(self.app.run_dir(run_id)))
                return self._stream(run_id, live)
            self._error(404, "not found")
        except FileNotFoundError:
            self._error(404, "没有这条运行")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/runs":
                run_id = self.app.start(self._body())
                return self._json({"run_id": run_id}, 201)
            if path == "/api/gateway/ping":
                body = self._body()
                model = str(body.get("model") or "")
                if not model:
                    return self._error(400, "先填模型名")
                effort = body.get("effort") or "default"
                if effort not in EFFORT_CHOICES:
                    return self._error(400, "思考强度不合法")
                return self._json(gateway_ping(str(body.get("url") or llm.resolve_base_url()), model, effort))
            if path == "/api/batches":
                return self._json({"name": self.app.batches.start(self._body())}, 201)
            match = re.fullmatch(r"/api/batches/([^/]+)/stop", path)
            if match:
                self.app.batches.folder(match.group(1))
                if not self.app.batches.stop(match.group(1)):
                    return self._error(409, "这组评测不在运行")
                return self._json({"stopping": True})
            match = re.fullmatch(r"/api/runs/([^/]+)/(interject|stop-role)", path)
            if match:
                live = self._live_room(match.group(1))
                if live is None:
                    return self._error(409, "这条运行不是本页面正在进行的群聊，无法插话或停止角色")
                body = self._body()
                if match.group(2) == "interject":
                    to = body.get("to") if isinstance(body.get("to"), list) else None
                    return self._json({"seq": live.room.interject(str(body.get("text") or ""), to)})
                role = body.get("role")
                if role not in ("steward", "guide", "driver"):
                    return self._error(400, "role 只能是 steward / guide / driver")
                return self._json({"stopped": live.room.stop_role(role)})
            match = re.fullmatch(r"/api/runs/([^/]+)/cancel", path)
            if match:
                with self.app.lock:
                    live = self.app.live.get(match.group(1))
                if live is None or live.done:
                    return self._error(409, "这条运行不在本页面运行中，无法取消")
                live.cancel.set()
                return self._json({"cancelling": True})
            self._error(404, "not found")
        except FileNotFoundError:
            self._error(404, "没有这组评测")
        except (ValueError, KeyError) as exc:
            self._error(400, str(exc))
        except RuntimeError as exc:
            self._error(500, str(exc))

    def _live_room(self, run_id: str) -> LiveRun | None:
        with self.app.lock:
            live = self.app.live.get(run_id)
        return live if live is not None and not live.done and live.room is not None else None

    # -- SSE ------------------------------------------------------------------------
    def _stream(self, run_id: str, live: LiveRun | None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        sent = int(self.headers.get("Last-Event-ID") or 0)

        def write(ops: list[dict[str, Any]]) -> None:
            nonlocal sent
            for op in ops:
                sent += 1
                self.wfile.write(f"id: {sent}\ndata: {json.dumps(op, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        def ping() -> None:
            self.wfile.write(b": keepalive\n\n")
            self.wfile.flush()

        try:
            if live is not None:
                while True:
                    ops, done = live.wait(sent, KEEPALIVE_SECONDS)
                    if ops:
                        write(ops)
                    elif done:
                        break
                    else:
                        ping()
            else:
                path = self.app.run_dir(run_id)
                last_ping = time.monotonic()
                while True:
                    ops = replay(path)
                    if len(ops) > sent:
                        write(ops[sent:])
                    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                    if manifest.get("status") != "running":
                        break
                    events = path / "events.jsonl"
                    if events.exists() and time.time() - events.stat().st_mtime > STALE_SECONDS:
                        break  # its process is gone; nothing more will be written
                    if time.monotonic() - last_ping > KEEPALIVE_SECONDS:
                        ping()
                        last_ping = time.monotonic()
                    time.sleep(DISK_POLL_SECONDS)
            self.wfile.write(b"event: end\ndata: {}\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def make_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("TravelHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve(config: Config, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> int:
    app = App(config)
    server = make_server(app, host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"群聊界面已启动：{url}  （模型网关 {llm.resolve_base_url()}，Ctrl+C 退出）", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with app.lock:
            for live in app.live.values():
                live.cancel.set()
        for job in list(app.batches.jobs.values()):
            job.stop.set()
        server.server_close()
    return 0
