"""Batch evaluation from the chat page (`travel serve`): the same `compare` as the CLI, run in a thread.

A batch is one runs/compare-<time> folder. The page starts it with the models and thinking
levels chosen in its settings; this module writes ui.json beside the usual compare files so
the board can show which models ran, then reads rows.jsonl as cases finish. Comparisons run
from the command line show up on the board too (without the model line-up).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
from typing import Any
import urllib.error
import urllib.request

from . import llm
from .cases import load_case_list
from .compare import APPROACHES, LEGACY_APPROACHES, fingerprint, resolve_approach, run_compare
from .config import MODEL_ROLES, Config

COMPARE_NAME = re.compile(r"^compare-[0-9A-Za-z-]+$")
MODEL_NAME = re.compile(r"^[\w./:@-]+$")
EFFORT_CHOICES = ("default",) + llm.EFFORTS
BOARD_APPROACHES = ("agentic", "workflow", "single")  # the three kinds; the CLI also runs their ablations
DEFAULT_BASELINE = "compare-20261202T115254"


# ---------- settings from the page ----------

def apply_settings(config: Config, settings: dict[str, Any] | None) -> Config:
    """The page's model settings -> a Config for one run or batch; also points llm at the chosen gateway."""
    if not settings:
        return config
    if not isinstance(settings, dict):
        raise ValueError("settings 必须是对象")
    gateway = settings.get("gateway")
    if gateway:
        if not isinstance(gateway, str) or not re.match(r"^https?://[^\s]+$", gateway):
            raise ValueError("网关地址要以 http:// 或 https:// 开头")
        os.environ[llm.BASE_URL_ENV] = gateway.rstrip("/")
    models = dict(config.models)
    chosen = settings.get("models") or {}
    efforts = settings.get("efforts") or {}
    for role in MODEL_ROLES:
        model = chosen.get(role) or models.get(role)
        if not model:
            continue
        if not isinstance(model, str) or not MODEL_NAME.match(llm.split_effort(model)[0]):
            raise ValueError(f"{role} 的模型名不合法：{model}")
        effort = efforts.get(role, "default")
        if effort not in EFFORT_CHOICES:
            raise ValueError(f"{role} 的思考强度只能是 {'、'.join(EFFORT_CHOICES)}")
        models[role] = llm.with_effort(model, effort)
    return replace(config, models=models)


def plain_settings(config: Config) -> dict[str, Any]:
    """travel.toml's models as the page's default settings (model and thinking level apart)."""
    models, efforts = {}, {}
    for role, model in config.models.items():
        models[role], effort = llm.split_effort(model)
        efforts[role] = effort or "default"
    return {"gateway": llm.resolve_base_url(), "models": models, "efforts": efforts}


# ---------- gateway helpers ----------

def _open(request: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the gateway is local
    return opener.open(request, timeout=timeout)


def gateway_models(url: str) -> list[str]:
    with _open(urllib.request.Request(url.rstrip("/") + "/models"), 15) as response:
        data = json.loads(response.read().decode("utf-8"))
    return sorted(item["id"] for item in data.get("data", []) if isinstance(item, dict) and item.get("id"))


def gateway_ping(url: str, model: str, effort: str = "default") -> dict[str, Any]:
    """One tiny call: does this model answer through this gateway, and which provider served it."""
    request = llm.build_request(llm.with_effort(model, effort),
                                [{"role": "user", "content": "只回答两个字母：OK"}], base_url=url, max_tokens=200)
    started = datetime.now(timezone.utc)
    try:
        with _open(request, 120) as response:
            data = json.loads(response.read().decode("utf-8"))
        ok = bool(data.get("choices"))
        error = None if ok else str(data)[:300]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(body).get("error")
            body = detail.get("message", body) if isinstance(detail, dict) else body
        except ValueError:
            pass
        ok, data, error = False, {}, f"HTTP {exc.code}：{body[:300]}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        ok, data, error = False, {}, f"连不上网关：{getattr(exc, 'reason', exc)}"
    ms = round((datetime.now(timezone.utc) - started).total_seconds() * 1000)
    result = {"ok": ok, "ms": ms, "served_by": data.get("model")}
    if ok:
        result["text"] = ((data["choices"][0].get("message") or {}).get("content") or "")[:80]
    else:
        result["error"] = error
    return result


# ---------- reading a compare folder ----------

def _rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return rows


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def summarize(rows: list[dict[str, Any]], total: int) -> dict[str, Any]:
    """The board's numbers; every rate uses all planned runs as the denominator."""
    n = total or len(rows) or 1

    def rate(key: str) -> float:
        return sum(1 for row in rows if row.get(key)) / n

    def mean(key: str) -> float | None:
        values = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        return sum(values) / len(values) if values else None

    return {"finished": len(rows), "total": n, "passed": rate("plan_passed"), "first": rate("first_passed"),
            "schema": rate("schema_passed"), "common": rate("commonsense_passed"), "hard": rate("hard_passed"),
            "errors": sum(1 for row in rows if row.get("status") in ("error", "failed")),
            "calls": mean("model_calls"), "tools": mean("tool_calls"), "tokens": mean("total_tokens"),
            "secs": mean("elapsed_seconds"), "cached": mean("cached_tokens"),
            # collaboration (agentic group chat only; None for single agent and workflow)
            "asks": mean("asks"), "hops": mean("hops"), "turns": mean("turns"), "parallel": mean("max_roles_at_once"),
            "refusals": mean("boundary_refusals"), "budget_calls": mean("budget_calls"), "proposals": mean("proposals"),
            "consensus": (sum(1 for row in rows if row.get("consensus")) / len(rows)
                          if rows and any("consensus" in row for row in rows) else None)}


@dataclass
class Job:
    name: str
    folder: Path
    stop: threading.Event = field(default_factory=threading.Event)
    log: list[str] = field(default_factory=list)
    thread: threading.Thread | None = None
    error: str | None = None

    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive()


class Batches:
    def __init__(self, config: Config, cases_path: Path):
        self.config = config
        self.cases_path = cases_path
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()

    # -- starting -----------------------------------------------------------------
    def case_sets(self) -> dict[str, int]:
        try:
            document = json.loads(self.cases_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {name: len(document[name]) for name in ("frozen_evaluation", "development", "evaluation")
                if isinstance(document.get(name), list) and document[name]}

    def start(self, body: dict[str, Any]) -> str:
        from .cli import make_runner  # the same runners as `travel compare`
        from .features import Features
        with self.lock:
            if any(job.alive() for job in self.jobs.values()):
                raise ValueError("已经有一组批量评测在跑，等它结束或先停止")
        config = apply_settings(self.config, body.get("settings"))
        labels = []
        for label in body.get("approaches") or []:
            try:
                labels.append(resolve_approach(str(label)))
            except ValueError:
                pass
        if not labels:
            raise ValueError("至少选一种做法")
        case_set = body.get("set") or "frozen_evaluation"
        if case_set not in self.case_sets():
            raise ValueError("样本集不存在")
        cases = load_case_list(self.cases_path, case_set)
        try:
            repeats, workers = int(body.get("repeats", 1)), int(body.get("workers", 4))
        except (TypeError, ValueError):
            raise ValueError("重复次数和并发数必须是整数") from None
        if not 1 <= repeats <= 5 or not 1 <= workers <= 8:
            raise ValueError("重复次数需在 1–5 之间，并发数需在 1–8 之间")
        runners = {label: make_runner(APPROACHES[label]["mode"], APPROACHES[label]["max_repairs"], "user", None,
                                      APPROACHES[label].get("driver_budget"),
                                      features=Features.from_dict(APPROACHES[label].get("features")),
                                      chat=APPROACHES[label].get("chat"))
                   for label in labels}
        name = f"compare-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        folder = Path(config.runs_dir) / name
        if folder.exists():
            raise ValueError("一秒内不能开始两组评测，请稍后再试")
        roles = {role: llm.split_effort(model) for role, model in config.models.items()}
        ui = {"source": "web", "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "name": str(body.get("name") or "")[:60], "gateway": llm.resolve_base_url(),
              "models": {role: value[0] for role, value in roles.items()},
              "efforts": {role: value[1] or "default" for role, value in roles.items()},
              "approaches": labels, "set": case_set, "cases": len(cases), "repeats": repeats, "workers": workers}
        job = Job(name, folder)
        document = _json(self.cases_path) or {}

        def target() -> None:
            llm.set_concurrency(workers if workers > 1 else None)
            try:
                run_compare(config, cases, runners, code={**fingerprint(Path(__file__).parent),
                                                          "frozen": document.get("frozen_code")},
                            progress=job.log.append, workers=workers, repeats=repeats, folder=folder, stop=job.stop)
            except Exception as exc:  # noqa: BLE001 - shown on the board
                job.error = f"{type(exc).__name__}: {exc}"
                job.log.append("出错：" + job.error)
            finally:
                llm.set_concurrency(None)

        job.thread = threading.Thread(target=target, name="travel-compare", daemon=True)
        with self.lock:
            self.jobs[name] = job
        job.thread.start()
        for _ in range(50):  # run_compare creates the folder at once
            if folder.exists():
                break
            job.thread.join(0.1)
        if folder.exists():
            (folder / "ui.json").write_text(json.dumps(ui, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return name

    def stop(self, name: str) -> bool:
        with self.lock:
            job = self.jobs.get(name)
        if job is None or not job.alive():
            return False
        job.stop.set()
        job.log.append("已请求停止：不再开始新样本，进行中的样本会在下一次模型调用前停下。")
        return True

    # -- reading ------------------------------------------------------------------
    def folder(self, name: str) -> Path:
        if not COMPARE_NAME.match(name) or not (self.config.runs_dir / name).is_dir():
            raise FileNotFoundError(name)
        return self.config.runs_dir / name

    def state(self, name: str, detail: bool = False) -> dict[str, Any]:
        folder = self.folder(name)
        ui = _json(folder / "ui.json") or {}
        results = _json(folder / "results.json")
        with self.lock:
            job = self.jobs.get(name)
        labels = ui.get("approaches") or [path.name for path in sorted(folder.iterdir())
                                          if path.is_dir() and (path.name in APPROACHES or path.name in LEGACY_APPROACHES)]
        cases = ui.get("cases") or (results or {}).get("cases")
        repeats = ui.get("repeats") or (results or {}).get("repeats") or 1
        if not cases:
            batch = next(iter(sorted(folder.glob("*/batch.json"))), None) or next(
                iter(sorted(folder.glob("*/run1/batch.json"))), None)
            cases = len((_json(batch) or {}).get("cases", [])) if batch else 0
        if job is not None and job.alive():
            status = "stopping" if job.stop.is_set() else "running"
        elif results is not None:
            status = "stopped" if results.get("interrupted") else "done"
        else:
            status = "stopped"
        per: dict[str, list[dict[str, Any]]] = {}
        for label in labels:
            rows: list[dict[str, Any]] = []
            for path in sorted((folder / label).glob("**/rows.jsonl")):
                rows += [dict(row, _repeat=path.parent.name) for row in _rows(path)]
            per[label] = rows
        state = {
            "name": name, "status": status, "source": ui.get("source", "cli"), "title": ui.get("name") or "",
            "created": ui.get("created") or datetime.strptime(name[8:23], "%Y%m%dT%H%M%S").replace(
                tzinfo=timezone.utc).isoformat() if re.match(r"^compare-\d{8}T\d{6}$", name) else ui.get("created"),
            "models": ui.get("models"), "efforts": ui.get("efforts"), "gateway": ui.get("gateway"),
            "set": ui.get("set"), "cases": cases, "repeats": repeats, "workers": ui.get("workers"),
            "approaches": labels,
            "progress": {"done": sum(len(rows) for rows in per.values()), "total": cases * repeats * len(labels)},
            "summary": {label: summarize(rows, cases * repeats) if rows else None for label, rows in per.items()},
        }
        if detail:
            table: dict[str, dict[str, Any]] = {}
            for label, rows in per.items():
                for row in rows:
                    entry = table.setdefault(row["uid"], {"uid": row["uid"], "split": row.get("split"),
                                                          "purpose": row.get("purpose"),
                                                          "constraints": row.get("constraints"), "runs": {}})
                    entry["runs"].setdefault(label, []).append({key: row.get(key) for key in (
                        "status", "plan_passed", "first_passed", "schema_passed", "commonsense_passed",
                        "hard_passed", "total_tokens", "cached_tokens", "elapsed_seconds", "model_calls", "tool_calls", "error",
                        "asks", "hops", "max_roles_at_once", "boundary_refusals", "proposals", "consensus")}
                        | {"run_id": Path(row.get("run_dir") or "").name})
            state["case_rows"] = list(table.values())
            state["active"] = self.active_runs(state.get("created")) if status in ("running", "stopping") else []
            state["log"] = "\n".join((job.log if job else [])[-60:])
            state["error"] = job.error if job else None
        return state

    def active_runs(self, since: str | None) -> list[dict[str, Any]]:
        """Run folders a live comparison is writing right now, so the page can open them as live chats."""
        out = []
        for path in sorted(self.config.runs_dir.glob("*/manifest.json"), reverse=True)[:200]:
            manifest = _json(path) or {}
            if manifest.get("status") != "running" or (since and str(manifest.get("started_at", "")) < since):
                continue
            request = _json(path.parent / "planner" / "input.json") or {}
            out.append({"run_id": path.parent.name, "mode": manifest.get("mode"), "uid": request.get("uid"),
                        "request": request.get("nature_language"), "started_at": manifest.get("started_at")})
        return out

    def list(self) -> list[dict[str, Any]]:
        names = sorted((path.name for path in self.config.runs_dir.glob("compare-*")
                        if path.is_dir() and COMPARE_NAME.match(path.name)), reverse=True)
        out = []
        for name in names:
            try:
                out.append(self.state(name))
            except (OSError, ValueError):
                pass
        return out
