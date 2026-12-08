"""Per-run immutable artifacts and append-only events."""

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from uuid import uuid4

from .live import emit


def _now():
    return datetime.now(timezone.utc).isoformat()


class RunArtifacts:
    def __init__(self, runs_dir: Path, *, mode: str):
        self.path = Path(runs_dir) / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:12]}"
        self.path.mkdir(parents=True, exist_ok=False)
        self._lock = threading.Lock()  # stage 7: roles may write events from parallel threads
        self.manifest = {"run_id": self.path.name, "mode": mode, "status": "running", "started_at": _now()}
        self._save_manifest()
        emit("run_created", run_id=self.path.name, path=str(self.path), mode=mode)

    def _save_manifest(self):
        temporary = self.path / ".manifest.tmp"
        temporary.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(self.path / "manifest.json")

    def _target(self, name: str) -> Path:
        target = (self.path / name).resolve()
        if not target.is_relative_to(self.path.resolve()) or target == self.path.resolve():
            raise ValueError("artifact must be inside its run directory")
        relative = target.relative_to(self.path.resolve()).as_posix()
        if relative in {"manifest.json", "events.jsonl", ".manifest.tmp"}:
            raise ValueError("reserved artifact name")
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, name: str, data):
        text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        self.write_text(name, text)

    def write_text(self, name: str, text: str):
        with self._target(name).open("x", encoding="utf-8") as stream:
            stream.write(text)
        emit("file", run_id=self.path.name, name=name, text=text)

    def event(self, event: str, data: dict):
        record = {"time": _now(), "event": event, "data": data}
        with self._lock, (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        emit("event", run_id=self.path.name, **record)

    def finish(self, status: str, summary: dict):
        self.manifest.update(status=status, finished_at=_now(), summary=summary)
        self._save_manifest()
        emit("finished", run_id=self.path.name, manifest=self.manifest)
