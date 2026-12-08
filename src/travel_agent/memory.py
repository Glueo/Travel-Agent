"""Stage 9: what the roles remember between runs (Cat Café F102/F209, F271/F282, F287).

Cat Café gives its cats three kinds of memory, and so do we, all off by default:

  EvidenceStore  C1  a searchable store of what happened in earlier development runs (chat
                     messages, judge problems, reflections), SQLite FTS5 when available,
                     LIKE otherwise. Roles query it with `search_evidence` and get short
                     snippets with an anchor (run / seq) instead of a wall of history.
                     Leak guard: runs of the evaluation split and runs of the case being
                     solved are never indexed.
  Notebook       C4  each role's own notebook (Cat Café per-cat notes): short notes it
                     writes with `write_note`, and its post-run reflection (C2). The latest
                     few, from other cases only, are shown in its cold briefing.
  Cues           C3  before a role votes or proposes, 1-2 approved lessons that look related
                     are shown as one-line cues (Cat Café cue plane: preview first, the full
                     7-slot lesson only on `read_lesson`). We count shown / drilled / applied.
  RecallLog      C5  across runs: per lesson, how often it was shown, opened and followed by a
                     run where that problem family did not come back.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Iterable

from .lessons import problem_key, verify

EXCLUDED_SPLITS = frozenset({"evaluation", "test"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fts5_available() -> bool:
    try:
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        connection.close()
        return True
    except sqlite3.OperationalError:
        return False


def _tokens(text: str) -> list[str]:
    """Chinese has no spaces: index overlapping 2-character pieces, plus ASCII words."""
    text = text or ""
    words = re.findall(r"[A-Za-z0-9_\-]{2,}", text)
    han = re.findall(r"[一-鿿]+", text)
    pieces = [run[i:i + 2] for run in han for i in range(max(1, len(run) - 1))]
    return words + pieces


class EvidenceStore:
    def __init__(self, path: Path | str = ":memory:"):
        self.path = str(path)
        self._lock = threading.Lock()
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.fts = fts5_available()
        if self.fts:
            self.connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS evidence USING fts5("
                                    "body, terms, anchor UNINDEXED, kind UNINDEXED, uid UNINDEXED)")
        else:
            self.connection.execute("CREATE TABLE IF NOT EXISTS evidence(body, terms, anchor, kind, uid)")
        self.indexed_runs: list[str] = []
        self.skipped: dict[str, int] = {}

    def add(self, body: str, anchor: str, kind: str, uid: str) -> None:
        with self._lock:
            self.connection.execute("INSERT INTO evidence VALUES (?, ?, ?, ?, ?)",
                                    (body, " ".join(_tokens(body)), anchor, kind, uid))

    def index_runs(self, runs_dir: Path, *, exclude_uids: Iterable[str] = (), skip: Iterable[str] = ()) -> int:
        """Index finished runs under `runs_dir`; returns how many runs went in."""
        excluded = set(exclude_uids)
        skipped_names = set(skip)
        count = 0
        for manifest_path in sorted(Path(runs_dir).glob("*/manifest.json")):
            run = manifest_path.parent
            if run.name in skipped_names:
                continue
            try:
                summary = json.loads(manifest_path.read_text(encoding="utf-8")).get("summary") or {}
            except (OSError, json.JSONDecodeError):
                continue
            uid, split = summary.get("uid"), summary.get("split")
            why = ("evaluation_split" if split in EXCLUDED_SPLITS else "same_case" if uid in excluded
                   else None if uid else "unfinished")
            if why:
                self.skipped[why] = self.skipped.get(why, 0) + 1
                continue
            for message in _read(run / "chat" / "thread.json", []):
                if message.get("kind") in ("say", "vote", "judge", "plan", "ask_summary") and message.get("text"):
                    self.add(message["text"][:1500], f"{run.name}#{message.get('seq')}", message["kind"], uid)
            for issues in sorted((run / "issues").glob("*.json")):
                for issue in _read(issues, []):
                    text = issue.get("text") if isinstance(issue, dict) else None
                    if text:
                        self.add(text[:1500], f"{run.name}/{issues.relative_to(run).as_posix()}", "issue", uid)
            for reflection in sorted((run / "reflections").glob("*.json")):
                data = _read(reflection, {})
                if data.get("text"):
                    self.add(data["text"][:1500], f"{run.name}/{reflection.relative_to(run).as_posix()}",
                             "reflection", uid)
            self.indexed_runs.append(run.name)
            count += 1
        return count

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        terms = _tokens(query)
        if not terms:
            return []
        with self._lock:
            if self.fts:
                match = " OR ".join(f'"{term}"' for term in dict.fromkeys(terms))
                rows = self.connection.execute(
                    "SELECT body, anchor, kind, uid FROM evidence WHERE evidence MATCH ? ORDER BY rank LIMIT ?",
                    (f"terms : ({match})", limit)).fetchall()
            else:
                rows = self.connection.execute("SELECT body, anchor, kind, uid FROM evidence").fetchall()
                scored = sorted(((sum(term in body for term in terms), row) for row in rows
                                 for body in [row[0]]), key=lambda item: -item[0])
                rows = [row for score, row in scored if score][:limit]
        return [{"text": body[:300], "anchor": anchor, "kind": kind} for body, anchor, kind, _ in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.connection.execute("SELECT count(*) FROM evidence").fetchone()[0]
        return {"engine": "fts5" if self.fts else "like", "documents": total, "runs": len(self.indexed_runs),
                "skipped": dict(self.skipped)}


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


class Notebook:
    """notebooks/<role>.jsonl under the runs directory; append-only."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._lock = threading.Lock()

    def add(self, role: str, text: str, *, uid: str, run: str, kind: str = "note", split: str | None = None) -> bool:
        if split in EXCLUDED_SPLITS:  # evaluation runs never write memory
            return False
        self.folder.mkdir(parents=True, exist_ok=True)
        record = {"time": _now(), "role": role, "kind": kind, "uid": uid, "run": run, "text": text[:1200]}
        with self._lock, (self.folder / f"{role}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True

    def recent(self, role: str, *, exclude_uid: str | None, limit: int = 3) -> list[dict[str, Any]]:
        path = self.folder / f"{role}.jsonl"
        if not path.is_file():
            return []
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [record for record in records if record.get("uid") != exclude_uid][-limit:]


class Cues:
    """Approved lessons of a frozen file, offered as short cues (preview) with full text on demand."""

    def __init__(self, store: dict[str, Any], *, per_turn: int = 2):
        verify(store)
        self.lessons = [lesson for lesson in store["lessons"] if lesson["status"] == "approved"]
        self.per_turn = per_turn
        self._lock = threading.Lock()
        self.shown: dict[str, int] = {}
        self.drilled: dict[str, int] = {}

    def pick(self, text: str) -> list[dict[str, Any]]:
        pieces = set(_tokens(text))
        scored = []
        for lesson in self.lessons:
            words = set(_tokens(lesson.get("family", "") + lesson.get("pattern", "") + lesson["slots"].get("坑", "")))
            scored.append((len(pieces & words), lesson))
        chosen = [lesson for score, lesson in sorted(scored, key=lambda item: -item[0]) if score][:self.per_turn]
        if not chosen:
            chosen = self.lessons[:1]
        with self._lock:
            for lesson in chosen:
                self.shown[lesson["id"]] = self.shown.get(lesson["id"], 0) + 1
        return [{"id": lesson["id"], "family": lesson.get("family"), "cue": lesson["slots"]["坑"][:80]}
                for lesson in chosen]

    def read(self, lesson_id: str) -> dict[str, Any] | None:
        for lesson in self.lessons:
            if lesson["id"] == lesson_id:
                with self._lock:
                    self.drilled[lesson_id] = self.drilled.get(lesson_id, 0) + 1
                return {"id": lesson_id, "family": lesson.get("family"), "slots": lesson["slots"]}
        return None

    def outcome(self, final_issue_texts: list[str] | None) -> dict[str, Any]:
        """Per shown lesson: was its problem family absent from the final judge's problems?"""
        families = {problem_key(text)[0] for text in final_issue_texts or []}
        applied = {}
        for lesson in self.lessons:
            if lesson["id"] in self.shown and final_issue_texts is not None:
                applied[lesson["id"]] = lesson.get("family") not in families
        return {"shown": dict(self.shown), "drilled": dict(self.drilled), "applied": applied}


class RecallLog:
    """lessons_recall.json: per-lesson counters across runs (the lifecycle's evidence)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, run: str, cue_outcome: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            data = _read(self.path, {"lessons": {}, "runs": []})
            if run in data["runs"]:
                return data
            for lesson_id, count in cue_outcome.get("shown", {}).items():
                entry = data["lessons"].setdefault(lesson_id, {"shown": 0, "drilled": 0, "applied": 0, "runs": 0})
                entry["shown"] += count
                entry["runs"] += 1
                entry["drilled"] += cue_outcome.get("drilled", {}).get(lesson_id, 0)
                entry["applied"] += int(bool(cue_outcome.get("applied", {}).get(lesson_id)))
            data["runs"].append(run)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return data


def recall_report(data: dict[str, Any]) -> list[dict[str, Any]]:
    """C5: which lessons earn their place (applied rate) and which could be retired."""
    rows = []
    for lesson_id, entry in sorted(data.get("lessons", {}).items()):
        runs = entry.get("runs") or 0
        rate = entry["applied"] / runs if runs else None
        rows.append({"id": lesson_id, **entry, "applied_rate": rate,
                     "suggest": "keep" if rate is None or rate >= 0.5 else "review_or_archive"})
    return rows
