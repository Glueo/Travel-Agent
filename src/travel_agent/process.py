"""Bounded JSON subprocess execution for external providers and upstream code."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
from threading import Event
import time
from typing import Any, Sequence


def run_json_process(
    command: Sequence[str], payload: dict[str, Any], cwd: Path, timeout: float,
    *, cancel: Event | None = None, env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run one JSON-in/JSON-out process and classify every terminal state."""
    try:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        process = subprocess.Popen(
            list(command), text=True, encoding="utf-8", errors="replace",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=cwd, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})},
        )
    except (OSError, ValueError) as exc:
        return {"status": "error", "command": list(command), "error": str(exc), "diagnostics": ""}
    deadline = time.monotonic() + timeout
    status = "ok"
    try:
        while True:
            if cancel is not None and cancel.is_set():
                status = "cancelled"
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                status = "timeout"
                break
            try:
                stdout, stderr = process.communicate(encoded, timeout=min(remaining, 0.1))
                break
            except subprocess.TimeoutExpired:
                encoded = None
    except KeyboardInterrupt:
        status = "cancelled"
    finally:
        if status != "ok":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
    base = {"command": list(command), "returncode": process.returncode, "diagnostics": stderr}
    if status != "ok":
        return {**base, "status": status}
    if process.returncode != 0:
        return {**base, "status": "error", "error": f"process exited with {process.returncode}"}
    try:
        result = json.loads(stdout, parse_constant=_reject_constant)
    except ValueError as exc:
        return {**base, "status": "error", "error": f"stdout is not strict JSON: {exc}"}
    return {**base, "status": "ok", "result": result}


def _reject_constant(value: str):
    raise ValueError(f"nonfinite JSON constant: {value}")
