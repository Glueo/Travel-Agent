"""Step 5.1: an optional observer for watching a run while it happens.

The chat UI (server.py) wants every message and artifact the moment it exists,
but the workflow, the team and the tool loop should not know a UI exists. So the
places that already record things (RunArtifacts, the tool loop) also call
`emit(...)`; with no observer installed that is a no-op, and observer errors are
swallowed so watching can never break a run.

A ContextVar keeps observers per thread: the server runs each run in its own
thread and installs that run's observer there, so two runs never mix.

    with observe(lambda kind, data: print(kind, data)):
        run_team(...)
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator

Observer = Callable[[str, dict[str, Any]], None]

_observer: ContextVar[Observer | None] = ContextVar("travel_live_observer", default=None)


def emit(kind: str, **data: Any) -> None:
    """Tell the current observer something happened; never raises."""
    observer = _observer.get()
    if observer is None:
        return
    try:
        observer(kind, data)
    except Exception:  # noqa: BLE001 - a broken viewer must not break the run
        pass


@contextmanager
def observe(observer: Observer) -> Iterator[None]:
    token = _observer.set(observer)
    try:
        yield
    finally:
        _observer.reset(token)
