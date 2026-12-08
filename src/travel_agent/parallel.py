"""Stage 7.1-7.2: parallel work inside one case, after Cat Café's multi-cat routing.

Until stage 6 every role in one case ran strictly one after another; parallelism
existed only between cases (`batch --workers`). Cat Café (clowder-ai) runs cats in
parallel in three places, and this module brings the same three ideas over:

  Cat Café                                       here
  ---------------------------------------------  ----------------------------------------------
  route-parallel.ts: @ several cats, start them  fan_out(): start several role invocations at
  all (Promise.all), merge their outputs in the   once in threads; as_completed() hands each
  order they finish (stream-merge.ts,             result over the moment it finishes, so the
  Promise.race pool)                              chat UI sees drafts land one by one
  MultiMentionOrchestrator + state machine        MultiAsk: one question to several roles,
  pending -> running -> partial -> done/timeout   same states and transitions; answers that
  /failed; late or duplicate replies ignored      arrive after the request ended are recorded
                                                  as late and never applied
  QueueProcessor slots keyed by (thread, cat);    RoleSlots: one lock per (run, role); the same
  SessionMutex: one session never runs twice      role never runs twice at once in a run,
                                                  different roles may
  AbortController per dispatch                    one threading.Event per dispatch; a timed-out
                                                  question's loop stops at its next check

Python threads, not asyncio: every role invocation is blocking HTTP plus a
subprocess for the official checks, so threads are the smallest change. The
global gateway semaphore (llm.set_concurrency) still caps calls in flight.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import contextvars
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Iterator

# -- the multi-question state machine (Cat Café multi-mention-state-machine.ts) -----

PENDING, RUNNING, PARTIAL, DONE, TIMEOUT, FAILED = "pending", "running", "partial", "done", "timeout", "failed"
TRANSITIONS: dict[str, frozenset[str]] = {
    PENDING: frozenset({RUNNING, FAILED}),
    RUNNING: frozenset({PARTIAL, DONE, TIMEOUT, FAILED}),
    PARTIAL: frozenset({DONE, TIMEOUT}),
    DONE: frozenset(), TIMEOUT: frozenset(), FAILED: frozenset(),
}
TERMINAL = frozenset({DONE, TIMEOUT, FAILED})
MAX_TARGETS = 3


class InvalidTransition(RuntimeError):
    pass


def can_move(current: str, target: str) -> bool:
    return target in TRANSITIONS.get(current, frozenset())


@dataclass
class MultiAsk:
    """One question to several roles; the answers are collected under a state machine.

    Rules copied from MultiMentionOrchestrator.recordResponse:
      - a reply from a role that was not asked is ignored
      - a second reply from the same role is ignored
      - a reply after the request reached a terminal state is kept as `late` and
        never counted (so a timed-out answer cannot change the plan afterwards)
    An error reply counts as an answer (the role did answer, with a failure), so a
    broken role cannot keep the request open forever.
    """

    targets: tuple[str, ...]
    question: str
    status: str = PENDING
    answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    late: dict[str, dict[str, Any]] = field(default_factory=dict)
    history: list[str] = field(default_factory=lambda: [PENDING])
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.targets = tuple(dict.fromkeys(self.targets))  # dedupe, keep order
        if not self.targets or len(self.targets) > MAX_TARGETS:
            raise ValueError(f"ask 1-{MAX_TARGETS} roles at once, got {len(self.targets)}")

    def _move(self, target: str) -> None:
        if not can_move(self.status, target):
            raise InvalidTransition(f"{self.status} -> {target}")
        self.status = target
        self.history.append(target)

    def start(self) -> None:
        with self._lock:
            self._move(RUNNING)

    def fail(self) -> None:
        with self._lock:
            if self.status not in TERMINAL:
                self._move(FAILED)

    def record(self, role: str, answer: dict[str, Any]) -> bool:
        """Returns True when the answer was accepted (and may be applied by the caller)."""
        with self._lock:
            if role not in self.targets or role in self.answers:
                return False
            if self.status in TERMINAL or self.status == PENDING:
                self.late.setdefault(role, answer)
                return False
            self.answers[role] = answer
            self._move(DONE if len(self.answers) == len(self.targets) else PARTIAL)
            return True

    def expire(self) -> None:
        """The deadline passed: whatever has arrived is the result."""
        with self._lock:
            if self.status not in TERMINAL:
                self._move(TIMEOUT)

    @property
    def missing(self) -> list[str]:
        return [role for role in self.targets if role not in self.answers]

    def summary(self) -> dict[str, Any]:
        return {"status": self.status, "targets": list(self.targets), "question": self.question,
                "answered": list(self.answers), "missing": self.missing, "late": list(self.late),
                "history": list(self.history)}


# -- per-role slots (Cat Café QueueProcessor processingSlots / SessionMutex) ---------

class RoleSlots:
    """One lock per (run, role): the same role is never invoked twice at the same time.

    Two parallel drafts may both want to ask the guide; the guide has one desk and one
    candidate list, so the second question waits for the first. Different roles never
    wait for each other. `held` is exposed for tests and the run report.
    """

    def __init__(self) -> None:
        self._locks: dict[tuple[str, str], threading.Lock] = {}
        self._guard = threading.Lock()
        self.held: set[tuple[str, str]] = set()
        self.max_parallel = 0
        self.waits = 0

    def _lock_for(self, key: tuple[str, str]) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def run(self, run_id: str, role: str, work: Callable[[], Any]) -> Any:
        key = (run_id, role)
        lock = self._lock_for(key)
        if not lock.acquire(blocking=False):
            with self._guard:
                self.waits += 1
            lock.acquire()
        try:
            with self._guard:
                self.held.add(key)
                self.max_parallel = max(self.max_parallel, len(self.held))
            return work()
        finally:
            with self._guard:
                self.held.discard(key)
            lock.release()


# -- fan-out with results in finishing order (route-parallel + stream-merge) --------

@dataclass(frozen=True)
class Finished:
    key: str
    value: Any = None
    error: BaseException | None = None
    seconds: float = 0.0


def _submit(pool: ThreadPoolExecutor, work: Callable[[], Any]) -> Future:
    # Each task runs in a copy of the caller's context so live.observe() keeps working
    # in worker threads (a ContextVar is not inherited by pool threads on its own).
    context = contextvars.copy_context()
    return pool.submit(context.run, work)


def _finished(key: str, future: Future) -> Finished:
    try:
        value, seconds = future.result()
        return Finished(key, value=value, seconds=round(seconds, 3))
    except Exception as exc:  # noqa: BLE001 - reported to the caller as data
        return Finished(key, error=exc)


def as_completed(jobs: dict[str, Callable[[], Any]], *, timeout: float | None = None,
                 max_workers: int | None = None,
                 on_late: Callable[[Finished], None] | None = None) -> Iterator[Finished]:
    """Start every job now and yield each one as it finishes (the Promise.race pool).

    One failing job does not stop the others (stream-merge: "单个流报错不影响其他流").
    If `timeout` passes, the generator stops; jobs still running keep their threads
    until they return, and each one is then handed to `on_late` instead of the caller
    (MultiMentionOrchestrator: a reply after the request ended is kept, never applied).
    """
    if not jobs:
        return
    pool = ThreadPoolExecutor(max_workers=max_workers or len(jobs), thread_name_prefix="travel-fanout")
    started = time.monotonic()
    deadline = None if timeout is None else started + timeout
    futures: dict[Future, str] = {}

    for key, work in jobs.items():
        def timed(work: Callable[[], Any] = work) -> tuple[Any, float]:
            begin = time.monotonic()
            return work(), time.monotonic() - begin
        futures[_submit(pool, timed)] = key
    order = list(futures)
    pending = set(futures)
    try:
        while pending:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if remaining == 0.0:
                break
            done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)
            if not done:
                break
            for future in sorted(done, key=order.index):
                yield _finished(futures[future], future)
    finally:
        for future in pending:  # still running at the deadline (or the caller stopped reading)
            if on_late is not None:
                future.add_done_callback(lambda item, key=futures[future]: on_late(_finished(key, item)))
        pool.shutdown(wait=False, cancel_futures=True)


def fan_out(jobs: dict[str, Callable[[], Any]], *, timeout: float | None = None,
            on_finished: Callable[[Finished], None] | None = None,
            on_late: Callable[[Finished], None] | None = None) -> dict[str, Finished]:
    """Promise.all with a deadline: run all jobs, return those that finished in time."""
    results: dict[str, Finished] = {}
    for finished in as_completed(jobs, timeout=timeout, on_late=on_late):
        results[finished.key] = finished
        if on_finished is not None:
            on_finished(finished)
    return results
