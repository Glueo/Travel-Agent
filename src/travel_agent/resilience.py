"""Stage 7.8: keep a role working when its model's gateway route keeps failing.

Cat Café runs each cat through its own CLI and watches each carrier's health
(carrier-health.ts, the antigravity/codex recovery policies); lesson 01 keeps a
second adapter for the cat whose first one is unreliable. Our version, sized to
one HTTP gateway:

  CircuitBreaker  per model: after `threshold` failures in a row the route is
                  "open" (skipped) for `cooldown` seconds, then one trial call is
                  let through ("half-open"); a success closes it again
  FallbackChat    a drop-in `chat` function: try the role's model, and on a
                  transient gateway failure (timeout, 429, 5xx) try the next model
                  in its fallback list, skipping open circuits

Every body that comes back is labelled with the model that really served it
(`x_travel_served_model`), so a run report never claims a model that did not answer.
Off by default: travel.toml [fallbacks] has to name the backups.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable

from . import llm

CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"


@dataclass
class CircuitBreaker:
    threshold: int = 3
    cooldown: float = 60.0
    clock: Callable[[], float] = time.monotonic
    state: str = CLOSED
    failures: int = 0
    opened_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def allow(self) -> bool:
        with self._lock:
            if self.state == OPEN and self.opened_at is not None and self.clock() - self.opened_at >= self.cooldown:
                self.state = HALF_OPEN  # let one trial call through
            return self.state != OPEN

    def success(self) -> None:
        with self._lock:
            self.state, self.failures, self.opened_at = CLOSED, 0, None

    def failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.state == HALF_OPEN or self.failures >= self.threshold:
                self.state, self.opened_at = OPEN, self.clock()


class Breakers:
    """One breaker per model name, shared by every role and thread of the process."""

    def __init__(self, *, threshold: int = 3, cooldown: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self._items: dict[str, CircuitBreaker] = {}
        self._lock = threading.Lock()
        self.threshold, self.cooldown, self.clock = threshold, cooldown, clock

    def get(self, model: str) -> CircuitBreaker:
        with self._lock:
            if model not in self._items:
                self._items[model] = CircuitBreaker(self.threshold, self.cooldown, self.clock)
            return self._items[model]

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {model: breaker.state for model, breaker in self._items.items()}


SHARED = Breakers()


def _transient(error: llm.LLMError) -> bool:
    return error.status is None or error.status in llm.TRANSIENT_STATUS


class FallbackChat:
    """chat(model, messages, tools, **kwargs) that may answer with a backup model."""

    def __init__(self, fallbacks: list[str], *, chat: Callable[..., dict[str, Any]] = llm.chat,
                 breakers: Breakers = SHARED):
        self.fallbacks = [model for model in fallbacks if model]
        self.chat = chat
        self.breakers = breakers

    def __call__(self, model: str, messages: list[dict[str, Any]], tools: Any = None, **kwargs: Any) -> dict[str, Any]:
        chain = list(dict.fromkeys([model, *self.fallbacks]))
        tried: list[str] = []
        last: llm.LLMError | None = None
        for candidate in chain:
            breaker = self.breakers.get(candidate)
            if not breaker.allow():
                tried.append(f"{candidate}(open)")
                continue
            try:
                body = self.chat(candidate, messages, tools, **kwargs)
            except llm.LLMError as exc:
                tried.append(candidate)
                if not _transient(exc):
                    raise  # a bad request fails the same way on any model
                breaker.failure()
                last = exc
                continue
            breaker.success()
            body["x_travel_served_model"] = candidate
            if candidate != model:
                body["x_travel_fallback"] = {"requested": model, "served": candidate, "tried": tried}
            return body
        raise llm.LLMError(f"every model failed or is cooling down: {', '.join(tried) or model}"
                           + (f"; last error: {last}" if last else ""), status=getattr(last, "status", None))
