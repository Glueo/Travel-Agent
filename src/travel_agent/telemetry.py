"""Stage 9 G1: traces and counters for a chat run (Cat Café F153, OpenTelemetry).

A span is "one piece of work with a start, an end and attributes": the whole run, each
turn of a role, each chat tool call, each judgement. Spans nest by parent id, so a
viewer can draw the run as a timeline. We always write them to chat/trace.jsonl in the
OpenTelemetry field layout (trace_id, span_id, parent_span_id, name, start/end in unix
nanoseconds, attributes, status); when the `opentelemetry` package is installed and
`otel=True`, the same spans also go to the OTel API so any exporter can pick them up.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Iterator


class Span:
    def __init__(self, tracer: "Tracer", name: str, parent: "Span | None", attributes: dict[str, Any]):
        self.tracer = tracer
        self.name = name
        self.span_id = secrets.token_hex(8)
        self.parent_id = parent.span_id if parent else None
        self.attributes = dict(attributes)
        self.start = time.time_ns()
        self.status = "OK"
        self._otel = None

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)

    def end(self, status: str | None = None) -> None:
        if status:
            self.status = status
        self.tracer._write(self)


class Tracer:
    def __init__(self, path: Path | None, *, otel: bool = False, service: str = "travel-agent"):
        self.path = Path(path) if path else None
        self.trace_id = secrets.token_hex(16)
        self._lock = threading.Lock()
        self.counters: dict[str, float] = {}
        self.spans = 0
        self._otel_tracer = None
        if otel:
            try:  # optional dependency
                from opentelemetry import trace  # type: ignore
                self._otel_tracer = trace.get_tracer(service)
            except ImportError:
                self._otel_tracer = None

    def start(self, name: str, parent: Span | None = None, **attributes: Any) -> Span:
        span = Span(self, name, parent, attributes)
        if self._otel_tracer is not None:
            span._otel = self._otel_tracer.start_span(name, attributes={k: str(v) for k, v in attributes.items()})
        return span

    @contextmanager
    def span(self, name: str, parent: Span | None = None, **attributes: Any) -> Iterator[Span]:
        span = self.start(name, parent, **attributes)
        try:
            yield span
        except BaseException:
            span.end("ERROR")
            raise
        else:
            span.end()

    def count(self, name: str, value: float = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + value

    def _write(self, span: Span) -> None:
        record = {"trace_id": self.trace_id, "span_id": span.span_id, "parent_span_id": span.parent_id,
                  "name": span.name, "start_unix_nano": span.start, "end_unix_nano": time.time_ns(),
                  "status": span.status, "attributes": span.attributes}
        if span._otel is not None:
            for key, value in span.attributes.items():
                span._otel.set_attribute(key, str(value))
            span._otel.end()
        with self._lock:
            self.spans += 1
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {"trace_id": self.trace_id, "spans": self.spans, "counters": dict(self.counters),
                    "otel": self._otel_tracer is not None}


def friction(outcome: dict[str, Any]) -> float:
    """G2 (Cat Café F245 friction signals): how much the group tripped over its own rules.

    One point per held call, refused push, requeued turn, nudge, routing hint and gate/review
    block; two per ping-pong block (a conversation that had to be cut). Lower is smoother; it
    is reported next to the pass rate, never instead of it."""
    weights = {"held_calls": 1, "refused_pushes": 1, "requeued": 1, "nudges": 1, "hints": 1,
               "gate_blocks": 1, "review_blocks": 1, "pingpong_blocks": 2, "watchdog_stops": 1}
    return float(sum(weight * (outcome.get(key) or 0) for key, weight in weights.items()))
