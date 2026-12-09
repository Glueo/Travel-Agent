"""Minimal client for a local OpenAI-compatible gateway (chat completions).

Only the standard library is used. `build_request` is pure and testable without a network;
`chat` sends the request and returns the decoded response body unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8787/v1"
BASE_URL_ENV = "TRAVEL_LLM_BASE_URL"
API_KEY_ENV = "TRAVEL_LLM_API_KEY"  # optional; sent as "Authorization: Bearer <key>"
TIMEOUT_ENV = "TRAVEL_LLM_TIMEOUT"  # seconds per gateway attempt (non-streaming calls)


def resolve_base_url(base_url: str | None = None) -> str:
    """Explicit argument > TRAVEL_LLM_BASE_URL environment variable > default (local gateway on 8787)."""
    return base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL


EFFORTS = ("minimal", "low", "medium", "high")


def split_effort(model: str) -> tuple[str, str | None]:
    """"name#high" -> ("name", "high"); a plain name has no effort."""
    name, sep, effort = model.partition("#")
    if not sep:
        return model, None
    if effort not in EFFORTS:
        raise ValueError(f"unknown reasoning effort {effort!r} in {model!r}; use one of {list(EFFORTS)}")
    return name, effort


def with_effort(model: str, effort: str | None) -> str:
    """The inverse of split_effort; "default" or None leaves the model plain."""
    name = split_effort(model)[0]
    return f"{name}#{effort}" if effort and effort != "default" else name


class LLMError(RuntimeError):
    """The gateway could not be reached or answered with an error."""

    def __init__(self, message: str, *, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


def build_request(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    base_url: str | None = None,
    max_tokens: int = 2048,
) -> urllib.request.Request:
    """Package one chat-completions call as an HTTP request without sending it.

    A model written as "name#effort" (e.g. "auto/gpt-6.1-terra#high") is sent as model "name"
    with reasoning_effort "effort", so a role's thinking level travels with its model name.
    """
    if not model:
        raise ValueError("model is required")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    model, effort = split_effort(model)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if effort:
        payload["reasoning_effort"] = effort
    if tools:
        payload["tools"] = tools
    return urllib.request.Request(
        resolve_base_url(base_url).rstrip("/") + "/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(),
        method="POST",
    )


def _headers() -> dict[str, str]:
    """JSON headers, plus a bearer token when TRAVEL_LLM_API_KEY is set (never logged or saved)."""
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(API_KEY_ENV, "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


# Transient gateway problems (timeouts, overload) are retried; anything else fails at once.
RETRY_DELAYS = (3.0, 10.0)
TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
_sleep = time.sleep  # replaced in tests

# Step 6.5: at most this many requests in flight to the gateway at once, across all threads
# (Cat Café's InvocationQueue in miniature). None means no limit; `travel batch --workers`
# sets it so parallel cases share the gateway instead of overloading it.
_gate: threading.BoundedSemaphore | None = None


def set_concurrency(limit: int | None) -> None:
    """Limit concurrent gateway calls for this process (None or 0 removes the limit)."""
    global _gate
    if limit is not None and limit < 0:
        raise ValueError("concurrency limit must be >= 0")
    _gate = threading.BoundedSemaphore(limit) if limit else None


def chat(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    base_url: str | None = None,
    max_tokens: int = 2048,
    timeout: float | None = None,
    retry_delays: tuple[float, ...] = RETRY_DELAYS,
) -> dict[str, Any]:
    """Send one call and return the full response body as a dict.

    timeout: seconds per attempt; default 120, or TRAVEL_LLM_TIMEOUT when set (a slow
    gateway with a long context can need more).

    A timeout, a refused connection or HTTP 429/5xx is retried after each delay in
    `retry_delays` (default: 2 retries); the last failure is raised as LLMError.
    """
    timeout = timeout if timeout is not None else float(os.environ.get(TIMEOUT_ENV) or 120)
    request = build_request(model, messages, tools, base_url=base_url, max_tokens=max_tokens)
    # The gateway runs on this machine; shell proxy settings must not redirect it.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(len(retry_delays) + 1):
        try:
            gate = _gate
            if gate is not None:
                gate.acquire()
            try:
                with opener.open(request, timeout=timeout) as response:
                    raw = response.read()
            finally:
                if gate is not None:
                    gate.release()
            break
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", errors="replace")
            error = LLMError(f"gateway returned HTTP {exc.code}", status=exc.code, body=body)
            transient = exc.code in TRANSIENT_STATUS
            cause: Exception = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error, transient, cause = LLMError(f"gateway unreachable: {exc}"), True, exc
        if not transient or attempt == len(retry_delays):
            if attempt:
                error.args = (f"{error.args[0]} (after {attempt + 1} attempts)",)
            raise error from cause
        _sleep(retry_delays[attempt])
    try:
        body = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMError("gateway returned non-JSON body", body=raw[:4096].decode("utf-8", errors="replace")) from exc
    if not isinstance(body, dict):
        raise LLMError("gateway returned a non-object JSON body")
    return body


@dataclass(frozen=True)
class ToolCall:
    """One tool request from the model. `error` is set when its arguments are not a JSON object."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    error: str | None = None


@dataclass(frozen=True)
class Reply:
    """What the model said in one turn: final text, tool requests, or both."""

    text: str | None
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None
    message: dict[str, Any]  # assistant message exactly as returned; append it back to the history
    usage: dict[str, Any] | None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


def _parse_tool_call(item: Any, index: int) -> ToolCall:
    if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
        return ToolCall(id=f"call_{index}", name="", error="tool call is not an object with a function")
    function = item["function"]
    call_id = item.get("id") or f"call_{index}"
    name = function.get("name") or ""
    raw = function.get("arguments")
    if not name:
        return ToolCall(id=call_id, name="", raw_arguments=str(raw or ""), error="tool call has no name")
    if raw is None or raw == "":
        return ToolCall(id=call_id, name=name, arguments={}, raw_arguments="")
    if isinstance(raw, dict):  # some gateways already decode arguments
        return ToolCall(id=call_id, name=name, arguments=raw, raw_arguments=json.dumps(raw, ensure_ascii=False))
    try:
        arguments = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        return ToolCall(id=call_id, name=name, raw_arguments=str(raw), error=f"arguments are not valid JSON: {exc}")
    if not isinstance(arguments, dict):
        return ToolCall(id=call_id, name=name, raw_arguments=str(raw), error="arguments must be a JSON object")
    return ToolCall(id=call_id, name=name, arguments=arguments, raw_arguments=str(raw))


def parse_reply(body: dict[str, Any]) -> Reply:
    """Turn a chat-completions body into a Reply. Bad tool arguments are kept, not raised."""
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMError("response has no choices")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise LLMError("response choice has no message")
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise LLMError("tool_calls must be a list")
    calls = tuple(_parse_tool_call(item, index) for index, item in enumerate(raw_calls))
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        text = None
    if text is None and not calls:
        raise LLMError(f"model returned neither text nor tool calls (finish_reason={choice.get('finish_reason')})")
    return Reply(text=text, tool_calls=calls, finish_reason=choice.get("finish_reason"),
                 message=message, usage=body.get("usage"))


# ---------------------------------------------------------------------------
# Stage 7.3: streaming (Cat Café lessons 01-02: NDJSON framing, idle vs total timeout)
# ---------------------------------------------------------------------------
#
# Cat Café reads each CLI's stdout as NDJSON: bytes -> UTF-8 text -> lines -> JSON
# events -> text deltas, and keeps two clocks: an idle timeout (no useful event for N
# seconds) and a total limit (even a chatty call must end). The gateway speaks the
# OpenAI stream format, which is the same problem with a different frame: Server-Sent
# Events, one `data: {...}` per event, a blank line between events, `data: [DONE]` at
# the end. `chat_stream` returns the same body shape as `chat`, so parse_reply and the
# tool loop do not change; only the way the bytes arrive does.

import codecs


class SSEDecoder:
    """Bytes in, complete `data:` payloads out. Chunks may cut a line or a UTF-8 character."""

    def __init__(self) -> None:
        self._text = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buffer = ""
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[str]:
        self._buffer += self._text.decode(chunk)
        events: list[str] = []
        while True:
            cut = self._buffer.find("\n")
            if cut < 0:
                break
            line, self._buffer = self._buffer[:cut].rstrip("\r"), self._buffer[cut + 1:]
            self._line(line, events)
        return events

    def finish(self) -> list[str]:
        """End of stream: flush a last line without a newline and a last event without a blank line."""
        self._buffer += self._text.decode(b"", final=True)
        events: list[str] = []
        if self._buffer:
            self._line(self._buffer.rstrip("\r"), events)
            self._buffer = ""
        self._line("", events)
        return events

    def _line(self, line: str, events: list[str]) -> None:
        if line == "":
            if self._data:
                events.append("\n".join(self._data))
                self._data = []
        elif line.startswith(":"):
            return  # comment / keep-alive
        elif line.startswith("data:"):
            self._data.append(line[5:].lstrip(" ") if line[5:6] == " " else line[5:])
        # other fields (event:, id:, retry:) are not used by chat completions


class StreamAccumulator:
    """Glue `choices[0].delta` pieces back into one assistant message.

    Text deltas are appended; tool calls arrive split by `index`: the first piece
    carries id and name, later pieces only more `arguments` text.
    """

    def __init__(self) -> None:
        self.content: list[str] = []
        self.calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.model: str | None = None
        self.events = 0

    def apply(self, event: dict[str, Any]) -> str:
        """Add one decoded event; return the new visible text in it (for live display)."""
        self.events += 1
        self.model = event.get("model") or self.model
        if isinstance(event.get("usage"), dict):
            self.usage = event["usage"]
        choices = event.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ""
        choice = choices[0]
        self.finish_reason = choice.get("finish_reason") or self.finish_reason
        delta = choice.get("delta") or {}
        text = delta.get("content") or ""
        if text:
            self.content.append(text)
        for piece in delta.get("tool_calls") or []:
            index = piece.get("index", len(self.calls))
            call = self.calls.setdefault(index, {"id": None, "type": "function",
                                                 "function": {"name": "", "arguments": ""}})
            call["id"] = piece.get("id") or call["id"]
            function = piece.get("function") or {}
            if function.get("name"):
                call["function"]["name"] = function["name"]
            if function.get("arguments"):
                call["function"]["arguments"] += function["arguments"]
        return text

    def body(self) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": "".join(self.content) or None}
        if self.calls:
            message["tool_calls"] = [self.calls[index] for index in sorted(self.calls)]
        result: dict[str, Any] = {"choices": [{"index": 0, "message": message, "finish_reason": self.finish_reason}],
                                  "usage": self.usage, "stream_events": self.events}
        if self.model:
            result["model"] = self.model
        return result


class StreamTimeout(LLMError):
    pass


def chat_stream(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    base_url: str | None = None,
    max_tokens: int = 2048,
    idle_timeout: float = 60,
    total_timeout: float = 300,
    retry_delays: tuple[float, ...] = RETRY_DELAYS,
    cancel: threading.Event | None = None,
    on_delta: Any = None,
    opener: Any = None,
    clock: Any = time.monotonic,
) -> dict[str, Any]:
    """Like `chat`, but asks for a stream and rebuilds the full body from its events.

    idle_timeout   the socket read timeout: no bytes for this long ends the call
    total_timeout  a hard limit for the whole call, however steadily bytes arrive
    cancel         checked after every chunk; a set event aborts the call at once
    on_delta(text) called with each piece of visible text as it arrives
    A failure before any event arrived is retried like `chat`; one after the stream
    started is retried too, and on_delta receives None first so a viewer can reset.
    """
    request = build_request(model, messages, tools, base_url=base_url, max_tokens=max_tokens)
    payload = json.loads(request.data)
    payload.update(stream=True, stream_options={"include_usage": True})
    request.data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for attempt in range(len(retry_delays) + 1):
        accumulator = StreamAccumulator()
        try:
            gate = _gate
            if gate is not None:
                gate.acquire()
            try:
                _read_stream(opener, request, accumulator, idle_timeout, total_timeout, cancel, on_delta, clock)
            finally:
                if gate is not None:
                    gate.release()
            break
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", errors="replace")
            error, transient = LLMError(f"gateway returned HTTP {exc.code}", status=exc.code, body=body), \
                exc.code in TRANSIENT_STATUS
        except StreamTimeout as exc:
            error, transient = exc, True
        except LLMError:
            raise  # cancelled or a malformed stream: retrying will not help
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            error, transient = StreamTimeout(f"stream stalled or unreachable: {exc}"), True
        if not transient or attempt == len(retry_delays):
            raise error
        if accumulator.events and on_delta is not None:
            on_delta(None)  # the partial text shown so far is void
        _sleep(retry_delays[attempt])
    body = accumulator.body()
    if not accumulator.events:
        raise LLMError("stream ended without any event")
    return body


def _read_stream(opener: Any, request: Any, accumulator: StreamAccumulator, idle_timeout: float,
                 total_timeout: float, cancel: threading.Event | None, on_delta: Any, clock: Any) -> None:
    started = clock()
    decoder = SSEDecoder()
    with opener.open(request, timeout=idle_timeout) as response:
        reader = getattr(response, "read1", None) or response.read
        finished = False
        while not finished:
            if cancel is not None and cancel.is_set():
                raise LLMError("cancelled while streaming")
            if clock() - started > total_timeout:
                raise StreamTimeout(f"stream exceeded total timeout of {total_timeout}s")
            chunk = reader(4096)
            payloads = decoder.feed(chunk) if chunk else decoder.finish()
            for data in payloads:
                if data.strip() == "[DONE]":
                    finished = True
                    break
                try:
                    event = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"stream sent a non-JSON event: {data[:200]}") from exc
                if isinstance(event, dict) and event.get("error"):
                    raise LLMError(f"stream reported an error: {event['error']}")
                text = accumulator.apply(event) if isinstance(event, dict) else ""
                if text and on_delta is not None:
                    on_delta(text)
            if not chunk:
                break
