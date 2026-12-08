"""Stage 7.3: streaming responses rebuilt into the normal body, with idle/total timeouts."""

import json
import threading
import urllib.error

import pytest

from travel_agent import llm
from travel_agent.llm import LLMError, SSEDecoder, StreamAccumulator, StreamTimeout, chat_stream, parse_reply


def sse(*events):
    return "".join(f"data: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events) + "data: [DONE]\n\n"


def delta(content=None, calls=None, finish=None):
    piece = {}
    if content is not None:
        piece["content"] = content
    if calls is not None:
        piece["tool_calls"] = calls
    return {"model": "served-x", "choices": [{"index": 0, "delta": piece, "finish_reason": finish}]}


class Response:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def read1(self, size):
        return self.chunks.pop(0) if self.chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Opener:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((json.loads(request.data), timeout))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def chunked(text, size):
    data = text.encode("utf-8")
    return [data[index:index + size] for index in range(0, len(data), size)]


def test_decoder_survives_split_characters_crlf_comments_and_multiline_data():
    decoder = SSEDecoder()
    raw = ": keep-alive\r\ndata: {\"a\":\r\ndata: \"西湖\"}\r\n\r\ndata: last".encode("utf-8")
    events = []
    for index in range(len(raw)):  # one byte at a time cuts every Chinese character in half
        events += decoder.feed(raw[index:index + 1])
    events += decoder.finish()
    assert events == ['{"a":\n"西湖"}', "last"]


def test_accumulator_glues_text_and_split_tool_calls_into_a_normal_reply():
    acc = StreamAccumulator()
    acc.apply(delta("想去"))
    acc.apply(delta("西湖"))
    acc.apply(delta(calls=[{"index": 0, "id": "c1", "function": {"name": "goto", "arguments": '{"start": "西'}}]))
    acc.apply(delta(calls=[{"index": 0, "function": {"arguments": '湖"}'}}]))
    acc.apply({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
    acc.apply(delta(finish="tool_calls"))
    reply = parse_reply(acc.body())
    assert reply.text == "想去西湖" and reply.tool_calls[0].arguments == {"start": "西湖"}
    assert reply.finish_reason == "tool_calls" and reply.usage["total_tokens"] == 5


def test_chat_stream_returns_the_same_body_shape_and_reports_deltas():
    body_text = sse(delta("你好，"), delta("杭州"), delta(finish="stop"),
                    {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}})
    opener = Opener(Response(chunked(body_text, 7)))
    seen = []
    body = chat_stream("m", [{"role": "user", "content": "hi"}], opener=opener, on_delta=seen.append,
                       idle_timeout=12, retry_delays=())
    payload, timeout = opener.requests[0]
    assert payload["stream"] is True and payload["stream_options"] == {"include_usage": True} and timeout == 12
    assert "".join(seen) == "你好，杭州" and body["model"] == "served-x"
    reply = parse_reply(body)
    assert reply.text == "你好，杭州" and reply.usage["total_tokens"] == 3


def test_cancel_stops_the_stream():
    cancel = threading.Event()
    seen = []

    def on_delta(text):
        seen.append(text)
        cancel.set()

    frame = lambda event: f"data: {json.dumps(event)}\n\n".encode()  # noqa: E731
    opener = Opener(Response([frame(delta("a")), frame(delta("b")), b"data: [DONE]\n\n"]))
    with pytest.raises(LLMError, match="cancelled"):
        chat_stream("m", [{"role": "user", "content": "x"}], opener=opener, cancel=cancel, on_delta=on_delta,
                    retry_delays=())
    assert seen == ["a"]


def test_total_timeout_even_while_bytes_keep_arriving():
    ticks = iter(range(0, 1000, 10))
    opener = Opener(Response([b": ping\n\n"] * 50))
    with pytest.raises(StreamTimeout, match="total timeout"):
        chat_stream("m", [{"role": "user", "content": "x"}], opener=opener, total_timeout=25,
                    clock=lambda: next(ticks), retry_delays=())


def test_stalled_stream_is_retried_and_viewer_is_told_to_reset(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)

    class Stalls(Response):
        def read1(self, size):
            if self.chunks:
                return self.chunks.pop(0)
            raise TimeoutError("idle")

    opener = Opener(Stalls([sse(delta("半句")).encode()[:-len(b"data: [DONE]\n\n")]]),
                    Response([sse(delta("整句"), delta(finish="stop")).encode()]))
    seen = []
    body = chat_stream("m", [{"role": "user", "content": "x"}], opener=opener, on_delta=seen.append,
                       retry_delays=(0,))
    assert seen == ["半句", None, "整句"] and parse_reply(body).text == "整句"


def test_http_error_is_not_retried_unless_transient(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda seconds: None)
    bad = urllib.error.HTTPError("u", 400, "bad", {}, None)
    bad.read = lambda size=-1: b"no"
    with pytest.raises(LLMError, match="HTTP 400"):
        chat_stream("m", [{"role": "user", "content": "x"}], opener=Opener(bad), retry_delays=(0,))


def test_provider_passes_cancel_and_deltas_only_when_streaming():
    from test_loop import FakeTools, TASK, text
    from travel_agent import live
    from travel_agent.provider import ChatProvider

    calls = []

    def streaming_chat(model, messages, tools, *, cancel, on_delta):
        calls.append(cancel)
        on_delta("行程")
        return text("行程如下")

    seen = []
    with live.observe(lambda kind, data: seen.append((kind, data.get("text")))):
        result = ChatProvider("m", system_prompt="s", chat=streaming_chat, stream=True).invoke(TASK, FakeTools())
    assert result.status == "completed" and calls and ("delta", "行程") in seen
