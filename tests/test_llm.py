import json
import urllib.error

import pytest

from travel_agent import llm


MESSAGES = [{"role": "user", "content": "用一句话介绍杭州"}]


def payload_of(request):
    return json.loads(request.data.decode("utf-8"))


def test_request_targets_chat_completions_with_post():
    request = llm.build_request("auto/deepseek-v4.1-flash", MESSAGES, base_url="http://127.0.0.1:3425/v1/")
    assert request.full_url == "http://127.0.0.1:3425/v1/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"


def test_request_body_carries_model_and_messages_unchanged():
    body = payload_of(llm.build_request("m", MESSAGES))
    assert body["model"] == "m"
    assert body["messages"] == MESSAGES
    assert body["stream"] is False


def test_tools_only_present_when_given():
    assert "tools" not in payload_of(llm.build_request("m", MESSAGES))
    tools = [{"type": "function", "function": {"name": "goto", "parameters": {"type": "object"}}}]
    assert payload_of(llm.build_request("m", MESSAGES, tools))["tools"] == tools


@pytest.mark.parametrize("model, messages", [("", MESSAGES), ("m", []), ("m", None)])
def test_bad_input_is_rejected_before_sending(model, messages):
    with pytest.raises(ValueError):
        llm.build_request(model, messages)


class FakeResponse:
    def __init__(self, raw):
        self.raw = raw

    def read(self, size=-1):
        return self.raw

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    waits = []
    monkeypatch.setattr(llm, "_sleep", waits.append)
    return waits


def install_opener(monkeypatch, behaviour):
    class FakeOpener:
        def open(self, request, timeout):
            return behaviour(request)

    monkeypatch.setattr(llm.urllib.request, "build_opener", lambda *handlers: FakeOpener())


def test_chat_returns_decoded_body(monkeypatch):
    install_opener(monkeypatch, lambda request: FakeResponse(b'{"choices": [], "usage": {"total_tokens": 3}}'))
    assert llm.chat("m", MESSAGES) == {"choices": [], "usage": {"total_tokens": 3}}


def test_chat_reports_http_status(monkeypatch):
    def fail(request):
        raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, FakeResponse(b"overloaded"))

    install_opener(monkeypatch, fail)
    with pytest.raises(llm.LLMError) as info:
        llm.chat("m", MESSAGES)
    assert info.value.status == 503
    assert info.value.body == "overloaded"


def test_chat_reports_unreachable_gateway(monkeypatch):
    def fail(request):
        raise urllib.error.URLError("connection refused")

    install_opener(monkeypatch, fail)
    with pytest.raises(llm.LLMError, match="unreachable"):
        llm.chat("m", MESSAGES)


def test_chat_rejects_non_json_body(monkeypatch):
    install_opener(monkeypatch, lambda request: FakeResponse(b"<html>gateway error</html>"))
    with pytest.raises(llm.LLMError, match="non-JSON"):
        llm.chat("m", MESSAGES)


def test_base_url_defaults_to_local_gateway(monkeypatch):
    monkeypatch.delenv(llm.BASE_URL_ENV, raising=False)
    assert llm.build_request("m", MESSAGES).full_url == "http://127.0.0.1:8787/v1/chat/completions"


def test_base_url_can_come_from_environment(monkeypatch):
    monkeypatch.setenv(llm.BASE_URL_ENV, "http://127.0.0.1:9999/v1")
    assert llm.build_request("m", MESSAGES).full_url == "http://127.0.0.1:9999/v1/chat/completions"
    assert llm.build_request("m", MESSAGES, base_url="http://x/v1").full_url == "http://x/v1/chat/completions"


def test_transient_failure_is_retried_then_succeeds(monkeypatch, no_waiting):
    attempts = []

    def flaky(request):
        attempts.append(1)
        if len(attempts) < 3:
            raise TimeoutError("timed out")
        return FakeResponse(b'{"choices": []}')

    install_opener(monkeypatch, flaky)
    assert llm.chat("m", MESSAGES) == {"choices": []}
    assert len(attempts) == 3 and no_waiting == list(llm.RETRY_DELAYS)


def test_retries_are_bounded(monkeypatch, no_waiting):
    attempts = []

    def down(request):
        attempts.append(1)
        raise urllib.error.URLError("connection refused")

    install_opener(monkeypatch, down)
    with pytest.raises(llm.LLMError, match="after 3 attempts"):
        llm.chat("m", MESSAGES)
    assert len(attempts) == 3


def test_client_error_is_not_retried(monkeypatch, no_waiting):
    attempts = []

    def bad(request):
        attempts.append(1)
        raise urllib.error.HTTPError(request.full_url, 400, "bad", {}, FakeResponse(b"bad model"))

    install_opener(monkeypatch, bad)
    with pytest.raises(llm.LLMError) as info:
        llm.chat("m", MESSAGES)
    assert info.value.status == 400 and len(attempts) == 1 and no_waiting == []


def test_gateway_limit_caps_calls_in_flight(monkeypatch):
    import threading
    import time as real_time
    in_flight, peak, lock = [0], [0], threading.Lock()

    def slow(request):
        with lock:
            in_flight[0] += 1
            peak[0] = max(peak[0], in_flight[0])
        real_time.sleep(0.05)
        with lock:
            in_flight[0] -= 1
        return FakeResponse(b'{"choices": []}')

    install_opener(monkeypatch, slow)
    llm.set_concurrency(2)
    try:
        threads = [threading.Thread(target=llm.chat, args=("m", MESSAGES)) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        llm.set_concurrency(None)
    assert peak[0] == 2


def test_no_api_key_sends_no_authorization(monkeypatch):
    monkeypatch.delenv(llm.API_KEY_ENV, raising=False)
    assert llm.build_request("m", MESSAGES).get_header("Authorization") is None


def test_api_key_from_environment_is_sent_as_bearer_token(monkeypatch):
    monkeypatch.setenv(llm.API_KEY_ENV, "  sk-test  ")
    assert llm.build_request("m", MESSAGES).get_header("Authorization") == "Bearer sk-test"
