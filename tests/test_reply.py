import json
from pathlib import Path

import pytest

from travel_agent.llm import LLMError, parse_reply

FIXTURES = Path(__file__).with_name("fixtures")


def body(message, finish_reason="stop"):
    return {"choices": [{"message": {"role": "assistant", **message}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


def call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_plain_text_answer():
    reply = parse_reply(body({"content": "杭州以西湖闻名。"}))
    assert reply.text == "杭州以西湖闻名。"
    assert reply.tool_calls == ()
    assert not reply.wants_tools
    assert reply.usage["total_tokens"] == 15


def test_tool_call_arguments_are_decoded():
    args = json.dumps({"city": "杭州", "key": "name", "op": "contains", "value": "西湖"}, ensure_ascii=False)
    reply = parse_reply(body({"content": None, "tool_calls": [call("attractions_select", args)]}, "tool_calls"))
    assert reply.wants_tools and reply.text is None
    (tool,) = reply.tool_calls
    assert (tool.id, tool.name, tool.error) == ("call_1", "attractions_select", None)
    assert tool.arguments["city"] == "杭州"
    assert reply.message["tool_calls"][0]["id"] == "call_1"  # kept for appending back to history


def test_several_tool_calls_keep_their_order():
    calls = [call("goto", "{}", "a"), call("attractions_select", '{"city": "杭州"}', "b")]
    reply = parse_reply(body({"content": "", "tool_calls": calls}, "tool_calls"))
    assert [tool.id for tool in reply.tool_calls] == ["a", "b"]
    assert reply.tool_calls[0].arguments == {}


@pytest.mark.parametrize("raw, reason", [
    ('{"city": "杭州"', "not valid JSON"),
    ('["杭州"]', "must be a JSON object"),
])
def test_bad_arguments_are_reported_not_raised(raw, reason):
    reply = parse_reply(body({"tool_calls": [call("goto", raw)]}, "tool_calls"))
    (tool,) = reply.tool_calls
    assert reason in tool.error
    assert tool.raw_arguments == raw


def test_already_decoded_arguments_are_accepted():
    reply = parse_reply(body({"tool_calls": [call("goto", {"city": "杭州"})]}, "tool_calls"))
    assert reply.tool_calls[0].arguments == {"city": "杭州"}


def test_tool_call_without_name_is_flagged():
    reply = parse_reply(body({"tool_calls": [call("", "{}")]}, "tool_calls"))
    assert reply.tool_calls[0].error == "tool call has no name"


@pytest.mark.parametrize("bad", [{}, {"choices": []}, {"choices": [{"finish_reason": "stop"}]}])
def test_malformed_body_raises(bad):
    with pytest.raises(LLMError):
        parse_reply(bad)


def test_empty_answer_raises():
    with pytest.raises(LLMError, match="neither text nor tool calls"):
        parse_reply(body({"content": "  "}, "length"))


def test_recorded_real_text_reply():
    path = FIXTURES / "chat_text.json"
    if not path.exists():
        pytest.skip("record tests/fixtures/chat_text.json first")
    reply = parse_reply(json.loads(path.read_text(encoding="utf-8")))
    assert reply.text and not reply.wants_tools


def test_recorded_real_tool_call_reply():
    path = FIXTURES / "chat_tool_call.json"
    if not path.exists():
        pytest.skip("record tests/fixtures/chat_tool_call.json first")
    reply = parse_reply(json.loads(path.read_text(encoding="utf-8")))
    assert reply.wants_tools
    assert all(tool.error is None for tool in reply.tool_calls)
