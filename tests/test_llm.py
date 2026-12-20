import asyncio

import pytest
from fakes import FakeClient, reply

from company_brief_lab.llm import LLM


def chat(client, **kwargs):
    return asyncio.run(LLM(client).chat("m", [{"role": "user", "content": "hi"}], **kwargs))


def test_text_reply_and_token_count():
    r = chat(FakeClient(lambda m, k: reply("hello", prompt=7, gen=3)))
    assert (r.text, r.tool_calls, r.tokens) == ("hello", [], 10)


def test_tool_calls_are_returned_as_plain_dicts():
    r = chat(FakeClient(lambda m, k: reply(calls=[("web_search", {"query": "acme"})])))
    assert r.tool_calls == [{"name": "web_search", "arguments": {"query": "acme"}}]
    assert r.text == ""


def test_tools_and_think_are_passed_on_only_when_given():
    client = FakeClient(lambda m, k: reply("x"))
    chat(client)
    assert "tools" not in client.requests[0] and client.requests[0]["think"] is False
    chat(client, tools=[{"type": "function"}], think=None)
    assert client.requests[1]["tools"] == [{"type": "function"}] and "think" not in client.requests[1]


def test_model_without_a_thinking_switch_is_retried_without_it():
    def respond(messages, kwargs):
        if "think" in kwargs:
            raise RuntimeError("model does not support thinking")
        return reply("ok")
    client = FakeClient(respond)
    assert chat(client).text == "ok"
    assert len(client.requests) == 2


def test_other_errors_are_not_swallowed():
    def respond(messages, kwargs):
        raise RuntimeError("connection refused")
    with pytest.raises(RuntimeError):
        chat(FakeClient(respond))
