import asyncio
import time

import pytest
from fakes import FakeClient, reply

from company_brief_lab.agent import TransientToolError, call_tool, run_agent, system_prompt
from company_brief_lab.llm import LLM
from company_brief_lab.trace import Trace
from company_brief_lab.viewer import flagged_steps


def run(client, tools, **kwargs):
    return asyncio.run(run_agent(LLM(client), "m", "find the roles", tools, **kwargs))


def searcher(log):
    async def web_search(query):
        log.append(query)
        return f"1. Role page - https://example.com/jobs\n   {query}"
    return {"web_search": web_search}


def search_then_answer(messages, kwargs):
    if messages[-1]["role"] == "tool":
        return reply("Two roles are open.")
    return reply(calls=[("web_search", {"query": "acme roles"})])


def test_answers_without_tools():
    result = run(FakeClient(lambda m, k: reply("done")), {})
    assert (result.answer, result.stop_reason, result.rounds) == ("done", "answered", 1)


def test_tool_result_goes_back_to_the_model_and_tokens_add_up():
    log = []
    client = FakeClient(search_then_answer)
    result = run(client, searcher(log))
    assert result.answer == "Two roles are open." and result.rounds == 2
    assert log == ["acme roles"]
    sent = client.requests[1]["messages"]
    assert sent[-2]["role"] == "assistant" and sent[-2]["tool_calls"][0]["function"]["name"] == "web_search"
    assert sent[-1]["role"] == "tool" and sent[-1]["tool_name"] == "web_search" and "acme roles" in sent[-1]["content"]
    assert result.tokens == 30  # two model calls of 10 + 5


def test_calls_in_one_reply_run_at_the_same_time():
    async def slow(query):
        await asyncio.sleep(0.3)
        return query
    client = FakeClient(lambda m, k: reply("ok") if m[-1]["role"] == "tool"
                        else reply(calls=[("web_search", {"query": "a b"}), ("web_search", {"query": "c d"})]))
    start = time.perf_counter()
    run(client, {"web_search": slow})
    assert time.perf_counter() - start < 0.5   # one sleep, not two


def test_a_bad_call_is_not_run_and_the_model_is_told():
    log = []
    client = FakeClient(lambda m, k: reply("gave up") if m[-1]["role"] == "tool"
                        else reply(calls=[("web_search", {})]))
    run(client, searcher(log))
    assert log == []
    told = client.requests[1]["messages"][-1]["content"]
    assert told.startswith("ERROR") and "missing argument 'query'" in told


def test_unknown_or_missing_tool_is_an_error_text():
    assert asyncio.run(call_tool({}, "web_search", {"query": "x"})).startswith("ERROR: tool 'web_search' is not available")
    assert "unknown tool" in asyncio.run(call_tool({}, "delete_all", {}))


def test_transient_error_is_retried_then_succeeds():
    attempts = []

    async def flaky(query):
        attempts.append(1)
        if len(attempts) < 3:
            raise TransientToolError("timeout")
        return "fine"
    assert asyncio.run(call_tool({"web_search": flaky}, "web_search", {"query": "x"}, backoff_s=0)) == "fine"
    assert len(attempts) == 3


def test_transient_error_gives_up_with_an_error_text():
    async def down(query):
        raise TransientToolError("timeout")
    out = asyncio.run(call_tool({"web_search": down}, "web_search", {"query": "x"}, retries=1, backoff_s=0))
    assert out.startswith("ERROR") and "2 tries" in out


def test_other_errors_are_not_retried():
    attempts = []

    async def broken(query):
        attempts.append(1)
        raise ValueError("bad page")
    out = asyncio.run(call_tool({"web_search": broken}, "web_search", {"query": "x"}, backoff_s=0))
    assert out.startswith("ERROR") and "ValueError" in out and len(attempts) == 1


def test_step_limit_ends_with_a_wrap_up_answer_without_tools():
    client = FakeClient(lambda m, k: reply("best I have") if "tools" not in k
                        else reply(calls=[("web_search", {"query": "more"})]))
    result = run(client, searcher([]), max_rounds=3)
    assert (result.answer, result.stop_reason, result.rounds) == ("best I have", "step_limit", 3)
    assert len(client.requests) == 4 and "tools" not in client.requests[-1]
    assert "used all your steps" in client.requests[-1]["messages"][-1]["content"]


def test_system_prompt_has_the_date():
    assert "2026-12-20" in system_prompt("2026-12-20")
    client = FakeClient(lambda m, k: reply("x"))
    run(client, {}, today="2026-12-20")
    assert "2026-12-20" in client.requests[0]["messages"][0]["content"]


def test_every_step_is_traced_and_errors_are_flagged(tmp_path):
    trace = Trace(str(tmp_path / "t.db"))
    sid = trace.start_session("t", "m", "m")
    client = FakeClient(lambda m, k: reply("done") if m[-1]["role"] == "tool"
                        else reply(calls=[("web_search", {"query": "acme roles"}), ("web_search", {})]))
    run(client, searcher([]), trace=trace, session_id=sid, agent="lead")
    steps = trace.steps(sid)
    assert [s["kind"] for s in steps] == ["tool_call", "tool_call", "tool_result", "tool_result", "model_reply"]
    assert all(s["agent"] == "lead" for s in steps)
    assert sum(s["tokens"] for s in steps) == 30
    assert any(s["content"].startswith("ERROR") for s in steps)
    assert len(flagged_steps(steps)) == 1
