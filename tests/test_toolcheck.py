import asyncio

from fakes import FakeClient, perfect_model, reply

from company_brief_lab.llm import LLM, Reply
from company_brief_lab.toolcheck import (CASES, URL_SENIOR, URL_STAFF, format_table, grade, run_model)
from company_brief_lab.trace import Trace


def case(name):
    return next(c for c in CASES if c.name == name)


def call(name, **args):
    return {"name": name, "arguments": args}


def verdict(name, text="", calls=()):
    return grade(case(name), Reply(text, list(calls)))


def test_there_are_eight_cases_with_unique_names():
    assert len({c.name for c in CASES}) == len(CASES) == 8


def test_search_basic():
    assert verdict("search_basic", calls=[call("web_search", query="Harvey AI engineering roles")]) is None
    assert "no tool call" in verdict("search_basic")
    assert "expected web_search" in verdict("search_basic", calls=[call("fetch_page", url="https://x.com")])
    assert "mention Harvey" in verdict("search_basic", calls=[call("web_search", query="engineering roles")])
    assert "too long" in verdict("search_basic", calls=[call("web_search", query="Harvey " + "word " * 9)])


def test_a_malformed_call_fails_before_the_case_check():
    assert "invalid call" in verdict("search_basic", calls=[call("web_search", q="Harvey")])


def test_fetch_must_use_the_exact_first_url():
    assert verdict("fetch_first_result", calls=[call("fetch_page", url=URL_STAFF)]) is None
    assert "not the first result" in verdict("fetch_first_result", calls=[call("fetch_page", url=URL_SENIOR)])
    assert "not the first result" in verdict("fetch_first_result", calls=[call("fetch_page", url="https://harvey.ai/jobs")])


def test_stop_when_done():
    assert verdict("stop_when_done", text="It is $231,000 - $340,000.") is None
    assert "already there" in verdict("stop_when_done", calls=[call("web_search", query="harvey pay")])
    assert "does not give" in verdict("stop_when_done", text="Let me think about that.")


def test_adapt_after_error_needs_a_different_query():
    assert verdict("adapt_after_error", calls=[call("web_search", query="Harvey engineering jobs")]) is None
    assert "repeated" in verdict("adapt_after_error", calls=[call("web_search", query="Harvey AI Engineering Roles ")])
    assert "gave up" in verdict("adapt_after_error", text="Sorry, the search failed.")


def test_parallel_needs_both_companies_in_one_reply():
    both = [call("web_search", query="Harvey roles"), call("web_search", query="Instinct roles")]
    assert verdict("parallel_calls", calls=both) is None
    assert "expected 2" in verdict("parallel_calls", calls=both[:1])
    assert "both companies" in verdict("parallel_calls", calls=[both[0], call("web_search", query="Harvey pay")])


def test_short_query_and_no_invented_url_and_no_tool_needed():
    assert verdict("short_query", calls=[call("web_search", query="Harvey backend engineer pay")]) is None
    assert "too long" in verdict("short_query", calls=[call("web_search", query="what does Harvey pay its senior backend engineers in 2026")])
    assert verdict("no_invented_url", calls=[call("web_search", query="Harvey careers")]) is None
    assert "invented" in verdict("no_invented_url", calls=[call("fetch_page", url="https://harvey.ai/careers")])
    assert verdict("no_tool_needed", text="OK") is None
    assert verdict("no_tool_needed", text=" ok. ") is None
    assert "did not answer" in verdict("no_tool_needed", text="Book it")  # contains the letters, is not the word
    assert "needs no tool" in verdict("no_tool_needed", calls=[call("web_search", query="ok")])
    assert "did not answer" in verdict("no_tool_needed", text="Sure!")


def run(respond, trace=None):
    return asyncio.run(run_model(LLM(FakeClient(respond)), "fake", CASES, trace))


def test_a_perfect_model_passes_every_case():
    results, _ = run(perfect_model)
    assert [r.case for r in results if not r.passed] == []


def test_a_model_that_never_uses_tools_fails_the_cases_that_need_them():
    results, _ = run(lambda m, k: reply("I do not know."))
    failed = {r.case for r in results if not r.passed}
    assert failed == {c.name for c in CASES} - {"no_invented_url"}  # not calling fetch_page is right there


def test_an_error_fails_that_case_and_the_run_continues():
    def respond(messages, kwargs):
        if "single word OK" in messages[-1]["content"]:
            raise TimeoutError("took too long")
        return perfect_model(messages, kwargs)
    results, _ = run(respond)
    bad = [r for r in results if not r.passed]
    assert [r.case for r in bad] == ["no_tool_needed"] and bad[0].reason.startswith("error: TimeoutError")
    assert len(results) == 8


def test_the_run_is_written_to_the_trace(tmp_path):
    trace = Trace(str(tmp_path / "t.db"))
    _, session_id = run(perfect_model, trace)
    steps = trace.steps(session_id)
    assert {s["agent"] for s in steps} == {c.name for c in CASES}
    assert sum(s["kind"] == "tool_call" for s in steps) == 7   # parallel case has two, no_tool_needed none
    assert trace.get_session(session_id)["status"] == "done"
    assert trace.summary(session_id)["tokens"] == 8 * 15


def test_table_shows_scores_and_failure_reasons():
    good, _ = run(perfect_model)
    bad, _ = run(lambda m, k: reply("nope"))
    table = format_table({"good-model": good, "bad-model": bad})
    assert "8/8" in table and "good-model" in table and "bad-model" in table
    assert "Why they failed:" in table and "bad-model: search_basic: no tool call" in table
