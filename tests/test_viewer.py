import json

import pytest

from company_brief_lab.trace import Trace
from company_brief_lab.viewer import MAX_QUERY_WORDS, build_html, flagged_steps, flags


def step(kind, content, agent="sub1", no=1):
    return {"kind": kind, "content": content, "agent": agent, "step_no": no, "tokens": 0, "seconds": 0.0}


def search(query):
    return step("tool_call", json.dumps({"name": "web_search", "arguments": {"query": query}}))


def test_verbose_query_is_flagged_but_the_limit_itself_is_fine():
    assert flags(search(" ".join(["word"] * MAX_QUERY_WORDS))) == []
    assert flags(search(" ".join(["word"] * (MAX_QUERY_WORDS + 1)))) == [f"verbose query ({MAX_QUERY_WORDS + 1} words)"]


def test_tool_call_that_is_not_our_json_is_not_flagged_and_does_not_crash():
    assert flags(step("tool_call", "web_search(acme)")) == []
    assert flags(step("tool_call", "5")) == []             # valid JSON, but not a call
    assert flags(step("tool_call", '{"arguments": 3}')) == []


def test_empty_and_error_tool_results_are_flagged():
    assert flags(step("tool_result", "   \n")) == ["empty tool result"]
    assert flags(step("tool_result", "ERROR: timeout")) == ["tool error"]
    assert flags(step("tool_result", "5 results about Acme")) == []


def test_model_replies_are_never_flagged():
    assert flags(step("model_reply", "")) == []


def make_session(tmp_path):
    t = Trace(str(tmp_path / "t.db"))
    s = t.start_session("Brief on <b>Acme</b>", "big", "small")
    t.log(s, "lead", "model_reply", "plan", 10, 1.0)
    t.log(s, "sub1", "tool_call", json.dumps({"name": "web_search", "arguments": {"query": "a b c d e f g h i j"}}), 5, 0.5)
    t.log(s, "sub1", "tool_result", "<script>alert(1)</script>\n" + "x" * 400, 100, 1.0)
    t.log(s, "sub2", "tool_result", "", 0, 0.2)
    return t, s


def test_page_shows_the_task_agents_totals_and_flags(tmp_path):
    t, s = make_session(tmp_path)
    page = build_html(t, s)
    for text in ("Session 1", "lead", "sub1", "sub2", "4</b> steps", "2</b> flagged steps",
                 "verbose query (10 words)", "empty tool result"):
        assert text in page


def test_everything_from_the_run_is_escaped(tmp_path):
    t, s = make_session(tmp_path)
    page = build_html(t, s)
    assert "<script" not in page.replace("<style>", "")  # the page itself has no script
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "Brief on &lt;b&gt;Acme&lt;/b&gt;" in page


def test_long_steps_are_folded(tmp_path):
    t, s = make_session(tmp_path)
    assert "<details>" in build_html(t, s)


def test_unknown_session_is_an_error(tmp_path):
    t, _ = make_session(tmp_path)
    with pytest.raises(ValueError):
        build_html(t, 99)


def test_empty_session_still_renders(tmp_path):
    t = Trace(str(tmp_path / "e.db"))
    s = t.start_session("nothing yet", "big", "small")
    assert "No steps recorded yet." in build_html(t, s)
    assert flagged_steps(t.steps(s)) == []
