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


def test_round_numbers_count_model_calls_per_agent():
    from company_brief_lab.viewer import round_numbers
    steps = [
        step("model_reply", "plan", agent="lead"),
        step("tool_call", "{}", agent="sub-1"),
        step("tool_call", "{}", agent="sub-2"),      # another agent: its own count
        step("tool_result", "r", agent="sub-1"),
        step("model_reply", "thinking", agent="sub-1"),   # same round as the call that follows
        step("tool_call", "{}", agent="sub-1"),
        step("tool_result", "r", agent="sub-1"),
        step("model_reply", "answer", agent="sub-1"),
    ]
    assert round_numbers(steps) == [1, 1, 1, None, 2, 2, None, 3]


def test_page_has_a_round_column(tmp_path):
    t, s = make_session(tmp_path)
    assert "<th class=\"num\">Round</th>" in build_html(t, s)


def test_timeline_table_is_fixed_layout_so_long_strings_wrap(tmp_path):
    from company_brief_lab.trace import Trace
    from company_brief_lab.viewer import build_html as render
    t = Trace(str(tmp_path / "t.db"))
    s = t.start_session("x", "m", "m")
    t.log(s, "a", "tool_result", "u" * 400, 0, 1.0)
    t.finish_session(s)
    html = render(t, s)
    assert 'class="tl"' in html and "table-layout:fixed" in html and "overflow-wrap:anywhere" in html


def test_viewer_shows_elapsed_and_agent_time(tmp_path):
    from company_brief_lab.trace import Trace
    from company_brief_lab.viewer import build_html as render
    t = Trace(str(tmp_path / "t.db"))
    s = t.start_session("x", "m", "m")
    t.log(s, "a", "model_reply", "hi", 1, 5.0)
    t.log(s, "b", "model_reply", "hi", 1, 5.0)
    t.finish_session(s)
    assert t.summary(s)["elapsed"] is not None
    html = render(t, s)
    assert "seconds elapsed" in html and "seconds of agent time" in html


def test_old_database_gets_finished_at_column(tmp_path):
    import sqlite3
    from company_brief_lab.trace import Trace
    path = str(tmp_path / "old.db")
    db = sqlite3.connect(path)
    db.executescript("CREATE TABLE sessions(id INTEGER PRIMARY KEY, task TEXT, lead_model TEXT, sub_model TEXT, started_at REAL, status TEXT);"
                     "CREATE TABLE steps(id INTEGER PRIMARY KEY, session_id INT, step_no INT, agent TEXT, kind TEXT, content TEXT, tokens INT, seconds REAL, UNIQUE(session_id, step_no));"
                     "INSERT INTO sessions VALUES(1,'t','m','m',1.0,'done');")
    db.commit(); db.close()
    t = Trace(path)
    assert t.summary(1)["elapsed"] is None
