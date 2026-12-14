import pytest

from company_brief_lab.trace import Trace


def make(tmp_path):
    t = Trace(str(tmp_path / "t.db"))
    return t, t.start_session("brief on Acme", "big", "small")


def test_steps_are_numbered_in_order_per_session(tmp_path):
    t, s1 = make(tmp_path)
    s2 = t.start_session("another", "big", "small")
    assert [t.log(s1, "lead", "model_reply", "plan") for _ in range(3)] == [1, 2, 3]
    assert t.log(s2, "lead", "model_reply", "plan") == 1  # a new session starts again at 1
    assert [r["step_no"] for r in t.steps(s1)] == [1, 2, 3]


def test_unknown_kind_is_rejected(tmp_path):
    t, s = make(tmp_path)
    with pytest.raises(ValueError):
        t.log(s, "lead", "thinking", "x")
    assert t.steps(s) == []


def test_summary_counts_per_agent(tmp_path):
    t, s = make(tmp_path)
    t.log(s, "sub1", "tool_call", 'web_search("acme")', tokens=20, seconds=0.5)
    t.log(s, "sub1", "tool_result", "5 results", tokens=380, seconds=1.0)
    t.log(s, "sub1", "model_reply", "found it", tokens=40, seconds=2.0)
    t.log(s, "lead", "model_reply", "plan", tokens=100, seconds=3.0)
    out = t.summary(s)
    assert out["steps"] == 4 and out["tool_calls"] == 1 and out["tokens"] == 540
    assert out["seconds"] == 6.5
    assert out["agents"]["sub1"] == {"steps": 3, "tool_calls": 1, "tokens": 440}
    assert out["agents"]["lead"]["tokens"] == 100


def test_session_status_and_persistence(tmp_path):
    t, s = make(tmp_path)
    t.log(s, "lead", "model_reply", "plan")
    t.finish_session(s, "failed")
    again = Trace(str(tmp_path / "t.db"))  # reopen the same file
    assert len(again.steps(s)) == 1
    assert again.db.execute("SELECT status FROM sessions WHERE id = ?", (s,)).fetchone()[0] == "failed"


def test_get_session_and_latest_session_id(tmp_path):
    t = Trace(str(tmp_path / "t.db"))
    assert t.latest_session_id() is None
    a = t.start_session("first", "big", "small")
    b = t.start_session("second", "big", "small")
    assert t.latest_session_id() == b
    assert t.get_session(a)["task"] == "first"
    assert t.get_session(999) is None
