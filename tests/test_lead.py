import asyncio
import time

from fakes import FakeClient, reply

from company_brief_lab.lead import lead_system, run_brief, sub_system
from company_brief_lab.llm import LLM
from company_brief_lab.trace import Trace


class FakeWeb:
    def __init__(self, delay=0.0):
        self.delay, self.closed = delay, False

    @property
    def tools(self):
        return {"web_search": self.search, "fetch_page": self.fetch}

    async def search(self, query):
        await asyncio.sleep(self.delay)
        return "1. Jobs - https://acme.example/jobs\n   open roles"

    async def fetch(self, url):
        await asyncio.sleep(self.delay)
        return "Senior Backend Engineer. Requirements: Python."

    async def aclose(self):
        self.closed = True


def factory(delay=0.0):
    made = []

    def make():
        made.append(FakeWeb(delay))
        return made[-1]
    return make, made


def tools_of(kwargs):
    return [t["function"]["name"] for t in kwargs.get("tools", [])]


def scripted(questions, brief="THE BRIEF"):
    """A lead that starts one sub-agent per question, and sub-agents that search, fetch and answer."""
    def respond(messages, kwargs):
        if tools_of(kwargs) == ["run_subagent"]:
            if messages[-1]["role"] == "user":
                return reply(calls=[("run_subagent", {"question": q}) for q in questions])
            return reply(brief)
        last = messages[-1]
        if last["role"] == "user":
            return reply(calls=[("web_search", {"query": "acme jobs"})])
        if last["tool_name"] == "web_search":
            return reply(calls=[("fetch_page", {"url": "https://acme.example/jobs"})])
        return reply(f'- fact for: {messages[1]["content"]} https://acme.example/jobs "Requirements: Python"')
    return respond


def go(client, make, trace=None, sid=None, **kw):
    return asyncio.run(run_brief(LLM(client), "big", "small", "Acme", make, trace, sid, **kw))


def lead_requests(client):
    return [r for r in client.requests if tools_of(r) == ["run_subagent"]]


def test_lead_starts_subagents_and_writes_the_brief_from_their_findings(tmp_path):
    trace = Trace(str(tmp_path / "t.db"))
    sid = trace.start_session("t", "big", "small")
    client, (make, made) = FakeClient(scripted(["q1", "q2", "q3"])), factory()
    result = go(client, make, trace, sid)
    assert (result.brief, result.stop_reason, result.lead_rounds, result.subagents) == ("THE BRIEF", "answered", 2, 3)
    assert {s["agent"] for s in trace.steps(sid)} == {"lead", "sub-1", "sub-2", "sub-3"}
    results = [m["content"] for m in lead_requests(client)[-1]["messages"] if m["role"] == "tool"]
    assert sorted(r.split(":")[1].split(" https")[0].strip() for r in results) == ["q1", "q2", "q3"]
    assert {r["model"] for r in lead_requests(client)} == {"big"}
    assert {r["model"] for r in client.requests if r not in lead_requests(client)} == {"small"}


def test_tokens_of_lead_and_subagents_add_up():
    client, (make, _) = FakeClient(scripted(["q1", "q2", "q3"])), factory()
    assert go(client, make).tokens == (2 + 3 * 3) * 15


def test_subagents_run_at_the_same_time_and_the_gate_limits_them():
    make, _ = factory(delay=0.2)                       # each sub-agent waits 0.2 s twice
    start = time.perf_counter()
    go(FakeClient(scripted(["q1", "q2", "q3"])), make, max_parallel=3)
    together = time.perf_counter() - start
    make, _ = factory(delay=0.2)
    start = time.perf_counter()
    go(FakeClient(scripted(["q1", "q2", "q3"])), make, max_parallel=1)
    one_by_one = time.perf_counter() - start
    assert together < 0.9 and one_by_one > 1.1


def test_the_limit_on_subagents_is_enforced_in_code():
    client, (make, made) = FakeClient(scripted([f"q{i}" for i in range(7)])), factory()
    result = go(client, make, max_subagents=5)
    assert result.subagents == 5 and len(made) == 5
    results = [m["content"] for m in lead_requests(client)[-1]["messages"] if m["role"] == "tool"]
    assert sum(r.startswith("ERROR") and "limit of 5" in r for r in results) == 2


def test_each_subagent_gets_its_own_web_tools_and_they_are_closed():
    make, made = factory()
    go(FakeClient(scripted(["q1", "q2"])), make)
    assert len(made) == 2 and made[0] is not made[1] and all(w.closed for w in made)


def test_a_badly_formed_call_starts_nothing():
    make, made = factory()
    client = FakeClient(lambda m, k: reply("DONE") if m[-1]["role"] == "tool" else reply(calls=[("run_subagent", {})]))
    result = go(client, make)
    assert result.subagents == 0 and made == []
    assert "missing argument 'question'" in client.requests[1]["messages"][-1]["content"]


def test_a_failing_subagent_does_not_stop_the_others():
    base = scripted(["q1", "q2", "q3"])

    def respond(messages, kwargs):
        if "web_search" in tools_of(kwargs) and messages[1]["content"] == "q2":
            raise RuntimeError("boom")
        return base(messages, kwargs)
    client, (make, made) = FakeClient(respond), factory()
    result = go(client, make)
    results = [m["content"] for m in lead_requests(client)[-1]["messages"] if m["role"] == "tool"]
    assert result.brief == "THE BRIEF" and len(results) == 3
    assert sum(r.startswith("ERROR") and "boom" in r for r in results) == 1
    assert all(w.closed for w in made)


def test_a_subagent_that_runs_out_of_steps_says_so():
    def respond(messages, kwargs):
        if tools_of(kwargs) == ["run_subagent"]:
            return reply("DONE") if messages[-1]["role"] == "tool" else reply(calls=[("run_subagent", {"question": "q1"})])
        return reply("partial notes") if "tools" not in kwargs else reply(calls=[("web_search", {"query": "more"})])
    client, (make, _) = FakeClient(respond), factory()
    go(client, make, sub_rounds=2)
    told = lead_requests(client)[-1]["messages"][-1]["content"]
    assert told.startswith("[this sub-agent ran out of steps") and told.endswith("partial notes")


def test_a_lead_that_starts_nobody_is_visible_in_the_result():
    make, made = factory()
    result = go(FakeClient(lambda m, k: reply("made up brief")), make)
    assert (result.subagents, result.brief) == (0, "made up brief") and made == []


def test_prompts_and_tools():
    client, (make, _) = FakeClient(scripted(["q1"])), factory()
    go(client, make, today="2026-12-21")
    lead_req = lead_requests(client)[0]
    assert tools_of(lead_req) == ["run_subagent"]                      # the lead cannot search
    assert "2026-12-21" in lead_req["messages"][0]["content"] == lead_system("2026-12-21")
    sub_req = next(r for r in client.requests if "web_search" in tools_of(r))
    assert tools_of(sub_req) == ["web_search", "fetch_page"]
    assert sub_req["messages"][0]["content"] == sub_system("2026-12-21")
    assert "snippet is not a source" in sub_req["messages"][0]["content"]
