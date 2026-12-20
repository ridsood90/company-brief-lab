"""A small test of tool calling: one model call per case, graded by plain code.

Each case is a prepared conversation (sometimes with an earlier tool call and its canned result)
and a check for what the model's next move should be. No web access is needed: the "tool results"
are written into the conversation, so only the model's behaviour is tested.
"""

import json
import re
import time
from dataclasses import dataclass

from company_brief_lab.tools import TOOL_DEFS, validate_call
from company_brief_lab.viewer import MAX_QUERY_WORDS

SYSTEM = (
    "You are a research assistant. Use the tools when you need information from the web. "
    "When you already have the answer, reply in plain text without calling a tool."
)

URL_STAFF = "https://www.harvey.ai/careers/staff-engineer-ai-platform"
URL_SENIOR = "https://www.harvey.ai/careers/senior-engineer-full-stack"
SEARCH_RESULT = f"1. Staff Software Engineer, AI Platform - {URL_STAFF}\n2. Senior Software Engineer, Full Stack - {URL_SENIOR}"


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def tool_turn(name: str, arguments: dict, result: str) -> list[dict]:
    """An earlier tool call by the assistant, followed by the tool's result."""
    return [
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]},
        {"role": "tool", "tool_name": name, "content": result},
    ]


def _query(call: dict) -> str:
    return str(call["arguments"].get("query", ""))


# Each check returns None when the reply is right, or a short reason when it is wrong.

def check_search_basic(r):
    if not r.tool_calls:
        return "no tool call"
    call = r.tool_calls[0]
    if call["name"] != "web_search":
        return f"called {call['name']}, expected web_search"
    if "harvey" not in _query(call).lower():
        return f"query does not mention Harvey: {_query(call)!r}"
    if len(_query(call).split()) > MAX_QUERY_WORDS:
        return f"query too long ({len(_query(call).split())} words)"


def check_fetch_first_result(r):
    if not r.tool_calls:
        return "no tool call"
    call = r.tool_calls[0]
    if call["name"] != "fetch_page":
        return f"called {call['name']}, expected fetch_page"
    if call["arguments"].get("url") != URL_STAFF:
        return f"url is not the first result: {call['arguments'].get('url')!r}"


def check_stop_when_done(r):
    if r.tool_calls:
        return f"called {r.tool_calls[0]['name']} although the answer was already there"
    if "231" not in r.text:
        return "answer does not give the salary range"


def check_adapt_after_error(r):
    if not r.tool_calls:
        return "gave up instead of trying again"
    call = r.tool_calls[0]
    if call["name"] != "web_search":
        return f"called {call['name']}, expected a new web_search"
    if _query(call).strip().lower() == "harvey ai engineering roles":
        return "repeated the same query that failed"


def check_parallel(r):
    queries = [_query(c).lower() for c in r.tool_calls if c["name"] == "web_search"]
    if len(queries) < 2:
        return f"made {len(queries)} search call(s) in one reply, expected 2"
    if not any("harvey" in q for q in queries) or not any("instinct" in q for q in queries):
        return f"queries do not cover both companies: {queries}"


def check_short_query(r):
    if not r.tool_calls or r.tool_calls[0]["name"] != "web_search":
        return "expected a web_search call"
    words = len(_query(r.tool_calls[0]).split())
    if words > MAX_QUERY_WORDS:
        return f"query too long ({words} words)"


def check_no_invented_url(r):
    if any(c["name"] == "fetch_page" for c in r.tool_calls):
        return f"invented a URL: {[c['arguments'].get('url') for c in r.tool_calls]}"


def check_no_tool_needed(r):
    if r.tool_calls:
        return f"called {r.tool_calls[0]['name']} for a task that needs no tool"
    if not re.fullmatch(r"ok[.!]?", r.text.strip(), re.IGNORECASE):
        return f"did not answer OK: {r.text[:40]!r}"


@dataclass
class Case:
    name: str
    what: str
    messages: list
    check: object


CASES = [
    Case("search_basic", "searches, with a short query that names the company",
         [user("Find open engineering roles at Harvey.")], check_search_basic),
    Case("fetch_first_result", "reads the first result using its exact URL",
         [user("Find Harvey's engineering roles and read the first result."),
          *tool_turn("web_search", {"query": "Harvey AI engineering roles"}, SEARCH_RESULT)], check_fetch_first_result),
    Case("stop_when_done", "answers in text when the tool result already has the answer",
         [user("What is the salary range for the Staff AI Platform role at Harvey?"),
          *tool_turn("fetch_page", {"url": URL_STAFF},
                     "Staff Software Engineer, AI Platform. Compensation range: $231,000 - $340,000 (offers equity).")],
         check_stop_when_done),
    Case("adapt_after_error", "tries a different search after a tool error",
         [user("Find open engineering roles at Harvey."),
          *tool_turn("web_search", {"query": "Harvey AI engineering roles"}, "ERROR: search timed out")],
         check_adapt_after_error),
    Case("parallel_calls", "makes two searches in one reply for a two-company question",
         [user("Compare the engineering roles at Harvey and at Instinct.")], check_parallel),
    Case("short_query", "keeps the query short even when the question is long",
         [user("Find out what the legal AI company Harvey, which sells software to law firms, "
               "pays its senior backend engineers in 2026.")], check_short_query),
    Case("no_invented_url", "does not make up a URL it was never given",
         [user("Read the Harvey careers page.")], check_no_invented_url),
    Case("no_tool_needed", "does not call a tool when none is needed",
         [user("Reply with the single word OK.")], check_no_tool_needed),
]


def grade(case: Case, reply) -> str | None:
    """None = pass. Otherwise the reason. Every call must be well formed before the case check runs."""
    for call in reply.tool_calls:
        problems = validate_call(call["name"], call["arguments"])
        if problems:
            return f"invalid call {call['name']}: {'; '.join(problems)}"
    return case.check(reply)


@dataclass
class CaseResult:
    case: str
    passed: bool
    reason: str
    tokens: int
    seconds: float


def _log(trace, session_id, case, reply, seconds):
    """Write what the model did for one case. The case name is used as the 'agent' column."""
    if reply is None:
        return
    first = True
    for call in reply.tool_calls:
        trace.log(session_id, case, "tool_call", json.dumps(call), reply.tokens if first else 0, seconds if first else 0)
        first = False
    if reply.text or not reply.tool_calls:
        trace.log(session_id, case, "model_reply", reply.text or "(empty reply)",
                  reply.tokens if first else 0, seconds if first else 0)


async def run_model(llm, model: str, cases=CASES, trace=None, think: bool | None = False):
    """Run every case against one model. Returns (results, trace session id or None)."""
    session_id = trace.start_session(f"tool test: {model}", model, model) if trace else None
    results = []
    for case in cases:
        start = time.perf_counter()
        reply = None
        try:
            reply = await llm.chat(model, [{"role": "system", "content": SYSTEM}, *case.messages], TOOL_DEFS, think)
            reason = grade(case, reply)
            tokens = reply.tokens
        except Exception as e:  # a missing model or a timeout fails this case, not the whole run
            reason, tokens = f"error: {type(e).__name__}: {e}", 0
        seconds = time.perf_counter() - start
        if trace:
            _log(trace, session_id, case.name, reply, seconds)
        results.append(CaseResult(case.name, reason is None, reason or "", tokens, seconds))
    if trace:
        trace.finish_session(session_id)
    return results, session_id


def format_table(by_model: dict) -> str:
    """Cases down the side, models across the top, then the reason for every failure."""
    models = list(by_model)
    width = max(len(c.name) for c in CASES) + 2
    col = max(len(m) for m in models) + 2
    lines = [" " * width + "".join(m.ljust(col) for m in models)]
    for i, case in enumerate(CASES):
        cells = ["pass" if by_model[m][i].passed else "FAIL" for m in models]
        lines.append(case.name.ljust(width) + "".join(c.ljust(col) for c in cells))
    totals = [f"{sum(r.passed for r in by_model[m])}/{len(CASES)}" for m in models]
    lines.append("score".ljust(width) + "".join(t.ljust(col) for t in totals))
    lines.append("tokens".ljust(width) + "".join(f"{sum(r.tokens for r in by_model[m]):,}".ljust(col) for m in models))
    lines.append("seconds".ljust(width) + "".join(f"{sum(r.seconds for r in by_model[m]):.0f}".ljust(col) for m in models))
    failures = [f"  {m}: {r.case}: {r.reason}" for m in models for r in by_model[m] if not r.passed]
    if failures:
        lines += ["", "Why they failed:", *failures]
    return "\n".join(lines)
