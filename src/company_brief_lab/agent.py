"""One agent: a loop that asks the model, runs the tools it asks for, and repeats until it answers.

The lead agent and every sub-agent will use this same loop, each with its own task and system prompt.
The loop is plain code. The model only decides what to do next.
"""

import asyncio
import datetime
import json
import time
from dataclasses import dataclass

from company_brief_lab.tools import TOOL_DEFS, validate_call

RULES = (
    "You are a research assistant. Today's date is {today}. "
    "Use the tools to find information on the web. "
    "Search with short keyword queries of 2 to 6 words. "
    "Fetch a page only with a URL copied exactly from a search result. "
    "If a tool returns an ERROR, change your approach and try again. "
    "When you have enough to answer, reply in plain text without calling a tool. "
    "If you could not find something, say so instead of guessing."
)

WRAP_UP = (
    "You have used all your steps. Answer now in plain text, using only what you found. "
    "Say what you could not find."
)


class TransientToolError(Exception):
    """A tool raises this for a temporary failure (timeout, rate limit). The loop retries it."""


@dataclass
class AgentResult:
    answer: str
    stop_reason: str   # "answered" or "step_limit"
    rounds: int        # how many times the model was asked (not counting the final wrap-up)
    tokens: int


def system_prompt(today: str | None = None) -> str:
    return RULES.format(today=today or datetime.date.today().isoformat())


async def call_tool(tools: dict, name: str, arguments: dict, retries: int = 2, backoff_s: float = 0.5,
                    defs: list | None = None) -> str:
    """Run one tool call. Never raises: a failure comes back as text starting with ERROR,
    so the model can read it and adapt."""
    problems = validate_call(name, arguments, defs)
    if problems:
        return "ERROR: " + "; ".join(problems) + ". Fix the call and try again."
    if name not in tools:
        return f"ERROR: tool {name!r} is not available here."
    for attempt in range(retries + 1):
        try:
            return str(await tools[name](**arguments))
        except TransientToolError as e:
            if attempt == retries:
                return f"ERROR: {name} failed after {retries + 1} tries: {e}"
            await asyncio.sleep(backoff_s * 2 ** attempt)
        except Exception as e:
            return f"ERROR: {name} failed: {type(e).__name__}: {e}"


async def _timed(tools, call, defs):
    start = time.perf_counter()
    result = await call_tool(tools, call["name"], call["arguments"], defs=defs)
    return result, time.perf_counter() - start


def _log(trace, session_id, agent, kind, content, tokens=0, seconds=0.0):
    if trace is not None:
        trace.log(session_id, agent, kind, content, tokens, seconds)


async def run_agent(llm, model: str, task: str, tools: dict, trace=None, session_id=None,
                    agent: str = "agent", max_rounds: int = 8, today: str | None = None,
                    system: str | None = None, tool_defs: list = TOOL_DEFS) -> AgentResult:
    """Work on one task until the model answers in plain text or max_rounds is reached.

    tools maps a tool name to an async function, and tool_defs describes them to the model.
    Every step is written to the trace store when given.
    """
    messages = [{"role": "system", "content": system or system_prompt(today)},
                {"role": "user", "content": task}]
    tokens = 0
    for round_no in range(1, max_rounds + 1):
        start = time.perf_counter()
        reply = await llm.chat(model, messages, tool_defs)
        seconds = time.perf_counter() - start
        tokens += reply.tokens

        # The round's tokens and time are written on its first step, so totals add up.
        first = True
        if reply.text or not reply.tool_calls:
            _log(trace, session_id, agent, "model_reply", reply.text or "(empty reply)", reply.tokens, seconds)
            first = False
        for call in reply.tool_calls:
            _log(trace, session_id, agent, "tool_call", json.dumps(call),
                 reply.tokens if first else 0, seconds if first else 0.0)
            first = False

        if not reply.tool_calls:
            return AgentResult(reply.text, "answered", round_no, tokens)

        messages.append({"role": "assistant", "content": reply.text,
                         "tool_calls": [{"function": c} for c in reply.tool_calls]})
        # Several calls in one reply run at the same time: the round takes as long as the slowest.
        outcomes = await asyncio.gather(*[_timed(tools, c, tool_defs) for c in reply.tool_calls])
        for call, (result, took) in zip(reply.tool_calls, outcomes):
            _log(trace, session_id, agent, "tool_result", result, 0, took)
            messages.append({"role": "tool", "tool_name": call["name"], "content": result})

    # Out of steps: one last call without tools, so the run ends with an answer and not a gap.
    messages.append({"role": "user", "content": WRAP_UP})
    start = time.perf_counter()
    reply = await llm.chat(model, messages)
    tokens += reply.tokens
    _log(trace, session_id, agent, "model_reply", reply.text or "(empty reply)", reply.tokens,
         time.perf_counter() - start)
    return AgentResult(reply.text, "step_limit", max_rounds, tokens)
