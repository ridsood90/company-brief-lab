"""The lead agent and its sub-agents.

The lead is an ordinary agent loop. Its only tool is run_subagent, and a sub-agent is another agent
loop with the web tools. When the lead asks for several sub-agents in one reply, the loop runs them
at the same time, exactly as it runs several searches. The limits are in code, not in the prompt.
"""

import asyncio
import datetime
from dataclasses import dataclass

from company_brief_lab.agent import AgentResult, run_agent, system_prompt
from company_brief_lab.tools import LEAD_TOOL_DEFS

LEAD_RULES = (
    "You are the lead researcher. Today's date is {today}. "
    "Write a one-page brief about a company for a software engineer deciding whether to apply there. "
    "Cover what the company builds, what its engineering team works on, which engineering roles are open "
    "and what they require, and pay if it is published. "
    "First break the work into 3 to 5 separate questions and start ALL of them in ONE reply by calling "
    "run_subagent several times at once. A sub-agent knows nothing except its question, so each question "
    "must name the company and say exactly what to find. "
    "When the findings are back, write the brief from them only: add no facts of your own, and keep each "
    "fact's source URL next to it. Never write that something does not exist or is not offered unless a "
    "finding quotes a page that says so. List anything the findings did not cover, or that a sub-agent "
    "could not check, under 'Not found', and say which. "
    "Start more sub-agents only if an important topic is missing. You cannot search the web yourself."
)

SUB_EXTRA = (
    " You have one narrow question. Search, then fetch and read at least one page before you state any "
    "fact: a search snippet is not a source. Finish with findings as a bullet list. Each bullet has the "
    "fact, the URL of the page, and a short exact quote from that page in quotation marks. "
    "If a search or fetch fails or returns nothing, say 'could not check' and what failed. Never say that "
    "something does not exist because a tool failed or returned nothing."
)


@dataclass
class BriefResult:
    brief: str
    stop_reason: str    # the lead's: "answered" or "step_limit"
    lead_rounds: int
    subagents: int      # how many sub-agents were started
    tokens: int         # lead and sub-agents together


def lead_system(today: str | None = None) -> str:
    return LEAD_RULES.format(today=today or datetime.date.today().isoformat())


def sub_system(today: str | None = None) -> str:
    return system_prompt(today) + SUB_EXTRA


async def run_brief(llm, lead_model: str, sub_model: str, company: str, web_factory, trace=None,
                    session_id=None, max_subagents: int = 5, max_parallel: int = 3,
                    sub_rounds: int = 6, lead_rounds: int = 4, today: str | None = None) -> BriefResult:
    """Research one company. web_factory() makes a fresh WebTools for each sub-agent."""
    started = 0
    sub_tokens = 0
    gate = asyncio.Semaphore(max_parallel)   # Ollama serves a few requests at once; the rest wait here

    async def run_subagent(question: str) -> str:
        nonlocal started, sub_tokens
        # No await between the check and the increment, so concurrent calls cannot both take the last place.
        if started >= max_subagents:
            raise ValueError(f"limit of {max_subagents} sub-agents reached. Write the brief from the findings you have")
        started += 1
        name = f"sub-{started}"
        async with gate:
            web = web_factory()
            try:
                result = await run_agent(llm, sub_model, question, web.tools, trace, session_id, agent=name,
                                         max_rounds=sub_rounds, system=sub_system(today))
            finally:
                await web.aclose()
        sub_tokens += result.tokens
        note = "" if result.stop_reason == "answered" else "[this sub-agent ran out of steps, so its findings may be incomplete]\n"
        return note + result.answer

    lead: AgentResult = await run_agent(
        llm, lead_model, f"Write the brief for: {company}", {"run_subagent": run_subagent}, trace, session_id,
        agent="lead", max_rounds=lead_rounds, system=lead_system(today), tool_defs=LEAD_TOOL_DEFS)
    return BriefResult(lead.answer, lead.stop_reason, lead.rounds, started, lead.tokens + sub_tokens)
