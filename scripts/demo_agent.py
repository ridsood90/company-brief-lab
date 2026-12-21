"""Run one agent on a task with made-up web pages, so you can watch the loop before real web tools exist.

    PYTHONPATH=src python scripts/demo_agent.py
    PYTHONPATH=src python scripts/demo_agent.py "Which Acme Robotics roles ask for Python?" --model qwen3:8b

The company and pages are invented. The run is written to the trace store; open it with:
    PYTHONPATH=src python scripts/view.py briefs.db
"""

import argparse
import asyncio

import ollama

from company_brief_lab.agent import run_agent
from company_brief_lab.llm import LLM
from company_brief_lab.trace import Trace

PAGES = {
    "https://acme-robotics.example/careers/backend": (
        "Acme Robotics careers. Senior Backend Engineer, Fleet Platform. Requirements: 6 years of "
        "backend experience, Python or Go, experience with queues and observability. Pay range 95,000 to 130,000 EUR."
    ),
    "https://acme-robotics.example/careers/ml": (
        "Acme Robotics careers. Machine Learning Engineer, Perception. Requirements: PyTorch, "
        "experience shipping models to production, C++ is a plus."
    ),
    "https://acme-robotics.example/about": (
        "Acme Robotics builds warehouse robots and the software that coordinates fleets of them."
    ),
}


async def web_search(query: str) -> str:
    words = {w.lower() for w in query.split()}
    hits = [url for url, text in PAGES.items() if words & {w.strip(".,").lower() for w in text.split()} or "acme" in words]
    if not hits:
        return "No results."
    return "\n".join(f"{i}. {url.rsplit('/', 1)[-1]} - {url}\n   {PAGES[url][:80]}" for i, url in enumerate(hits[:5], 1))


async def fetch_page(url: str) -> str:
    if url not in PAGES:
        raise ValueError("page not found")
    return PAGES[url]


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", default="What engineering roles does Acme Robotics have open, and what do they require?")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--db", default="briefs.db")
    ap.add_argument("--max-rounds", type=int, default=8)
    args = ap.parse_args()

    trace = Trace(args.db)
    session_id = trace.start_session(args.task, args.model, args.model)
    result = await run_agent(LLM(ollama.AsyncClient()), args.model, args.task,
                             {"web_search": web_search, "fetch_page": fetch_page},
                             trace=trace, session_id=session_id, agent="demo", max_rounds=args.max_rounds)
    trace.finish_session(session_id, "done" if result.stop_reason == "answered" else result.stop_reason)
    print(result.answer)
    print(f"\n{result.stop_reason} after {result.rounds} rounds, {result.tokens} tokens. Trace session {session_id}.")


if __name__ == "__main__":
    asyncio.run(main())
