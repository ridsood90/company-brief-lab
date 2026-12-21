"""Write a cited brief for one or more companies. A lead agent plans, sub-agents research in parallel.

    PYTHONPATH=src python scripts/brief.py                   # asks which companies
    PYTHONPATH=src python scripts/brief.py "Acme Robotics" "Example Corp"

Companies are done one after another, each in its own session. A readiness check runs first.
Each brief is printed and saved under briefs/. Look at a run with:
    PYTHONPATH=src python scripts/view.py briefs.db --session <id printed below>
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path

import ollama

from company_brief_lab.lead import run_brief
from company_brief_lab.llm import LLM
from company_brief_lab.readiness import check_ready, format_checks
from company_brief_lab.trace import Trace
from company_brief_lab.web import WebTools


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "company"


def ask_companies() -> list[str]:
    raw = input("Companies to research (comma separated): ")
    return [c.strip() for c in raw.split(",") if c.strip()]


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("companies", nargs="*", help="company names; if none, you are asked")
    ap.add_argument("--lead-model", default="qwen3:8b")
    ap.add_argument("--sub-model", default="qwen3:8b")
    ap.add_argument("--db", default="briefs.db")
    ap.add_argument("--out-dir", default="briefs")
    ap.add_argument("--max-subagents", type=int, default=5)
    ap.add_argument("--max-parallel", type=int, default=3, help="sub-agents running at the same time")
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds allowed per model call")
    args = ap.parse_args()

    companies = args.companies or ask_companies()
    if not companies:
        print("No companies given.")
        return 1

    client = ollama.AsyncClient()
    llm = LLM(client, timeout_s=args.timeout)
    for model in dict.fromkeys([args.lead_model, args.sub_model]):
        async with WebTools() as web:
            checks = await check_ready(client, llm, model, web)
        print(format_checks(checks), "\n")
        if not all(c.ok for c in checks):
            return 1

    trace = Trace(args.db)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    for company in companies:
        print(f"=== {company} ===", flush=True)
        session_id = trace.start_session(f"brief: {company}", args.lead_model, args.sub_model)
        try:
            result = await run_brief(llm, args.lead_model, args.sub_model, company, WebTools, trace, session_id,
                                     max_subagents=args.max_subagents, max_parallel=args.max_parallel)
        except Exception as e:     # one company failing must not stop the others
            trace.finish_session(session_id, "failed")
            print(f"FAILED: {type(e).__name__}: {e}\n")
            continue
        trace.finish_session(session_id, "done" if result.stop_reason == "answered" else result.stop_reason)
        path = out_dir / f"{slug(company)}-session{session_id}.md"
        path.write_text(result.brief + "\n")
        print(result.brief)
        if result.subagents == 0:
            print("\nWARNING: the lead wrote this brief without starting any sub-agent, so nothing in it was researched.")
        print(f"\n{result.subagents} sub-agents, {result.lead_rounds} lead rounds, {result.tokens} tokens in total. "
              f"Saved {path}. Trace session {session_id}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
