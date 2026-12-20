"""Which local model can call tools reliably? Runs 8 small cases against each model.

    PYTHONPATH=src python scripts/tool_test.py
    PYTHONPATH=src python scripts/tool_test.py --models qwen3:8b llama3.1:8b --db briefs.db

Every run is also written to the trace store. Look at one with:
    PYTHONPATH=src python scripts/view.py briefs.db --session <id printed below>
"""

import argparse
import asyncio

import ollama

from company_brief_lab.llm import LLM
from company_brief_lab.toolcheck import CASES, format_table, run_model
from company_brief_lab.trace import Trace


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["qwen3:8b", "qwen3:4b-instruct", "llama3.1:8b"])
    ap.add_argument("--db", default="briefs.db")
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds allowed per model call")
    ap.add_argument("--think", action="store_true", help="turn thinking on (models with a thinking switch)")
    args = ap.parse_args()

    llm = LLM(ollama.AsyncClient(), timeout_s=args.timeout)
    trace = Trace(args.db)
    by_model = {}
    for model in args.models:
        print(f"testing {model} on {len(CASES)} cases ...", flush=True)
        by_model[model], session_id = await run_model(llm, model, CASES, trace, think=True if args.think else False)
        print(f"  trace session {session_id}")
    print()
    print(format_table(by_model))


if __name__ == "__main__":
    asyncio.run(main())
