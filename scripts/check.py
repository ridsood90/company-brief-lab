"""Is everything ready for a real run? Checks Ollama, the model, web search and page fetching.

    PYTHONPATH=src python scripts/check.py
    PYTHONPATH=src python scripts/check.py --model qwen3:8b

Prints one line per check with what it found. Exits with code 1 if anything failed.
"""

import argparse
import asyncio
import sys

import ollama

from company_brief_lab.llm import LLM
from company_brief_lab.readiness import check_ready, format_checks
from company_brief_lab.web import WebTools


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()

    client = ollama.AsyncClient()
    async with WebTools() as web:
        results = await check_ready(client, LLM(client, timeout_s=args.timeout), args.model, web)
    print(format_checks(results))
    return 0 if all(c.ok for c in results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
