"""Write a made-up session, so the viewer can be tried before any real agent exists.

    PYTHONPATH=src python scripts/demo_trace.py demo.db
    PYTHONPATH=src python scripts/view.py demo.db
"""

import json
import sys

from company_brief_lab.trace import Trace


def call(name: str, **arguments) -> str:
    return json.dumps({"name": name, "arguments": arguments})


def main(path: str) -> None:
    t = Trace(path)
    s = t.start_session("Brief on Harvey AI", "qwen3:8b", "qwen3:8b")
    t.log(s, "lead", "model_reply", "Plan: 1) product 2) engineering roles 3) pay. Launch sub1 and sub2.", 120, 3.1)
    t.log(s, "sub1", "tool_call", call("web_search", query="Harvey AI engineering roles"), 22, 0.4)
    t.log(s, "sub1", "tool_result", "1. Staff Software Engineer, AI Platform - harvey.ai/careers/...\n2. Senior Software Engineer, Full Stack ...", 380, 1.2)
    t.log(s, "sub1", "model_reply", "Found the Staff role, need the Senior one too.", 35, 2.0)
    t.log(s, "sub2", "tool_call", call("web_search", query="what is the salary range for software engineers at the legal AI company Harvey in 2026"), 40, 0.5)
    t.log(s, "sub2", "tool_result", "", 0, 0.9)
    t.log(s, "sub2", "tool_call", call("fetch_page", url="https://example.com/harvey-pay"), 25, 0.3)
    t.log(s, "sub2", "tool_result", "ERROR: timeout after 10s", 0, 10.0)
    t.log(s, "sub1", "model_reply", "Staff: $231K-$340K. Senior full stack: $200K-$260K.", 60, 2.4)
    t.log(s, "lead", "model_reply", "Draft brief written from sub1; pay for sub2 missing.", 210, 5.0)
    t.finish_session(s)
    print(f"wrote demo session {s} to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo.db")
