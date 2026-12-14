"""Write one session of the trace store as a page you can read step by step.

    PYTHONPATH=src python scripts/view.py briefs.db                 # latest session
    PYTHONPATH=src python scripts/view.py briefs.db --session 3 --out session.html
"""

import argparse
import pathlib
import sys

from company_brief_lab.trace import Trace
from company_brief_lab.viewer import build_html, flagged_steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", help="the trace database, e.g. briefs.db")
    ap.add_argument("--session", type=int, help="session id (default: the latest)")
    ap.add_argument("--out", default="session.html")
    args = ap.parse_args()

    if not pathlib.Path(args.db).exists():  # Trace() would silently create an empty database
        print(f"No such file: {args.db}", file=sys.stderr)
        return 1
    trace = Trace(args.db)
    session_id = args.session or trace.latest_session_id()
    if session_id is None or trace.get_session(session_id) is None:
        print("No such session in that database.", file=sys.stderr)
        return 1

    page = build_html(trace, session_id)  # build first, so a failure leaves no empty file
    pathlib.Path(args.out).write_text(page, encoding="utf-8")
    steps = trace.steps(session_id)
    print(f"wrote {args.out}: session {session_id}, {len(steps)} steps, {len(flagged_steps(steps))} flagged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
