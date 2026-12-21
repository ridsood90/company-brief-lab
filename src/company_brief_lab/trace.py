"""Records every step of every agent run, so a run can be replayed and measured later.

One session = one run of the whole system for one task.
One step = one thing that happened: the model replied, asked for a tool, or a tool returned.
"""

import sqlite3
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    task TEXT NOT NULL,
    lead_model TEXT NOT NULL,
    sub_model TEXT NOT NULL,
    started_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS steps (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL,
    step_no INTEGER NOT NULL,
    agent TEXT NOT NULL,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    tokens INTEGER NOT NULL DEFAULT 0,
    seconds REAL NOT NULL DEFAULT 0,
    UNIQUE (session_id, step_no)
);
"""

KINDS = ("model_reply", "tool_call", "tool_result")


class Trace:
    def __init__(self, path: str = "briefs.db"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        # A database made before finished_at existed gets the column added, its old sessions stay as they were.
        if "finished_at" not in {r["name"] for r in self.db.execute("PRAGMA table_info(sessions)")}:
            self.db.execute("ALTER TABLE sessions ADD COLUMN finished_at REAL")
            self.db.commit()

    def start_session(self, task: str, lead_model: str, sub_model: str) -> int:
        cur = self.db.execute(
            "INSERT INTO sessions (task, lead_model, sub_model, started_at) VALUES (?, ?, ?, ?)",
            (task, lead_model, sub_model, time.time()),
        )
        self.db.commit()
        return cur.lastrowid

    def finish_session(self, session_id: int, status: str = "done") -> None:
        self.db.execute("UPDATE sessions SET status = ?, finished_at = ? WHERE id = ?", (status, time.time(), session_id))
        self.db.commit()

    def log(self, session_id: int, agent: str, kind: str, content: str,
            tokens: int = 0, seconds: float = 0.0) -> int:
        """Write one step and return its number inside the session (1, 2, 3, ...)."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        # The number is picked inside the INSERT itself, so two agents logging at the
        # same moment can never get the same step number.
        cur = self.db.execute(
            "INSERT INTO steps (session_id, step_no, agent, kind, content, tokens, seconds) "
            "VALUES (?, (SELECT COALESCE(MAX(step_no), 0) + 1 FROM steps WHERE session_id = ?), ?, ?, ?, ?, ?)",
            (session_id, session_id, agent, kind, content, tokens, seconds),
        )
        self.db.commit()
        return self.db.execute("SELECT step_no FROM steps WHERE id = ?", (cur.lastrowid,)).fetchone()[0]

    def get_session(self, session_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()

    def latest_session_id(self) -> int | None:
        return self.db.execute("SELECT MAX(id) FROM sessions").fetchone()[0]

    def steps(self, session_id: int) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM steps WHERE session_id = ? ORDER BY step_no", (session_id,)
        ).fetchall()

    def summary(self, session_id: int) -> dict:
        """The numbers we compare runs by: tokens and tool calls (the article's two factors).
        seconds adds up every step, so agents that overlap are counted twice. elapsed is the real
        time from start to finish (None while the session runs, or for a session from an older database)."""
        rows = self.steps(session_id)
        session = self.get_session(session_id)
        elapsed = None
        if session is not None and session["finished_at"] is not None:
            elapsed = round(session["finished_at"] - session["started_at"], 1)
        agents: dict[str, dict] = {}
        for r in rows:
            a = agents.setdefault(r["agent"], {"steps": 0, "tool_calls": 0, "tokens": 0})
            a["steps"] += 1
            a["tool_calls"] += r["kind"] == "tool_call"
            a["tokens"] += r["tokens"]
        return {
            "steps": len(rows),
            "tool_calls": sum(a["tool_calls"] for a in agents.values()),
            "tokens": sum(a["tokens"] for a in agents.values()),
            "seconds": round(sum(r["seconds"] for r in rows), 2),
            "elapsed": elapsed,
            "agents": agents,
        }
