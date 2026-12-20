# company-brief-lab

A multi-agent research system that writes a cited one-page brief about a company: what it builds,
what its engineering team works on, which roles are open and what they ask for.
A lead agent plans, sub-agents search in parallel, and a citation check makes sure every claim
traces back to a quote in a fetched page. Local models through Ollama, no API keys.

Built step by step. Status: step 3 of 8.

## Built so far

- `trace.py`: records every step of every run (the model replied, asked for a tool, or a tool
  returned) in SQLite, so a run can be replayed and compared by tokens and tool calls.

- `viewer.py` and `scripts/view.py`: turn one session into a static HTML page, one row per step,
  with a colour per agent. Known failure modes are flagged in red: a search query longer than
  8 words, an empty tool result, or a tool result that starts with `ERROR`.

- `tools.py`: the two tools the agents will use (`web_search`, `fetch_page`), written the way the
  "Writing tools for agents" article advises, plus `validate_call` to check a call is well formed.
- `llm.py`: one place that calls Ollama, with or without tools, and counts tokens.
- `toolcheck.py` and `scripts/tool_test.py`: a test of which local model can call tools reliably.
  8 cases, each a prepared conversation and a plain-code check: searches with a short query, reads
  the exact URL it was given, stops when it has the answer, adapts after an error, makes two searches
  in one reply, does not invent a URL, does not call a tool when none is needed.

Conventions the rest of the code relies on: a `tool_call` step stores JSON with `name` and
`arguments`, and a tool that fails returns text starting with `ERROR`.

## Try the viewer before any agent exists

```bash
PYTHONPATH=src python scripts/demo_trace.py demo.db     # writes a made-up session
PYTHONPATH=src python scripts/view.py demo.db           # writes session.html, open it in a browser
```

## Ideas not built yet

- A tool-testing agent: it tries a tool many times, then rewrites the tool description to avoid the
  mistakes it found. The trace store would show the errors and steps before and after.

## Which model can call tools?

```bash
ollama pull qwen3:4b-instruct          # if you do not have it yet
PYTHONPATH=src python scripts/tool_test.py
```

Prints a table of models against cases, then the reason for each failure. Every run is also written to
the trace store, so you can open one in the viewer: `PYTHONPATH=src python scripts/view.py briefs.db --session <id>`.
Add `--models a b c` to test other models, `--think` to turn thinking on.

## Run the tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```
