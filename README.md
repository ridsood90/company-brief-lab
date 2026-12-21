# company-brief-lab

A multi-agent research system that writes a cited one-page brief about a company: what it builds,
what its engineering team works on, which roles are open and what they ask for.
A lead agent plans, sub-agents search in parallel, and a citation check makes sure every claim
traces back to a quote in a fetched page. Local models through Ollama, no API keys.

Built step by step. Status: step 5 of 8.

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

- `agent.py`: one agent as a loop. It asks the model, runs the tools the model asks for (several in
  one reply run at the same time), adds the results to the conversation, and repeats until the model
  answers in plain text or the step limit is reached. A bad call is not run and the model is told why.
  A tool that fails temporarily is retried, any other failure comes back as text starting with `ERROR`
  so the model can adapt. Today's date is in the system prompt. Every step goes to the trace store.

- `web.py`: the real web tools. `web_search` uses the `ddgs` package, which asks several free search engines (DuckDuckGo, Brave and others) with no key. `fetch_page`
  downloads a page and keeps its main text, cut to 3,000 characters with a note when it is longer.
  Each agent has its own `WebTools`, and `fetch_page` only accepts a URL that one of that agent's
  searches returned, so a model cannot invent or guess a URL, whichever model runs. Rate limits and
  timeouts are raised as temporary errors, so the loop retries them.
- `readiness.py` and `scripts/check.py`: a check before a real run. It tests four things in order:
  the model is installed in Ollama, it answers, a web search returns results, and the first result
  can be fetched. Each line says what it found, and a failed check says how to fix it.

- `lead.py` and `scripts/brief.py`: the lead agent and its sub-agents. The lead is the same agent loop, and
  its only tool is `run_subagent(question)`. A sub-agent is another loop with the web tools, started
  with one narrow question. Several `run_subagent` calls in one reply run at the same time. The limits
  are in code: at most 5 sub-agents per company, at most 3 running at once, a round cap for each agent.
  A sub-agent must fetch a page before stating a fact and finishes with findings: fact, URL, quote.
  The lead cannot search; it writes the brief from the findings only. Companies are entered by the user
  and done one after another, each in its own session, and each brief is saved under `briefs/`.
- The viewer now has a Round column: how many times that agent has asked the model. A tool result
  belongs to the round that asked for it.

Conventions the rest of the code relies on: a `tool_call` step stores JSON with `name` and
`arguments`, and a tool that fails returns text starting with `ERROR`.

## Try the viewer before any agent exists

```bash
PYTHONPATH=src python scripts/demo_trace.py demo.db     # writes a made-up session
PYTHONPATH=src python scripts/view.py demo.db           # writes session.html, open it in a browser
```

## Watch one agent run

Before real web tools exist, `scripts/demo_agent.py` runs the loop with invented pages:

```bash
PYTHONPATH=src python scripts/demo_agent.py            # uses qwen3:8b through Ollama
PYTHONPATH=src python scripts/view.py briefs.db        # open the newest session
```

## Check that everything works, then run on the real web

```bash
pip install -r requirements.txt
PYTHONPATH=src python scripts/check.py                  # four checks, prints READY or NOT READY
PYTHONPATH=src python scripts/demo_agent.py "What does the Python Software Foundation do?" --web
```

Optional: `export BRIEF_LAB_CONTACT=you@example.com` puts a contact in the User-Agent, which some sites like.

## Write a brief

```bash
PYTHONPATH=src python scripts/brief.py                      # asks which companies
PYTHONPATH=src python scripts/brief.py "Company A" "Company B"
PYTHONPATH=src python scripts/view.py briefs.db --session <id>
```

A company takes several minutes: every model call takes seconds, and parallel sub-agents share one model.
The citations in a brief are not checked yet (step 7), so treat a fact as unverified until they are.

## How it fits together

Dashed boxes are planned.

```mermaid
flowchart TD
    you(["You: company names"]) --> entry["scripts/brief.py"]
    entry --> lead["Lead agent"]
    lead -->|"run_subagent, several at once"| sub["Sub-agents"]
    sub -->|"findings"| lead
    sub --> tools["web_search, fetch_page"]
    tools --> web[("Web")]
    lead --> llm["LLM client"]
    sub --> llm
    llm --> ollama[("Ollama")]
    lead --> brief["One-page brief"]
    lead --> db[("briefs.db")]
    sub --> db
    db --> viewer["Viewer"]
    lead <--> plan["plan.md (step 6)"]
    sub --> checker["Citation checker (step 7)"]
    checker --> plan
    db --> eval["Eval (step 8)"]
    classDef planned stroke-dasharray: 4 3
    class plan,checker,eval planned
```

## Planned

| Step | What |
|---|---|
| 6 | Memory: `plan.md`, a checklist of facts per company, checkpoints in SQLite |
| 7 | Citation checker: a claim passes only if its quote is found in the fetched page |
| 8 | Eval: one agent against lead plus sub-agents, same token budget |
| 9 | Session page served on localhost, switching between lead and sub-agents |
| 10 | README with every step in detail and the full flow diagram |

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
