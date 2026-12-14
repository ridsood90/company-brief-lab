# company-brief-lab

A multi-agent research system that writes a cited one-page brief about a company: what it builds,
what its engineering team works on, which roles are open and what they ask for.
A lead agent plans, sub-agents search in parallel, and a citation check makes sure every claim
traces back to a quote in a fetched page. Local models through Ollama, no API keys.

Built step by step. Status: step 1 of 8.

## Built so far

- `trace.py`: records every step of every run (the model replied, asked for a tool, or a tool
  returned) in SQLite, so a run can be replayed and compared by tokens and tool calls.

## Run the tests

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```
