"""Turns one session from the trace store into a static HTML page, one row per step.

No server and no JavaScript: open the file in a browser. Known failure modes are flagged in red
(with a warning sign and a text label, so the colour is never the only signal).
"""

import html
import json
import time

MAX_QUERY_WORDS = 8   # a search query longer than this is flagged as verbose
SNIPPET = 160         # characters of a step shown before it is folded

KIND_LABEL = {"model_reply": "model reply", "tool_call": "tool call", "tool_result": "tool result"}


def flags(step) -> list[str]:
    """The known failure modes in one step, as short texts. Empty list = nothing wrong."""
    content = step["content"] or ""
    if step["kind"] == "tool_call":
        try:
            call = json.loads(content)
        except ValueError:
            return []  # not our JSON format, nothing to check
        args = call.get("arguments") if isinstance(call, dict) else None
        query = args.get("query") if isinstance(args, dict) else None
        if isinstance(query, str) and len(query.split()) > MAX_QUERY_WORDS:
            return [f"verbose query ({len(query.split())} words)"]
    elif step["kind"] == "tool_result":
        text = content.strip()
        if not text:
            return ["empty tool result"]
        if text.startswith("ERROR"):
            return ["tool error"]
    return []


def round_numbers(steps) -> list:
    """The round of each step: how many times that agent has asked the model so far.
    A new round starts at a model reply or tool call that follows a tool result (or comes first).
    Tool results belong to the round that asked for them, so they get None."""
    last_kind, count, out = {}, {}, []
    for s in steps:
        agent, kind = s["agent"], s["kind"]
        if kind == "tool_result":
            out.append(None)
        else:
            if last_kind.get(agent) in (None, "tool_result"):
                count[agent] = count.get(agent, 0) + 1
            out.append(count[agent])
        last_kind[agent] = kind
    return out


def flagged_steps(steps) -> list:
    return [s for s in steps if flags(s)]


def esc(value) -> str:
    return html.escape(str(value), quote=True)


CSS = """
:root{color-scheme:light;--surface-1:#fff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666;
--grid:#e7e7e7;--flag:#c62828;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;
--series-5:#ee7fac;--series-6:#008a17;--series-7:#6a4ce2;--series-8:#ec4647}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--flag:#ef6b6b;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;
--series-5:#e24d8b;--series-6:#0aac23;--series-7:#9887ef;--series-8:#eb6263}}
body{margin:0;background:var(--page);color:var(--text-primary);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1000px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 8px}
.sub{color:var(--text-secondary);margin:0 0 12px;font-size:14px}
.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin:16px 0}
.totals{display:flex;flex-wrap:wrap;gap:6px 28px;font-size:14px}.totals b{font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
table.tl{table-layout:fixed}.tl td{overflow-wrap:anywhere}.tl td.key{white-space:normal}
.tl summary{overflow-wrap:anywhere}.card{overflow-x:auto}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}td.num,th.num{text-align:right;white-space:nowrap}
.key{white-space:nowrap}.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
tr.flagged td:first-child{box-shadow:inset 3px 0 0 var(--flag)}
.flag{color:var(--flag);font-weight:600;margin-top:4px}
details summary{cursor:pointer}
pre{white-space:pre-wrap;word-break:break-word;margin:8px 0 0;font:12px/1.5 ui-monospace,Menlo,monospace}
.note{color:var(--text-secondary);font-size:14px;margin:6px 0 0}
"""


def _order(steps) -> list[str]:
    """Lead first, then the other agents by name, so an agent keeps its colour in every row."""
    names = {s["agent"] for s in steps}
    return sorted(names, key=lambda n: (n != "lead", n))


def _content_cell(text: str) -> str:
    text = text or ""
    if len(text) <= SNIPPET and "\n" not in text:
        return esc(text)
    return f"<details><summary>{esc(text[:SNIPPET].replace(chr(10), ' '))}…</summary><pre>{esc(text)}</pre></details>"


def _row(step, colour, round_no) -> str:
    found = flags(step)
    warn = "".join(f'<div class="flag">⚠ {esc(f)}</div>' for f in found)
    return (
        f'<tr class="{"flagged" if found else ""}"><td class="num">{step["step_no"]}</td>'
        f'<td class="key"><i style="background:{colour[step["agent"]]}"></i>{esc(step["agent"])}</td>'
        f'<td class="num">{"" if round_no is None else round_no}</td>'
        f'<td>{esc(KIND_LABEL.get(step["kind"], step["kind"]))}</td>'
        f'<td>{_content_cell(step["content"])}{warn}</td>'
        f'<td class="num">{step["tokens"]:,}</td><td class="num">{step["seconds"]:.1f}</td></tr>'
    )


def build_html(trace, session_id: int) -> str:
    session = trace.get_session(session_id)
    if session is None:
        raise ValueError(f"no session {session_id}")
    steps = trace.steps(session_id)
    summary = trace.summary(session_id)
    colour = {a: f"var(--series-{i % 8 + 1})" for i, a in enumerate(_order(steps))}
    started = time.strftime("%Y-%m-%d %H:%M", time.localtime(session["started_at"]))

    agent_rows = "".join(
        f'<tr><td class="key"><i style="background:{colour[a]}"></i>{esc(a)}</td>'
        f'<td class="num">{v["steps"]}</td><td class="num">{v["tool_calls"]}</td><td class="num">{v["tokens"]:,}</td></tr>'
        for a, v in sorted(summary["agents"].items(), key=lambda kv: (kv[0] != "lead", kv[0]))
    )
    timeline = "".join(_row(s, colour, r) for s, r in zip(steps, round_numbers(steps))) \
        or '<tr><td colspan="7">No steps recorded yet.</td></tr>'
    n_flagged = len(flagged_steps(steps))
    timing = f'<span><b>{summary["seconds"]}</b> seconds of agent time (agents overlap)</span>'
    if summary["elapsed"] is not None:
        timing = f'<span><b>{summary["elapsed"]}</b> seconds elapsed</span>' + timing

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Session {session_id}</title><style>{CSS}</style></head><body><main>
<h1>Session {session_id}: {esc(session["task"])}</h1>
<p class="sub">Lead model {esc(session["lead_model"])}, sub-agent model {esc(session["sub_model"])}.
Status: {esc(session["status"])}. Started {esc(started)}.</p>
<div class="card"><div class="totals"><span><b>{summary["steps"]}</b> steps</span>
<span><b>{summary["tool_calls"]}</b> tool calls</span><span><b>{summary["tokens"]:,}</b> tokens</span>
{timing}<span><b>{n_flagged}</b> flagged steps</span></div></div>
<div class="card"><h2>Agents</h2><table><thead><tr><th>Agent</th><th class="num">Steps</th>
<th class="num">Tool calls</th><th class="num">Tokens</th></tr></thead><tbody>{agent_rows}</tbody></table></div>
<div class="card"><h2>Timeline</h2><table class="tl"><colgroup><col style="width:44px"><col style="width:112px">
<col style="width:60px"><col style="width:84px"><col><col style="width:80px"><col style="width:64px"></colgroup><thead><tr><th class="num">#</th><th>Agent</th><th class="num">Round</th><th>Kind</th>
<th>Content</th><th class="num">Tokens</th><th class="num">Sec</th></tr></thead><tbody>{timeline}</tbody></table>
<p class="note">Flags: a search query longer than {MAX_QUERY_WORDS} words, an empty tool result, or a tool result that starts with ERROR.
A round is one call to the model; its tool results are listed under it. Click a long step to open it.</p></div>
</main></body></html>
"""
