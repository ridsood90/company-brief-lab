"""A quick check before a run: is the model there, does it answer, does the web work?

Each check says what it found, so a failure names its cause. A check that depends on an earlier
one is skipped when that one failed.
"""

import re
import time
from dataclasses import dataclass

TEST_QUERY = "python programming language"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    seconds: float = 0.0


def _model_names(listing) -> set[str]:
    names = set()
    for m in listing["models"]:
        names.add(str(m["model"]))
    return names


async def check_ready(ollama_client, llm, model: str, web) -> list[Check]:
    """Run the four checks in order. Never raises: a problem becomes a failed Check."""
    results: list[Check] = []

    async def step(name, fn):
        start = time.perf_counter()
        try:
            ok, detail = await fn()
        except Exception as e:
            ok, detail = False, f"{type(e).__name__}: {e}"
        results.append(Check(name, ok, detail, time.perf_counter() - start))
        return ok, detail

    def skipped(name, why):
        results.append(Check(name, False, f"skipped, {why}"))

    async def ollama_check():
        names = _model_names(await ollama_client.list())
        if model in names or f"{model}:latest" in names:
            return True, f"{model} is installed"
        return False, f"{model} is not installed. Run: ollama pull {model}. Installed: {', '.join(sorted(names)) or 'none'}"

    async def model_check():
        reply = await llm.chat(model, [{"role": "user", "content": "Reply with the single word OK."}])
        return bool(reply.text.strip()), f"answered {reply.text.strip()[:40]!r} ({reply.tokens} tokens)"

    first_url = {}

    async def search_check():
        out = await web.tools["web_search"](TEST_QUERY)
        match = re.search(r"https?://\S+", out)
        if not match:
            return False, f"no results for {TEST_QUERY!r}: {out[:80]}"
        first_url["url"] = match.group(0)
        title = out.splitlines()[0]
        return True, f"{len(re.findall(r'^\d+\. ', out, re.M))} results. First: {title[:70]}"

    async def fetch_check():
        text = await web.tools["fetch_page"](first_url["url"])
        return len(text) > 200, f"{len(text)} characters. Starts: {' '.join(text.split())[:60]!r}"

    ok, _ = await step("ollama", ollama_check)
    if ok:
        await step("model answers", model_check)
    else:
        skipped("model answers", "Ollama check failed")
    ok, _ = await step("web search", search_check)
    if ok:
        await step("fetch page", fetch_check)
    else:
        skipped("fetch page", "search failed")
    return results


def format_checks(results: list[Check]) -> str:
    lines = [f"{'ok  ' if c.ok else 'FAIL'}  {c.name:<14} {c.detail}" + (f"  [{c.seconds:.1f}s]" if c.seconds else "")
             for c in results]
    lines.append("")
    lines.append("READY" if all(c.ok for c in results) else "NOT READY: fix the FAIL lines above")
    return "\n".join(lines)
