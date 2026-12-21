"""The real web tools: search with ddgs (free meta search, no key) and fetch a page as plain text.

One WebTools object belongs to one agent. It remembers which URLs the agent's searches returned,
and fetch_page refuses any other URL. That rule is in code, so it holds for every model.
"""

import asyncio
import os
from urllib.parse import urldefrag

import httpx
import trafilatura

from company_brief_lab.agent import TransientToolError

MAX_RESULTS = 5
MAX_CHARS = 3000        # characters of a page given to the model; passage selection comes later
SNIPPET_CHARS = 150
MAX_DOWNLOAD = 2_000_000
USER_AGENT = "company-brief-lab/0.1 (personal research project; {contact})"


def ddgs_search(query: str, n: int = MAX_RESULTS) -> list[dict]:
    """Search DuckDuckGo. Returns [{"title", "url", "snippet"}]. Slow and blocking: run it in a thread."""
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
    try:
        rows = DDGS().text(query, max_results=n)
    except (RatelimitException, TimeoutException) as e:
        raise TransientToolError(f"search is rate limited or timed out ({type(e).__name__})") from e
    except DDGSException as e:
        if "no results" in str(e).lower():     # "nothing found" is an answer, not a failure
            return []
        raise
    return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in rows]


def _normal(url: str) -> str:
    return urldefrag(url.strip())[0].rstrip("/")


class WebTools:
    def __init__(self, search_fn=ddgs_search, client: httpx.AsyncClient | None = None, timeout_s: float = 20.0):
        self.search_fn = search_fn
        contact = os.environ.get("BRIEF_LAB_CONTACT", "no contact set")
        self.client = client or httpx.AsyncClient(
            timeout=timeout_s, follow_redirects=True, headers={"User-Agent": USER_AGENT.format(contact=contact)})
        self.seen: set[str] = set()

    @property
    def tools(self) -> dict:
        return {"web_search": self.web_search, "fetch_page": self.fetch_page}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.aclose()

    async def aclose(self):
        await self.client.aclose()

    async def web_search(self, query: str) -> str:
        rows = await asyncio.to_thread(self.search_fn, query, MAX_RESULTS)
        # Some engines return relative redirect links. They cannot be fetched, so they are not results.
        rows = [r for r in rows if r.get("url", "").startswith(("http://", "https://"))][:MAX_RESULTS]
        if not rows:
            return "No results."
        for r in rows:
            self.seen.add(_normal(r["url"]))
        return "\n".join(
            f"{i}. {r['title']} - {r['url']}\n   {' '.join(r.get('snippet', '').split())[:SNIPPET_CHARS]}"
            for i, r in enumerate(rows, 1))

    async def fetch_page(self, url: str) -> str:
        if _normal(url) not in self.seen:
            raise ValueError("that URL was not in a search result. Run web_search and copy a URL from its results")
        try:
            response = await self.client.get(url)
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            raise TransientToolError(f"could not reach the page ({type(e).__name__})") from e
        if response.status_code in (429, 502, 503, 504):
            raise TransientToolError(f"the site answered HTTP {response.status_code}")
        if response.status_code >= 400:
            raise ValueError(f"the site answered HTTP {response.status_code}")
        kind = response.headers.get("content-type", "")
        if "html" not in kind and "text" not in kind:
            raise ValueError(f"not a web page (content type {kind or 'unknown'})")
        text = trafilatura.extract(response.text[:MAX_DOWNLOAD]) or ""
        if not text.strip():
            raise ValueError("the page has no readable text")
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS] + f"\n[page cut after {MAX_CHARS} characters]"
        return text
