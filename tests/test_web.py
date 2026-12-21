import asyncio
import sys
import types

import httpx
import pytest

from company_brief_lab.agent import TransientToolError, call_tool
from company_brief_lab.web import MAX_CHARS, WebTools, ddgs_search

PAGE = "<html><body><nav>menu</nav><article><h1>Careers</h1>" + "<p>We build robots and the software that runs them. </p>" * 10 + "</article></body></html>"


def rows(*urls):
    return lambda query, n: [{"title": f"Page {i}", "url": u, "snippet": f"about   {query}"} for i, u in enumerate(urls, 1)]


def web(handler, search=None):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)
    return WebTools(search_fn=search or rows("https://acme.example/jobs", "https://acme.example/about/"), client=client)


def run(coro):
    return asyncio.run(coro)


def ok(request):
    return httpx.Response(200, text=PAGE, headers={"content-type": "text/html"})


def test_search_formats_results_like_the_canned_tools():
    out = run(web(ok).web_search("acme jobs"))
    assert out.splitlines()[0] == "1. Page 1 - https://acme.example/jobs"
    assert out.splitlines()[1] == "   about acme jobs"      # white space squeezed


def test_search_with_no_results_says_so():
    assert run(web(ok, search=lambda q, n: []).web_search("zzz")) == "No results."


def test_fetch_refuses_a_url_that_was_not_in_a_search_result():
    w = web(ok)
    with pytest.raises(ValueError, match="not in a search result"):
        run(w.fetch_page("https://acme.example/jobs"))
    assert run(call_tool(w.tools, "fetch_page", {"url": "https://evil.example"})).startswith("ERROR")


def test_fetch_accepts_a_seen_url_even_with_a_trailing_slash_or_fragment():
    async def go():
        w = web(ok)
        await w.web_search("acme")
        return await w.fetch_page("https://acme.example/about#team"), await w.fetch_page("https://acme.example/jobs/")
    a, b = run(go())
    assert "robots" in a and "robots" in b


def test_each_agent_has_its_own_seen_urls():
    async def go():
        one, two = web(ok), web(ok)
        await one.web_search("acme")
        return await call_tool(two.tools, "fetch_page", {"url": "https://acme.example/jobs"})
    assert run(go()).startswith("ERROR")


def test_fetch_extracts_the_text_and_drops_the_menu():
    async def go():
        w = web(ok)
        await w.web_search("acme")
        return await w.fetch_page("https://acme.example/jobs")
    text = run(go())
    assert "Careers" in text and "menu" not in text and "<p>" not in text


def test_long_pages_are_cut_with_a_note():
    big = "<html><body><article>" + "<p>" + "word " * 2000 + "</p></article></body></html>"
    async def go():
        w = web(lambda r: httpx.Response(200, text=big, headers={"content-type": "text/html"}))
        await w.web_search("acme")
        return await w.fetch_page("https://acme.example/jobs")
    text = run(go())
    assert text.endswith(f"[page cut after {MAX_CHARS} characters]") and len(text) < MAX_CHARS + 60


@pytest.mark.parametrize("response, error", [
    (httpx.Response(404, text="no"), ValueError),
    (httpx.Response(503, text="busy"), TransientToolError),
    (httpx.Response(429, text="slow down"), TransientToolError),
    (httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}), ValueError),
    (httpx.Response(200, text="<html><body></body></html>", headers={"content-type": "text/html"}), ValueError),
])
def test_fetch_failures_are_classified(response, error):
    async def go():
        w = web(lambda r: response)
        await w.web_search("acme")
        await w.fetch_page("https://acme.example/jobs")
    with pytest.raises(error):
        run(go())


def test_timeout_is_transient():
    def slow(request):
        raise httpx.ReadTimeout("slow")
    async def go():
        w = web(slow)
        await w.web_search("acme")
        await w.fetch_page("https://acme.example/jobs")
    with pytest.raises(TransientToolError):
        run(go())


def test_ddgs_rate_limit_becomes_a_transient_error(monkeypatch):
    class Rate(Exception): pass
    class Timeout(Exception): pass

    class FakeDDGS:
        def text(self, query, max_results):
            raise Rate("202")

    pkg = types.ModuleType("ddgs"); pkg.DDGS = FakeDDGS
    exc = types.ModuleType("ddgs.exceptions"); exc.RatelimitException = Rate; exc.TimeoutException = Timeout; exc.DDGSException = RuntimeError
    monkeypatch.setitem(sys.modules, "ddgs", pkg)
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", exc)
    with pytest.raises(TransientToolError):
        ddgs_search("acme")


def test_ddgs_results_are_renamed(monkeypatch):
    class FakeDDGS:
        def text(self, query, max_results):
            return [{"title": "T", "href": "https://x.example", "body": "B"}]

    pkg = types.ModuleType("ddgs"); pkg.DDGS = FakeDDGS
    exc = types.ModuleType("ddgs.exceptions"); exc.RatelimitException = KeyError; exc.TimeoutException = IndexError; exc.DDGSException = RuntimeError
    monkeypatch.setitem(sys.modules, "ddgs", pkg)
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", exc)
    assert ddgs_search("acme") == [{"title": "T", "url": "https://x.example", "snippet": "B"}]


def _fake_ddgs(monkeypatch, text_fn):
    class FakeDDGS:
        def text(self, query, max_results):
            return text_fn()
    pkg = types.ModuleType("ddgs"); pkg.DDGS = FakeDDGS
    exc = types.ModuleType("ddgs.exceptions")
    exc.RatelimitException = KeyError; exc.TimeoutException = IndexError; exc.DDGSException = RuntimeError
    monkeypatch.setitem(sys.modules, "ddgs", pkg)
    monkeypatch.setitem(sys.modules, "ddgs.exceptions", exc)


def test_ddgs_no_results_is_an_empty_list_not_an_error(monkeypatch):
    def nothing():
        raise RuntimeError("No results found.")
    _fake_ddgs(monkeypatch, nothing)
    assert ddgs_search("acme") == []


def test_other_ddgs_errors_still_raise(monkeypatch):
    def broken():
        raise RuntimeError("engine exploded")
    _fake_ddgs(monkeypatch, broken)
    with pytest.raises(RuntimeError):
        ddgs_search("acme")


def test_relative_links_are_not_results():
    def fake(query, n):
        return [{"title": "Redirect", "url": "/go/v1/abc", "snippet": "x"},
                {"title": "Real", "url": "https://real.example/page", "snippet": "y"}]
    async def go():
        w = WebTools(search_fn=fake, client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
        out = await w.web_search("acme")
        return w, out
    w, out = run(go())
    assert "/go/v1/abc" not in out and "https://real.example/page" in out
    assert w.seen == {"https://real.example/page"}
