import asyncio

import httpx
from fakes import FakeClient, reply

from company_brief_lab.llm import LLM
from company_brief_lab.readiness import check_ready, format_checks
from company_brief_lab.web import WebTools

PAGE = "<html><body><article>" + "".join(f"<p>Python is a programming language, and fact number {i} about it is documented. </p>" for i in range(12)) + "</article></body></html>"


class FakeOllama(FakeClient):
    def __init__(self, installed, respond=lambda m, k: reply("OK")):
        super().__init__(respond)
        self.installed = installed

    async def list(self):
        return {"models": [{"model": name} for name in self.installed]}


def web(search=None, status=200):
    handler = lambda r: httpx.Response(status, text=PAGE, headers={"content-type": "text/html"})
    return WebTools(search_fn=search or (lambda q, n: [{"title": "Python", "url": "https://python.example/", "snippet": "s"}]),
                    client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def run(client, w, model="qwen3:8b"):
    return asyncio.run(check_ready(client, LLM(client), model, w))


def test_everything_works():
    results = run(FakeOllama(["qwen3:8b"]), web())
    assert [c.name for c in results] == ["ollama", "model answers", "web search", "fetch page"]
    assert all(c.ok for c in results)
    text = format_checks(results)
    assert text.splitlines()[-1] == "READY" and "1 results. First: 1. Python" in text and "Starts: 'Python is a" in text


def test_missing_model_names_the_fix_and_skips_the_model_check():
    results = run(FakeOllama(["llama3.1:8b"]), web())
    assert not results[0].ok and "ollama pull qwen3:8b" in results[0].detail and "llama3.1:8b" in results[0].detail
    assert results[1].detail.startswith("skipped")
    assert results[2].ok and results[3].ok          # the web checks do not depend on the model
    assert "NOT READY" in format_checks(results)


def test_latest_tag_counts_as_installed():
    assert run(FakeOllama(["qwen3:8b:latest"]), web())[0].ok


def test_model_error_is_reported_not_raised():
    def boom(m, k):
        raise RuntimeError("model crashed")
    results = run(FakeOllama(["qwen3:8b"], boom), web())
    assert not results[1].ok and "model crashed" in results[1].detail


def test_search_failure_skips_the_fetch():
    results = run(FakeOllama(["qwen3:8b"]), web(search=lambda q, n: []))
    assert not results[2].ok and results[3].detail == "skipped, search failed"


def test_fetch_failure_is_reported():
    results = run(FakeOllama(["qwen3:8b"]), web(status=404))
    assert results[2].ok and not results[3].ok and "404" in results[3].detail
