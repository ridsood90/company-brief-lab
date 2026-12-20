"""One place that calls the model, with or without tools, and counts tokens."""

import asyncio
from dataclasses import dataclass, field


@dataclass
class Reply:
    text: str
    tool_calls: list = field(default_factory=list)  # [{"name": "web_search", "arguments": {...}}]
    tokens: int = 0                                  # prompt tokens + generated tokens


class LLM:
    def __init__(self, client, timeout_s: float = 120.0, num_ctx: int = 8192):
        self.client = client
        self.timeout_s = timeout_s
        # Set num_ctx explicitly: Ollama's default can silently cut a long prompt.
        self.num_ctx = num_ctx

    async def chat(self, model: str, messages: list, tools: list | None = None, think: bool | None = False) -> Reply:
        try:
            response = await self._call(model, messages, tools, think)
        except Exception as e:
            # Some models have no thinking switch and reject the think argument. Try again without it.
            if think is False and "think" in str(e).lower():
                response = await self._call(model, messages, tools, None)
            else:
                raise
        message = response["message"]
        calls = [
            {"name": c["function"]["name"], "arguments": dict(c["function"]["arguments"] or {})}
            for c in (message.get("tool_calls") or [])
        ]
        tokens = (response.get("prompt_eval_count") or 0) + (response.get("eval_count") or 0)
        return Reply(message.get("content") or "", calls, tokens)

    async def _call(self, model, messages, tools, think):
        extra = {}
        if tools:
            extra["tools"] = tools
        if think is not None:
            extra["think"] = think
        return await asyncio.wait_for(
            self.client.chat(model=model, messages=messages,
                             options={"temperature": 0, "num_ctx": self.num_ctx}, **extra),
            self.timeout_s,
        )
