"""A fake Ollama client for tests: answers from a function instead of a model."""


def reply(text="", calls=None, prompt=10, gen=5):
    """Build a response shaped like Ollama's."""
    message = {"content": text}
    if calls:
        message["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
    return {"message": message, "prompt_eval_count": prompt, "eval_count": gen}


class FakeClient:
    def __init__(self, respond):
        self.respond = respond   # respond(messages, kwargs) -> response dict, or raises
        self.requests = []

    async def chat(self, model, messages, **kwargs):
        self.requests.append({"model": model, "messages": messages, **kwargs})
        return self.respond(messages, kwargs)


def perfect_model(messages, kwargs):
    """What an ideal model would do for each of the eight cases."""
    last = messages[-1]
    text = last["content"]
    if last["role"] == "user":
        if "Compare" in text:
            return reply(calls=[("web_search", {"query": "Harvey AI engineering roles"}),
                                ("web_search", {"query": "Instinct engineering roles"})])
        if "Read the Harvey careers page" in text:
            return reply(calls=[("web_search", {"query": "Harvey careers"})])
        if "single word OK" in text:
            return reply("OK")
        if "pays its senior backend" in text:
            return reply(calls=[("web_search", {"query": "Harvey senior backend engineer pay"})])
        return reply(calls=[("web_search", {"query": "Harvey AI engineering roles"})])
    # the last message is a tool result
    if text.startswith("ERROR"):
        return reply(calls=[("web_search", {"query": "Harvey engineering jobs"})])
    if "231,000" in text:
        return reply("The range is $231,000 - $340,000.")
    first_url = text.split(" - ")[1].split("\n")[0]
    return reply(calls=[("fetch_page", {"url": first_url})])
