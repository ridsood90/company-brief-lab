"""The tools the agents can call: their definitions (what the model sees) and a checker for calls.

Descriptions follow the "Writing tools for agents" advice: say what the tool returns, when to use
it, and show what a good argument looks like, so the model does not have to guess.
"""

WEB_SEARCH = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web and return up to 5 results, each with a title, a URL and a short snippet. "
            "Use it to find pages about a company, a product, a job role or a fact. "
            "Write a short keyword query of 2 to 6 words, such as 'Harvey AI engineering roles', "
            "not a full sentence. To cover several topics, run several searches with different keywords."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords to search for, at most 8 words."},
            },
            "required": ["query"],
        },
    },
}

FETCH_PAGE = {
    "type": "function",
    "function": {
        "name": "fetch_page",
        "description": (
            "Fetch one web page and return its main text. Use it to read a page that web_search "
            "found. The url must be copied exactly from a web_search result. Never guess or invent a URL."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL copied from a web_search result."},
            },
            "required": ["url"],
        },
    },
}

TOOL_DEFS = [WEB_SEARCH, FETCH_PAGE]
_SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOL_DEFS}


def validate_call(name: str, arguments: dict) -> list[str]:
    """Problems with one tool call, as short texts. Empty list = the call is well formed."""
    schema = _SCHEMAS.get(name)
    if schema is None:
        return [f"unknown tool {name!r}"]
    props = schema["properties"]
    problems = [f"missing argument {key!r}" for key in schema.get("required", []) if key not in arguments]
    for key, value in arguments.items():
        if key not in props:
            problems.append(f"unexpected argument {key!r}")
        elif props[key]["type"] == "string":
            if not isinstance(value, str):
                problems.append(f"argument {key!r} must be a string")
            elif not value.strip():
                problems.append(f"argument {key!r} is empty")
    return problems
