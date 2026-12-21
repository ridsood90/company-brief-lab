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

RUN_SUBAGENT = {
    "type": "function",
    "function": {
        "name": "run_subagent",
        "description": (
            "Start a research sub-agent on one question and wait for its findings. The sub-agent can search "
            "the web and read pages, and knows nothing except the question, so name the company and say "
            "exactly what to find. Several calls in one reply run at the same time, so start all your "
            "sub-agents in the same reply. Returns findings, each with a source URL and a quote."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string",
                             "description": "A specific question that names the company, for example "
                                            "'Which engineering roles is Acme Robotics hiring for, and what do they require?'"},
            },
            "required": ["question"],
        },
    },
}

TOOL_DEFS = [WEB_SEARCH, FETCH_PAGE]       # what a sub-agent can use
LEAD_TOOL_DEFS = [RUN_SUBAGENT]            # what the lead can use: it does not search itself


def _schemas(defs):
    return {t["function"]["name"]: t["function"]["parameters"] for t in defs}


_SCHEMAS = _schemas(TOOL_DEFS)


def validate_call(name: str, arguments: dict, defs: list | None = None) -> list[str]:
    """Problems with one tool call, as short texts. Empty list = the call is well formed.
    defs is the list of tool definitions the agent was given (default: the sub-agent tools)."""
    schema = (_schemas(defs) if defs else _SCHEMAS).get(name)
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
