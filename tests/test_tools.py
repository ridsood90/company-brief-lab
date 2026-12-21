from company_brief_lab.tools import TOOL_DEFS, validate_call


def test_good_calls_have_no_problems():
    assert validate_call("web_search", {"query": "Harvey roles"}) == []
    assert validate_call("fetch_page", {"url": "https://example.com"}) == []


def test_bad_calls_are_described():
    assert validate_call("web_search", {}) == ["missing argument 'query'"]
    assert validate_call("web_search", {"query": "a", "limit": 5}) == ["unexpected argument 'limit'"]
    assert validate_call("web_search", {"query": 5}) == ["argument 'query' must be a string"]
    assert validate_call("web_search", {"query": "  "}) == ["argument 'query' is empty"]
    assert validate_call("browse", {"query": "a"}) == ["unknown tool 'browse'"]


def test_every_tool_has_a_description_and_required_arguments_that_exist():
    for tool in TOOL_DEFS:
        fn = tool["function"]
        assert len(fn["description"]) > 40
        assert set(fn["parameters"]["required"]) <= set(fn["parameters"]["properties"])


def test_validate_call_checks_against_the_tools_the_agent_was_given():
    from company_brief_lab.tools import LEAD_TOOL_DEFS
    assert validate_call("run_subagent", {"question": "q"}, LEAD_TOOL_DEFS) == []
    assert validate_call("web_search", {"query": "q"}, LEAD_TOOL_DEFS) == ["unknown tool 'web_search'"]
    assert validate_call("run_subagent", {"question": "q"}) == ["unknown tool 'run_subagent'"]   # default = sub-agent tools
