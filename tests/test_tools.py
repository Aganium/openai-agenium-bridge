"""Tests for tool conversion logic."""

from openai_agenium import AgentCard, AgentSkill, agent_card_to_tools, ToolIndex


def test_skill_to_tool_basic():
    card = AgentCard(
        name="search",
        description="Search agent",
        skills=[
            AgentSkill(
                name="web_search",
                description="Search the web",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ],
    )
    tools = agent_card_to_tools(card, "agent://search.agenium")
    assert len(tools) == 1
    t = tools[0]
    assert t["type"] == "function"
    assert t["function"]["name"] == "search__web_search"
    assert t["function"]["parameters"]["properties"]["query"]["type"] == "string"


def test_card_without_skills_creates_send_message():
    card = AgentCard(name="echo", description="Echo agent")
    tools = agent_card_to_tools(card, "agent://echo")
    assert len(tools) == 1
    assert "send_message" in tools[0]["function"]["name"]


def test_tool_index_roundtrip():
    card = AgentCard(
        name="weather",
        skills=[AgentSkill(name="forecast", description="Get forecast")],
    )
    tools = agent_card_to_tools(card, "agent://weather")
    idx = ToolIndex()
    idx.register("agent://weather", "https://w.example.com", card, tools)

    result = idx.lookup("weather__forecast")
    assert result is not None
    uri, skill, endpoint = result
    assert uri == "agent://weather"
    assert skill == "forecast"
    assert endpoint == "https://w.example.com"


def test_tool_index_missing():
    idx = ToolIndex()
    assert idx.lookup("nonexistent") is None
