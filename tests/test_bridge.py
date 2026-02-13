"""Tests for bridge and resolver."""

import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from openai_agenium import AgeniumBridge, parse_agent_uri, ResolvedAgent


def test_parse_agent_uri_valid():
    assert parse_agent_uri("agent://search") == "search"
    assert parse_agent_uri("agent://my-agent") == "my-agent"
    assert parse_agent_uri("agent://Bot123") == "bot123"


def test_parse_agent_uri_invalid():
    assert parse_agent_uri("http://search") is None
    assert parse_agent_uri("agent://") is None
    assert parse_agent_uri("agent://-bad") is None


@pytest.mark.asyncio
async def test_discover_tools_with_mock():
    bridge = AgeniumBridge()

    mock_agent = ResolvedAgent(
        name="test-agent",
        endpoint="https://test.example.com",
        host="test.example.com",
        port=443,
    )

    card_data = {
        "name": "test-agent",
        "description": "A test agent",
        "skills": [
            {
                "name": "greet",
                "description": "Greet someone",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            }
        ],
    }

    with patch.object(bridge._resolver, "resolve", new_callable=AsyncMock, return_value=mock_agent):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = card_data

        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.get = AsyncMock(return_value=mock_resp)

        with patch("httpx.AsyncClient", return_value=mock_client):
            tools = await bridge.discover_tools(["agent://test-agent"])

    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "test-agent__greet"
    assert tools[0]["function"]["description"] == "Greet someone"
