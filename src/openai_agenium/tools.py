"""Convert agent cards to OpenAI function-calling tool definitions."""

from __future__ import annotations

import re
from typing import Any

from .types import AgentCard, AgentSkill


def _safe_function_name(agent_name: str, skill_name: str) -> str:
    """Create a valid OpenAI function name from agent + skill names."""
    raw = f"{agent_name}__{skill_name}"
    # OpenAI allows ^[a-zA-Z0-9_-]{1,64}$
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    return cleaned[:64]


def skill_to_tool(agent_name: str, agent_uri: str, skill: AgentSkill) -> dict[str, Any]:
    """Convert a single :class:`AgentSkill` to an OpenAI tool dict."""
    params = skill.parameters or {
        "type": "object",
        "properties": {},
    }
    # Ensure it looks like a JSON Schema object
    if "type" not in params:
        params = {"type": "object", "properties": params}

    description = skill.description or f"Invoke {skill.name} on {agent_uri}"

    return {
        "type": "function",
        "function": {
            "name": _safe_function_name(agent_name, skill.name),
            "description": description,
            "parameters": params,
        },
    }


def agent_card_to_tools(card: AgentCard, agent_uri: str) -> list[dict[str, Any]]:
    """Convert all skills in an :class:`AgentCard` to OpenAI tool definitions.

    If the card has no skills, a single generic ``send_message`` tool is created.
    """
    if not card.skills:
        return [
            {
                "type": "function",
                "function": {
                    "name": _safe_function_name(card.name, "send_message"),
                    "description": card.description or f"Send a message to {agent_uri}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message": {"type": "string", "description": "Message to send"},
                        },
                        "required": ["message"],
                    },
                },
            }
        ]

    return [skill_to_tool(card.name, agent_uri, s) for s in card.skills]


# ── Reverse mapping ─────────────────────────────────────────────────────────

class ToolIndex:
    """Maps OpenAI function names back to (agent_uri, skill_name)."""

    def __init__(self) -> None:
        self._map: dict[str, tuple[str, str, str]] = {}
        # function_name → (agent_uri, skill_name, endpoint)

    def register(self, agent_uri: str, endpoint: str, card: AgentCard, tools: list[dict[str, Any]]) -> None:
        for tool, skill in zip(tools, card.skills or [AgentSkill(name="send_message")]):
            fn_name = tool["function"]["name"]
            self._map[fn_name] = (agent_uri, skill.name, endpoint)

    def lookup(self, function_name: str) -> tuple[str, str, str] | None:
        """Return ``(agent_uri, skill_name, endpoint)`` or *None*."""
        return self._map.get(function_name)
