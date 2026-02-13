"""Type definitions for the OpenAI-Agenium bridge."""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ── Agent URI ────────────────────────────────────────────────────────────────

_AGENT_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,62}$")


def parse_agent_uri(uri: str) -> str | None:
    """Extract agent name from ``agent://<name>`` URI. Returns *None* on invalid input."""
    if not uri.startswith("agent://"):
        return None
    name = uri[8:].lower().rstrip("/")
    if not _AGENT_NAME_RE.match(name):
        return None
    return name


# ── DNS types ────────────────────────────────────────────────────────────────


class ResolvedAgent(BaseModel):
    """Result of resolving an agent:// URI via the Agenium DNS."""

    name: str
    public_key: str = ""
    endpoint: str
    host: str = ""
    port: int = 443
    description: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    protocol_versions: list[str] = Field(default=["1.0"])
    ttl: int = 300


# ── Agent Card ───────────────────────────────────────────────────────────────


class AgentSkill(BaseModel):
    """A single capability/skill advertised by an agent."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    """JSON-Schema-style parameter definitions."""


class AgentCard(BaseModel):
    """Describes an agent's identity and capabilities (fetched from its endpoint)."""

    name: str
    description: str = ""
    endpoint: str = ""
    skills: list[AgentSkill] = Field(default_factory=list)
    version: str = "1.0"


# ── Execution result ─────────────────────────────────────────────────────────


class ToolResult(BaseModel):
    """Result of executing a tool call against an agent."""

    tool_call_id: str
    agent_uri: str
    skill: str
    success: bool
    result: Any = None
    error: str | None = None
