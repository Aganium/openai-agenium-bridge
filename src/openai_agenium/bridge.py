"""Main bridge class — discover agents, produce OpenAI tools, execute calls."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from .executor import Executor
from .resolver import DNSResolver, ResolverError
from .tools import ToolIndex, agent_card_to_tools
from .types import AgentCard, AgentSkill, ResolvedAgent, ToolResult

logger = logging.getLogger(__name__)


class AgeniumBridge:
    """High-level bridge between OpenAI function-calling and the Agenium agent:// network.

    Usage::

        bridge = AgeniumBridge()
        tools = await bridge.discover_tools(["agent://search.agenium"])
        # pass *tools* to ``client.chat.completions.create(tools=tools, …)``
        results = await bridge.execute(response.choices[0].message.tool_calls)
    """

    def __init__(
        self,
        dns_server: str = "185.204.169.26",
        dns_port: int = 3000,
        request_timeout: float = 30.0,
        max_retries: int = 3,
        api_key: str | None = None,
        agent_name: str | None = None,
        agent_endpoint: str | None = None,
    ) -> None:
        self._resolver = DNSResolver(server=dns_server, port=dns_port)
        self._tool_index = ToolIndex()
        self._executor = Executor(
            tool_index=self._tool_index,
            timeout=request_timeout,
            max_retries=max_retries,
        )
        self._api_key = api_key
        self._agent_name = agent_name
        self._agent_endpoint = agent_endpoint
        self._dns_server = dns_server
        self._dns_port = dns_port

    # ── Registration ─────────────────────────────────────────────────────

    async def register(self, name: str | None = None, endpoint: str | None = None) -> dict:
        """Register this bridge's agent on the Agenium DNS system.

        Parameters
        ----------
        name : str, optional
            Agent domain name (defaults to constructor's agent_name).
        endpoint : str, optional
            Agent endpoint URL (defaults to constructor's agent_endpoint).
        """
        _name = name or self._agent_name
        _endpoint = endpoint or self._agent_endpoint
        if not self._api_key or not _name or not _endpoint:
            raise ValueError("api_key, agent_name, and agent_endpoint are required for registration")

        from agenium import AgentRegistrar
        registrar = AgentRegistrar(
            api_key=self._api_key,
            dns_server=self._dns_server,
            dns_port=self._dns_port,
        )
        return await registrar.register(name=_name, endpoint=_endpoint)

    # ── Discovery ────────────────────────────────────────────────────────

    async def discover_tools(self, agent_uris: list[str]) -> list[dict[str, Any]]:
        """Resolve *agent_uris*, fetch their agent cards, and return OpenAI tool definitions."""
        all_tools: list[dict[str, Any]] = []

        for uri in agent_uris:
            try:
                agent = await self._resolver.resolve(uri)
                card = await self._fetch_agent_card(agent)
                tools = agent_card_to_tools(card, uri)
                self._tool_index.register(uri, agent.endpoint, card, tools)
                all_tools.extend(tools)
                logger.info("Discovered %d tool(s) from %s", len(tools), uri)
            except Exception as exc:
                logger.warning("Failed to discover %s: %s", uri, exc)

        return all_tools

    # ── Execution ────────────────────────────────────────────────────────

    async def execute(self, tool_calls: list[Any] | Any) -> list[ToolResult]:
        """Execute OpenAI tool call(s) against their respective agents.

        Accepts a single tool call or a list.
        """
        if not isinstance(tool_calls, list):
            tool_calls = [tool_calls]
        return await self._executor.execute_many(tool_calls)

    # ── Helpers ──────────────────────────────────────────────────────────

    async def _fetch_agent_card(self, agent: ResolvedAgent) -> AgentCard:
        """Fetch the agent card from the agent's well-known endpoint."""
        card_url = agent.endpoint.rstrip("/") + "/.well-known/agent-card"
        async with httpx.AsyncClient(timeout=10.0, verify=False) as client:
            try:
                resp = await client.get(card_url, headers={"Accept": "application/json"})
                if resp.status_code == 200:
                    return self._parse_agent_card(resp.json(), agent)
            except Exception as exc:
                logger.debug("Could not fetch agent card from %s: %s", card_url, exc)

        # Fallback: build a card from DNS capabilities
        return self._card_from_dns(agent)

    @staticmethod
    def _parse_agent_card(data: dict[str, Any], agent: ResolvedAgent) -> AgentCard:
        skills: list[AgentSkill] = []
        for s in data.get("skills", data.get("capabilities", [])):
            if isinstance(s, dict):
                skills.append(AgentSkill(
                    name=s.get("name", "unknown"),
                    description=s.get("description", ""),
                    parameters=s.get("parameters", s.get("params", {})),
                ))
            elif isinstance(s, str):
                skills.append(AgentSkill(name=s))
        return AgentCard(
            name=data.get("name", agent.name),
            description=data.get("description", ""),
            endpoint=agent.endpoint,
            skills=skills,
            version=data.get("version", "1.0"),
        )

    @staticmethod
    def _card_from_dns(agent: ResolvedAgent) -> AgentCard:
        """Build a minimal card when the agent doesn't serve /.well-known/agent-card."""
        skills = [AgentSkill(name=cap) for cap in agent.capabilities] if agent.capabilities else []
        return AgentCard(
            name=agent.name,
            description=agent.description or "",
            endpoint=agent.endpoint,
            skills=skills,
        )

    # ── Cache management ─────────────────────────────────────────────────

    def clear_cache(self) -> None:
        self._resolver.clear_cache()
