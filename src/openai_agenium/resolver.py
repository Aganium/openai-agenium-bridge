"""DNS resolver for agent:// URIs.

Queries the Agenium DNS server (default ``185.204.169.26:3000``) to map
agent names to HTTPS endpoints.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from .types import ResolvedAgent, parse_agent_uri

DEFAULT_DNS_SERVER = "185.204.169.26"
DEFAULT_DNS_PORT = 3000
DEFAULT_TIMEOUT = 10.0
DEFAULT_TTL = 300  # seconds


class ResolverError(Exception):
    """Raised when DNS resolution fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class DNSResolver:
    """Resolve ``agent://`` URIs via the Agenium DNS HTTP API."""

    def __init__(
        self,
        server: str = DEFAULT_DNS_SERVER,
        port: int = DEFAULT_DNS_PORT,
        timeout: float = DEFAULT_TIMEOUT,
        default_ttl: int = DEFAULT_TTL,
    ) -> None:
        self._base_url = f"http://{server}:{port}"
        self._timeout = timeout
        self._default_ttl = default_ttl
        self._cache: dict[str, tuple[ResolvedAgent, float]] = {}

    # ── public API ───────────────────────────────────────────────────────

    async def resolve(self, agent_uri: str) -> ResolvedAgent:
        """Resolve *agent_uri* (``agent://<name>``) to a :class:`ResolvedAgent`."""
        name = parse_agent_uri(agent_uri)
        if name is None:
            raise ResolverError("INVALID_NAME", f"Invalid agent URI: {agent_uri}")

        # cache check
        cached = self._cache.get(name)
        if cached and cached[1] > time.monotonic():
            return cached[0]

        agent = await self._lookup(name)
        self._cache[name] = (agent, time.monotonic() + agent.ttl)
        return agent

    def invalidate(self, name: str) -> None:
        self._cache.pop(name, None)

    def clear_cache(self) -> None:
        self._cache.clear()

    # ── internal ─────────────────────────────────────────────────────────

    async def _lookup(self, name: str) -> ResolvedAgent:
        url = f"{self._base_url}/agent/lookup/{name}"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                resp = await client.get(url, headers={"Accept": "application/json", "User-Agent": "openai-agenium-bridge/0.1.0"})
            except httpx.HTTPError as exc:
                raise ResolverError("NETWORK_ERROR", f"DNS query failed: {exc}") from exc

        if resp.status_code == 404:
            raise ResolverError("NOT_FOUND", f"Agent not found: {name}")
        if resp.status_code >= 400:
            raise ResolverError("SERVER_ERROR", f"DNS server returned {resp.status_code}")

        data: dict[str, Any] = resp.json()
        if not data.get("success"):
            err = data.get("error", {})
            raise ResolverError(err.get("code", "UNKNOWN"), err.get("message", "Unknown error"))

        agent_data = data.get("data", {})
        endpoint = agent_data.get("endpoint", "")

        # Parse host/port from endpoint
        host, port = "", 443
        if endpoint:
            try:
                from urllib.parse import urlparse
                parsed = urlparse(endpoint)
                host = parsed.hostname or ""
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
            except Exception:
                pass

        return ResolvedAgent(
            name=agent_data.get("domain", name),
            public_key=agent_data.get("publicKey", ""),
            endpoint=endpoint,
            host=host,
            port=port,
            capabilities=agent_data.get("capabilities", []),
            protocol_versions=agent_data.get("protocolVersions", ["1.0"]),
            ttl=agent_data.get("ttl", self._default_ttl),
        )
