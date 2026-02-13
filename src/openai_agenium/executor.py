"""Execute OpenAI tool calls against agent:// endpoints."""

from __future__ import annotations

import json
import uuid
import time
import logging
from typing import Any

import httpx

from .tools import ToolIndex
from .types import ToolResult

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 30.0
MAX_RETRIES = 3
RETRY_BACKOFF = [1.0, 2.0, 4.0]


class ExecutionError(Exception):
    """Raised when a tool-call execution fails after all retries."""


class Executor:
    """Sends requests to agent endpoints using the Agenium protocol framing."""

    def __init__(
        self,
        tool_index: ToolIndex,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        self._index = tool_index
        self._timeout = timeout
        self._max_retries = max_retries

    async def execute(self, tool_call: Any) -> ToolResult:
        """Execute a single OpenAI tool call object.

        *tool_call* is expected to have ``.id``, ``.function.name``, and
        ``.function.arguments`` attributes (as returned by the OpenAI SDK).
        """
        fn_name: str = tool_call.function.name
        call_id: str = tool_call.id

        mapping = self._index.lookup(fn_name)
        if mapping is None:
            return ToolResult(
                tool_call_id=call_id,
                agent_uri="unknown",
                skill=fn_name,
                success=False,
                error=f"Unknown function: {fn_name}",
            )

        agent_uri, skill_name, endpoint = mapping

        try:
            args = json.loads(tool_call.function.arguments) if tool_call.function.arguments else {}
        except json.JSONDecodeError as exc:
            return ToolResult(
                tool_call_id=call_id,
                agent_uri=agent_uri,
                skill=skill_name,
                success=False,
                error=f"Invalid JSON arguments: {exc}",
            )

        # Build Agenium protocol frame
        frame = {
            "version": "1.0",
            "messageId": uuid.uuid4().hex,
            "type": "REQUEST",
            "sessionId": uuid.uuid4().hex,
            "timestamp": int(time.time() * 1000),
            "payload": {
                "method": skill_name,
                "params": args,
            },
        }

        # Send with retries
        last_error: str | None = None
        for attempt in range(self._max_retries):
            try:
                result = await self._send(endpoint, frame)
                return ToolResult(
                    tool_call_id=call_id,
                    agent_uri=agent_uri,
                    skill=skill_name,
                    success=True,
                    result=result,
                )
            except Exception as exc:
                last_error = str(exc)
                logger.warning("Attempt %d/%d for %s failed: %s", attempt + 1, self._max_retries, fn_name, last_error)
                if attempt < self._max_retries - 1:
                    import asyncio
                    await asyncio.sleep(RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)])

        return ToolResult(
            tool_call_id=call_id,
            agent_uri=agent_uri,
            skill=skill_name,
            success=False,
            error=f"Failed after {self._max_retries} attempts: {last_error}",
        )

    async def execute_many(self, tool_calls: list[Any]) -> list[ToolResult]:
        """Execute multiple tool calls concurrently."""
        import asyncio
        return await asyncio.gather(*(self.execute(tc) for tc in tool_calls))

    # ── internal ─────────────────────────────────────────────────────────

    async def _send(self, endpoint: str, frame: dict[str, Any]) -> Any:
        async with httpx.AsyncClient(timeout=self._timeout, verify=False) as client:
            resp = await client.post(
                endpoint,
                json=frame,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "openai-agenium-bridge/0.1.0",
                },
            )
            resp.raise_for_status()

        data = resp.json()
        payload = data.get("payload", data)
        if isinstance(payload, dict) and payload.get("success") is False:
            error_info = payload.get("error", {})
            raise ExecutionError(error_info.get("message", "Agent returned error"))
        return payload.get("result", payload) if isinstance(payload, dict) else payload
