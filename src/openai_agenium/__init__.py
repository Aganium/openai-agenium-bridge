"""OpenAI Function Calling bridge for the Agenium agent:// protocol."""

from .bridge import AgeniumBridge
from .executor import Executor, ExecutionError
from .resolver import DNSResolver, ResolverError
from .tools import ToolIndex, agent_card_to_tools, skill_to_tool
from .types import AgentCard, AgentSkill, ResolvedAgent, ToolResult, parse_agent_uri

__all__ = [
    "AgeniumBridge",
    "AgentCard",
    "AgentSkill",
    "DNSResolver",
    "ExecutionError",
    "Executor",
    "ResolvedAgent",
    "ResolverError",
    "ToolIndex",
    "ToolResult",
    "agent_card_to_tools",
    "parse_agent_uri",
    "skill_to_tool",
]

__version__ = "0.1.0"
