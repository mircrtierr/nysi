"""
Agent-Scoped Tool Access Control and Restrictions.
"""

from typing import Any
from nysi.agents.schema import AgentDefinition
from nysi.tools.executor import ToolExecutor
from nysi.tools.registry import ToolRegistry
from nysi.tools.schema import ToolCall, ToolResult


class AgentToolFilter:
    """
    Filters tool calls based on Agent allowed_tools list and capability flags.
    """

    @staticmethod
    def is_tool_allowed(agent_def: AgentDefinition, tool_name: str) -> bool:
        """Returns True if agent is permitted to execute tool_name."""
        if not agent_def.capabilities.can_use_tools:
            return False
        if not agent_def.allowed_tools:
            return True  # All tools permitted if allowed_tools list is empty
        return tool_name in agent_def.allowed_tools

    @classmethod
    def execute_tool(
        cls,
        agent_def: AgentDefinition,
        executor: ToolExecutor,
        tool_call: ToolCall,
    ) -> ToolResult:
        """Executes tool call if allowed, otherwise returns error ToolResult."""
        if not cls.is_tool_allowed(agent_def, tool_call.tool_name):
            return ToolResult(
                call_id=tool_call.call_id or "err",
                tool_name=tool_call.tool_name,
                success=False,
                error=f"Permission denied: Agent '{agent_def.name}' is not allowed to use tool '{tool_call.tool_name}'",
            )
        return executor.execute(tool_call)
