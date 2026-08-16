"""
Tool Executor executing registered Python functions securely.
"""

from typing import Any
from nysi.tools.registry import ToolRegistry
from nysi.tools.schema import ToolCall, ToolResult
from nysi.tools.validator import ToolValidator


class ToolExecutor:
    """
    Executes ToolCall objects against registered functions in a ToolRegistry.
    Handles tool validation, error catching, and structured result packaging.
    """

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """
        Executes a ToolCall against registered functions.

        Returns:
            ToolResult object with success flag, output payload, or error message.
        """
        tool_item = self.registry.get_tool(tool_call.tool_name)
        if tool_item is None:
            return ToolResult(
                call_id=tool_call.call_id or "call_err",
                tool_name=tool_call.tool_name,
                success=False,
                error=f"Unknown tool '{tool_call.tool_name}'",
            )

        definition, func = tool_item

        # Validate arguments against schema
        is_valid, err_msg = ToolValidator.validate(definition, tool_call.arguments)
        if not is_valid:
            return ToolResult(
                call_id=tool_call.call_id or "call_err",
                tool_name=tool_call.tool_name,
                success=False,
                error=f"Validation error: {err_msg}",
            )

        # Execute registered Python function
        try:
            output = func(**tool_call.arguments)
            return ToolResult(
                call_id=tool_call.call_id or "call_ok",
                tool_name=tool_call.tool_name,
                success=True,
                output=output,
            )
        except Exception as err:
            return ToolResult(
                call_id=tool_call.call_id or "call_err",
                tool_name=tool_call.tool_name,
                success=False,
                error=f"Execution error: {str(err)}",
            )
