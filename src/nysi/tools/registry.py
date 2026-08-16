"""
ToolRegistry maintaining tool definitions, function handles, and system prompt schemas.
"""

import json
from typing import Callable
from nysi.tools.schema import ToolDefinition


class ToolRegistry:
    """
    Central Registry for Tool definitions and executable functions.
    """

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolDefinition, Callable]] = {}

    def register(self, definition: ToolDefinition, func: Callable) -> None:
        """Registers a tool definition and executable python callable."""
        if not definition.name or not definition.name.strip():
            raise ValueError("Tool name cannot be empty")
        self._tools[definition.name.strip()] = (definition, func)

    def get_tool(self, name: str) -> tuple[ToolDefinition, Callable] | None:
        """Retrieves tool definition and callable by name."""
        return self._tools.get(name.strip())

    def list_tools(self) -> list[ToolDefinition]:
        """Returns list of all registered ToolDefinition schemas."""
        return [item[0] for item in self._tools.values()]

    def generate_prompt_schema(self) -> str:
        """Generates system prompt schema string describing available tools."""
        if not self._tools:
            return ""

        schemas = [defn.to_dict() for defn, _ in self._tools.values()]
        return f"Available Tools:\n{json.dumps(schemas, indent=2)}\n\nTo invoke a tool, output: <TOOL_CALL>{{\"name\": \"tool_name\", \"arguments\": {{...}}}}</TOOL_CALL>"
