"""
Tool and Function Calling Subsystem package.
"""

from nysi.tools.builtin import (
    current_time,
    json_utilities,
    register_builtin_tools,
    safe_calculator,
    text_statistics,
)
from nysi.tools.executor import ToolExecutor
from nysi.tools.parser import ToolParser
from nysi.tools.registry import ToolRegistry
from nysi.tools.schema import ToolCall, ToolDefinition, ToolParameter, ToolResult
from nysi.tools.validator import ToolValidator

__all__ = [
    "ToolParameter",
    "ToolDefinition",
    "ToolCall",
    "ToolResult",
    "ToolRegistry",
    "ToolValidator",
    "ToolParser",
    "ToolExecutor",
    "safe_calculator",
    "current_time",
    "text_statistics",
    "json_utilities",
    "register_builtin_tools",
]
