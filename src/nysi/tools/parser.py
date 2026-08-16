"""
Tool Call Parser extracting structured tool calls from text output.
"""

import json
import re
from nysi.tools.schema import ToolCall


class ToolParser:
    """
    Parses <TOOL_CALL>...</TOOL_CALL> tags or JSON tool calls from text outputs.
    """

    @staticmethod
    def parse_tool_calls(text: str) -> list[ToolCall]:
        """
        Parses all tool calls found in the input text.
        """
        if not text:
            return []

        calls: list[ToolCall] = []

        # 1. Look for explicit <TOOL_CALL>...</TOOL_CALL> tags
        pattern = r"<TOOL_CALL>(.*?)</TOOL_CALL>"
        matches = re.findall(pattern, text, re.DOTALL)

        for match in matches:
            match_str = match.strip()
            try:
                data = json.loads(match_str)
                name = data.get("name") or data.get("tool_name")
                args = data.get("arguments") or data.get("args") or {}
                if name and isinstance(name, str):
                    calls.append(ToolCall(tool_name=name, arguments=args))
            except Exception:
                continue

        # 2. Fallback: Check if raw text is valid JSON tool call
        if not calls and text.strip().startswith("{") and text.strip().endswith("}"):
            try:
                data = json.loads(text.strip())
                name = data.get("name") or data.get("tool_name")
                args = data.get("arguments") or data.get("args") or {}
                if name and isinstance(name, str):
                    calls.append(ToolCall(tool_name=name, arguments=args))
            except Exception:
                pass

        return calls
