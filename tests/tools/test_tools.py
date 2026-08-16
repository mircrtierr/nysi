"""
Unit tests for ToolRegistry, ToolValidator, ToolParser, ToolExecutor, and safe built-in tools.
"""

import unittest
from nysi.tools.builtin import register_builtin_tools, safe_calculator
from nysi.tools.executor import ToolExecutor
from nysi.tools.parser import ToolParser
from nysi.tools.registry import ToolRegistry
from nysi.tools.schema import ToolCall


class TestTools(unittest.TestCase):

    def setUp(self) -> None:
        self.registry = ToolRegistry()
        register_builtin_tools(self.registry)
        self.executor = ToolExecutor(self.registry)

    def test_safe_ast_calculator(self) -> None:
        self.assertEqual(safe_calculator("1234 * 5678"), 7006652.0)
        self.assertEqual(safe_calculator("(10 + 20) / 2"), 15.0)

        # Verify rejection of arbitrary python code or functions
        with self.assertRaises(Exception):
            safe_calculator("import os; os.system('echo test')")
        with self.assertRaises(Exception):
            safe_calculator("__import__('os').system('dir')")

    def test_tool_parser(self) -> None:
        text = "I will calculate this: <TOOL_CALL>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"100 + 200\"}}</TOOL_CALL>"
        calls = ToolParser.parse_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].tool_name, "calculator")
        self.assertEqual(calls[0].arguments, {"expression": "100 + 200"})

    def test_tool_executor_valid_call(self) -> None:
        call = ToolCall(tool_name="calculator", arguments={"expression": "50 * 4"})
        res = self.executor.execute(call)

        self.assertTrue(res.success)
        self.assertEqual(res.output, 200.0)

    def test_tool_executor_unknown_tool(self) -> None:
        call = ToolCall(tool_name="non_existent_tool", arguments={})
        res = self.executor.execute(call)

        self.assertFalse(res.success)
        self.assertIn("Unknown tool", res.error)

    def test_tool_executor_validation_failure(self) -> None:
        # Missing required parameter 'expression'
        call = ToolCall(tool_name="calculator", arguments={})
        res = self.executor.execute(call)

        self.assertFalse(res.success)
        self.assertIn("Validation error", res.error)


if __name__ == "__main__":
    unittest.main()
