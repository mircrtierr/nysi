"""
Built-in Safe Tools including AST-based arithmetic calculator, current time,
text statistics, and JSON utility tools.
"""

import ast
from datetime import datetime
import json
import operator
from typing import Any
from nysi.tools.registry import ToolRegistry
from nysi.tools.schema import ToolDefinition, ToolParameter


class SafeMathEvaluator(ast.NodeVisitor):
    """
    Evaluates basic arithmetic expressions using Python AST traversal.
    Strictly avoids eval() or arbitrary code execution.
    """

    ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def visit(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        elif isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in self.ALLOWED_OPERATORS:
                raise ValueError(f"Unsupported math operator '{op_type.__name__}'")
            left = self.visit(node.left)
            right = self.visit(node.right)
            return self.ALLOWED_OPERATORS[op_type](left, right)
        elif isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in self.ALLOWED_OPERATORS:
                raise ValueError(f"Unsupported unary operator '{op_type.__name__}'")
            operand = self.visit(node.operand)
            return self.ALLOWED_OPERATORS[op_type](operand)
        else:
            raise ValueError(f"Forbidden AST node type '{type(node).__name__}' in arithmetic expression")


def safe_calculator(expression: str) -> float:
    """Calculates result of arithmetic expression safely via AST parsing."""
    if not expression or not expression.strip():
        raise ValueError("Empty math expression")

    parsed = ast.parse(expression.strip(), mode="eval")
    evaluator = SafeMathEvaluator()
    return float(evaluator.visit(parsed))


def current_time() -> str:
    """Returns current system timestamp string."""
    return datetime.now().isoformat()


def text_statistics(text: str) -> dict[str, int]:
    """Calculates character, word, and line count for input text."""
    if not text:
        return {"character_count": 0, "word_count": 0, "line_count": 0}

    lines = text.splitlines()
    words = text.split()
    return {
        "character_count": len(text),
        "word_count": len(words),
        "line_count": len(lines),
    }


def json_utilities(action: str, data: str) -> str:
    """Formats or minifies a JSON string."""
    obj = json.loads(data)
    if action == "format":
        return json.dumps(obj, indent=2)
    elif action == "minify":
        return json.dumps(obj, separators=(",", ":"))
    else:
        raise ValueError(f"Unknown JSON utility action '{action}'. Must be 'format' or 'minify'")


def register_builtin_tools(registry: ToolRegistry) -> None:
    """Registers standard built-in safe tools into a ToolRegistry instance."""
    # 1. Calculator
    calc_def = ToolDefinition(
        name="calculator",
        description="Performs safe basic arithmetic calculations (addition, subtraction, multiplication, division, powers).",
        parameters={
            "expression": ToolParameter(
                type="string",
                description="Mathematical expression to evaluate, e.g. '1234 * 5678'",
                required=True,
            )
        },
    )
    registry.register(calc_def, safe_calculator)

    # 2. Current Time
    time_def = ToolDefinition(
        name="current_time",
        description="Returns current system date and timestamp.",
        parameters={},
    )
    registry.register(time_def, current_time)

    # 3. Text Statistics
    stats_def = ToolDefinition(
        name="text_statistics",
        description="Computes word count, character count, and line count for text.",
        parameters={
            "text": ToolParameter(type="string", description="Input text to analyze", required=True)
        },
    )
    registry.register(stats_def, text_statistics)

    # 4. JSON Utilities
    json_def = ToolDefinition(
        name="json_utilities",
        description="Formats or minifies JSON strings.",
        parameters={
            "action": ToolParameter(type="string", description="Action: 'format' or 'minify'", required=True, enum=["format", "minify"]),
            "data": ToolParameter(type="string", description="Raw JSON string", required=True),
        },
    )
    registry.register(json_def, json_utilities)
