"""
Tool Validator enforcing argument type, required fields, and enum value checks without eval.
"""

from typing import Any
from nysi.tools.schema import ToolDefinition


class ToolValidator:
    """
    Validates tool call argument dictionary against ToolDefinition schema.
    Strictly avoids eval() or un-sanitized dynamic execution.
    """

    @staticmethod
    def validate(definition: ToolDefinition, arguments: dict[str, Any]) -> tuple[bool, str | None]:
        """
        Validates argument fields, types, and enum restrictions.

        Returns:
            (is_valid, error_message_or_none)
        """
        if not isinstance(arguments, dict):
            return False, f"Arguments must be a dictionary, got {type(arguments)}"

        # Check required fields
        for param_name, param_def in definition.parameters.items():
            if param_def.required and param_name not in arguments:
                return False, f"Missing required parameter '{param_name}' for tool '{definition.name}'"

        # Check types and enum values for provided arguments
        for arg_name, arg_val in arguments.items():
            if arg_name not in definition.parameters:
                continue

            param_def = definition.parameters[arg_name]
            expected_type = param_def.type

            # Type checking
            if expected_type == "string" and not isinstance(arg_val, str):
                return False, f"Parameter '{arg_name}' must be string, got {type(arg_val).__name__}"
            elif expected_type == "integer" and not isinstance(arg_val, int):
                return False, f"Parameter '{arg_name}' must be integer, got {type(arg_val).__name__}"
            elif expected_type == "number" and not isinstance(arg_val, (int, float)):
                return False, f"Parameter '{arg_name}' must be number, got {type(arg_val).__name__}"
            elif expected_type == "boolean" and not isinstance(arg_val, bool):
                return False, f"Parameter '{arg_name}' must be boolean, got {type(arg_val).__name__}"
            elif expected_type == "array" and not isinstance(arg_val, list):
                return False, f"Parameter '{arg_name}' must be array, got {type(arg_val).__name__}"
            elif expected_type == "object" and not isinstance(arg_val, dict):
                return False, f"Parameter '{arg_name}' must be object, got {type(arg_val).__name__}"

            # Enum checking
            if param_def.enum is not None and arg_val not in param_def.enum:
                return False, f"Parameter '{arg_name}' value '{arg_val}' not in allowed enum {param_def.enum}"

        return True, None
