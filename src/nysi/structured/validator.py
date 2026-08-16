"""
SchemaValidator validating parsed JSON data structures against schema rules.
"""

from typing import Any


class SchemaValidator:
    """
    Validates parsed JSON data structures against structural schema specifications.
    """

    @classmethod
    def validate(cls, schema: dict[str, Any], data: Any) -> tuple[bool, str | None]:
        """
        Validates data against schema.

        Returns:
            (is_valid, error_message_or_none)
        """
        schema_type = schema.get("type", "object")

        if schema_type == "object":
            if not isinstance(data, dict):
                return False, f"Expected JSON object (dict), got {type(data).__name__}"

            required_fields = schema.get("required", [])
            for req in required_fields:
                if req not in data:
                    return False, f"Missing required field '{req}'"

            properties = schema.get("properties", {})
            for key, val in data.items():
                if key in properties:
                    prop_schema = properties[key]
                    is_val_valid, err = cls._validate_value(prop_schema, val)
                    if not is_val_valid:
                        return False, f"Field '{key}': {err}"

        elif schema_type == "array":
            if not isinstance(data, list):
                return False, f"Expected JSON array (list), got {type(data).__name__}"
            item_schema = schema.get("items", {})
            if item_schema:
                for idx, item in enumerate(data):
                    is_val_valid, err = cls._validate_value(item_schema, item)
                    if not is_val_valid:
                        return False, f"Array item [{idx}]: {err}"

        return True, None

    @classmethod
    def _validate_value(cls, prop_schema: dict[str, Any], val: Any) -> tuple[bool, str | None]:
        expected_type = prop_schema.get("type", "string")

        if expected_type == "string" and not isinstance(val, str):
            return False, f"Expected string, got {type(val).__name__}"
        elif expected_type == "integer" and not isinstance(val, int):
            return False, f"Expected integer, got {type(val).__name__}"
        elif expected_type == "number" and not isinstance(val, (int, float)):
            return False, f"Expected number, got {type(val).__name__}"
        elif expected_type == "boolean" and not isinstance(val, bool):
            return False, f"Expected boolean, got {type(val).__name__}"
        elif expected_type == "array" and not isinstance(val, list):
            return False, f"Expected array, got {type(val).__name__}"
        elif expected_type == "object" and not isinstance(val, dict):
            return False, f"Expected object, got {type(val).__name__}"

        enum_vals = prop_schema.get("enum")
        if enum_vals is not None and val not in enum_vals:
            return False, f"Value '{val}' not in allowed enum {enum_vals}"

        return True, None
