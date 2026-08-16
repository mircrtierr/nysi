"""
Unit tests for JSONOutputParser and SchemaValidator.
"""

import unittest
from nysi.structured.parser import JSONOutputParser
from nysi.structured.schema import StructuredOutputConfig
from nysi.structured.validator import SchemaValidator


class TestStructuredOutput(unittest.TestCase):

    def setUp(self) -> None:
        self.schema = {
            "type": "object",
            "required": ["name", "age"],
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "role": {"type": "string", "enum": ["user", "admin"]},
            },
        }
        self.config = StructuredOutputConfig(schema=self.schema)

    def test_schema_validator(self) -> None:
        valid_data = {"name": "Alice", "age": 30, "role": "admin"}
        is_valid, err = SchemaValidator.validate(self.schema, valid_data)
        self.assertTrue(is_valid)
        self.assertIsNone(err)

        missing_data = {"name": "Bob"}
        is_valid, err = SchemaValidator.validate(self.schema, missing_data)
        self.assertFalse(is_valid)
        self.assertIn("Missing required field 'age'", err)

        bad_type = {"name": "Charlie", "age": "thirty"}
        is_valid, err = SchemaValidator.validate(self.schema, bad_type)
        self.assertFalse(is_valid)
        self.assertIn("Expected integer", err)

    def test_json_parser_markdown_extraction_and_repair(self) -> None:
        text = "Here is the payload:\n```json\n{\"name\": \"David\", \"age\": 25,}\n```"
        res = JSONOutputParser.parse_and_validate(text, self.config)

        self.assertTrue(res.is_valid)
        self.assertEqual(res.parsed_json["name"], "David")
        self.assertEqual(res.parsed_json["age"], 25)


if __name__ == "__main__":
    unittest.main()
