"""
JSON Output Parser extracting JSON blocks from markdown, executing candidate repairs, and running schema validations.
"""

import json
import re
from typing import Any
from nysi.structured.schema import StructuredGenerationResult, StructuredOutputConfig
from nysi.structured.validator import SchemaValidator


class JSONOutputParser:
    """
    Parses and validates structured JSON outputs from model text responses.
    Supports candidate JSON string repair for minor trailing comma or bracket syntax errors.
    """

    @classmethod
    def extract_json(cls, text: str) -> str:
        """Extracts candidate JSON string from markdown code blocks or outermost braces."""
        if not text:
            return ""

        # 1. Extract ```json ... ``` code blocks
        match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 2. Extract outermost JSON object or array
        match_obj = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if match_obj:
            return match_obj.group(1).strip()

        return text.strip()

    @classmethod
    def repair_json(cls, json_str: str) -> str:
        """Applies candidate syntax repairs to malformed JSON strings."""
        repaired = json_str.strip()

        # Remove trailing commas before closing braces/brackets
        repaired = re.sub(r",\s*([\}\]])", r"\1", repaired)

        # Balance missing closing braces or brackets if incomplete
        open_braces = repaired.count("{") - repaired.count("}")
        open_brackets = repaired.count("[") - repaired.count("]")

        if open_brackets > 0:
            repaired += "]" * open_brackets
        if open_braces > 0:
            repaired += "}" * open_braces

        return repaired

    @classmethod
    def parse_and_validate(
        cls,
        text: str,
        config: StructuredOutputConfig,
    ) -> StructuredGenerationResult:
        """
        Parses JSON candidate from text, executes repairs if necessary, and validates against schema.
        """
        candidate_str = cls.extract_json(text)
        parsed_json: Any | None = None
        err_msg: str | None = None

        try:
            parsed_json = json.loads(candidate_str)
        except Exception:
            # Attempt repair
            repaired_str = cls.repair_json(candidate_str)
            try:
                parsed_json = json.loads(repaired_str)
            except Exception as parse_err:
                err_msg = f"JSON parse error: {str(parse_err)}"
                return StructuredGenerationResult(
                    raw_text=text,
                    parsed_json=None,
                    is_valid=False,
                    error_message=err_msg,
                )

        # Validate parsed JSON structure against schema
        is_valid, schema_err = SchemaValidator.validate(config.schema, parsed_json)

        return StructuredGenerationResult(
            raw_text=text,
            parsed_json=parsed_json,
            is_valid=is_valid,
            error_message=schema_err,
        )
