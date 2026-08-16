"""
Structured Output Configuration and Generation Result Data Models.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class StructuredOutputConfig:
    """Configuration for structured output generation and schema validation."""

    schema: dict[str, Any]
    strict: bool = True
    max_retries: int = 2
    extract_markdown_json: bool = True


@dataclass
class StructuredGenerationResult:
    """Container holding raw text output, parsed JSON structure, validation status, and repair metrics."""

    raw_text: str
    parsed_json: Any | None
    is_valid: bool
    error_message: str | None = None
    retry_count: int = 0
