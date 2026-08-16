"""
Preference Data Model representing (prompt, chosen, rejected) pairs for DPO.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from typing import Any, Iterator, Sequence


@dataclass
class PreferenceExample:
    """A preference pair consisting of a prompt, a chosen response, and a rejected response."""

    prompt: str
    chosen: str
    rejected: str
    example_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or len(self.prompt.strip()) == 0:
            raise ValueError("Prompt must be a non-empty string")
        if not isinstance(self.chosen, str) or len(self.chosen.strip()) == 0:
            raise ValueError("Chosen response must be a non-empty string")
        if not isinstance(self.rejected, str) or len(self.rejected.strip()) == 0:
            raise ValueError("Rejected response must be a non-empty string")
        if self.chosen.strip() == self.rejected.strip():
            raise ValueError("Chosen and rejected responses must be distinct (chosen != rejected)")

        if self.example_id is None:
            raw_str = f"{self.prompt}|{self.chosen}|{self.rejected}"
            self.example_id = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Serializes PreferenceExample to dictionary format."""
        return {
            "example_id": self.example_id,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreferenceExample":
        """Deserializes PreferenceExample from dictionary format."""
        return cls(
            prompt=data.get("prompt", data.get("instruction", "")),
            chosen=data.get("chosen", data.get("response_a", "")),
            rejected=data.get("rejected", data.get("response_b", "")),
            example_id=data.get("example_id"),
            metadata=data.get("metadata", {}),
        )


class PreferenceCorpus:
    """Corpus loader reading preference pairs from JSON or JSONL files."""

    @staticmethod
    def load_file(filepath: str) -> list[PreferenceExample]:
        """Loads PreferenceExample objects from a JSON or JSONL file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        examples: list[PreferenceExample] = []
        if filepath.endswith(".jsonl"):
            with open(filepath, "r", encoding="utf-8") as f:
                for line_idx, line in enumerate(f, 1):
                    line_str = line.strip()
                    if not line_str:
                        continue
                    try:
                        data = json.loads(line_str)
                        examples.append(PreferenceExample.from_dict(data))
                    except Exception as e:
                        raise ValueError(f"Error parsing line {line_idx} in {filepath}: {e}")
        else:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        examples.append(PreferenceExample.from_dict(item))
                elif isinstance(data, dict):
                    examples.append(PreferenceExample.from_dict(data))
                else:
                    raise ValueError(f"Unsupported top-level JSON structure in {filepath}")

        return examples
