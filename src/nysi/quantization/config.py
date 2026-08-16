"""
Quantization hyperparameter configuration and JSON serialization.
"""

from dataclasses import asdict, dataclass
import json
import os
from typing import Any


@dataclass
class QuantizationConfig:
    """
    Configuration parameters for model weight quantization.
    """

    mode: str = "int8"  # "int8" or "int4"
    symmetric: bool = True
    zero_point: int = 0
    quantize_embeddings: bool = True
    quantize_lm_head: bool = True
    preserve_fp32_bias: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("int8", "int4"):
            raise ValueError(f"Unsupported quantization mode '{self.mode}'. Must be 'int8' or 'int4'.")
        if not self.symmetric:
            raise ValueError("Only symmetric linear quantization is currently supported.")

    def to_dict(self) -> dict[str, Any]:
        """Serializes configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuantizationConfig":
        """Deserializes configuration from dictionary."""
        return cls(**data)

    def save_json(self, filepath: str) -> None:
        """Saves configuration to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "QuantizationConfig":
        """Loads configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
