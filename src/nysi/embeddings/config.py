"""
Embedding hyperparameter configuration and JSON serialization.
"""

from dataclasses import asdict, dataclass
import json
import os
from typing import Any


@dataclass
class EmbeddingConfig:
    """
    Configuration parameters for Dense Semantic Embedding models.
    """

    embedding_dim: int = 64
    hidden_dim: int = 128
    max_sequence_length: int = 128
    pooling_strategy: str = "masked_mean"  # "mean", "masked_mean", "max", "cls"
    normalization: bool = True
    vocab_size: int = 512
    seed: int = 42

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {self.embedding_dim}")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {self.hidden_dim}")
        if self.pooling_strategy not in ("mean", "masked_mean", "max", "cls"):
            raise ValueError(f"Unsupported pooling strategy '{self.pooling_strategy}'")

    def to_dict(self) -> dict[str, Any]:
        """Serializes configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EmbeddingConfig":
        """Deserializes configuration from dictionary."""
        return cls(**data)

    def save_json(self, filepath: str) -> None:
        """Saves configuration to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "EmbeddingConfig":
        """Loads configuration from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
