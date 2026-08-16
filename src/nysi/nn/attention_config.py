"""
16A — Attention Hyperparameter Configuration for MHA, GQA, and MQA.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any


@dataclass
class AttentionConfig:
    """
    Attention Hyperparameter Configuration supporting Multi-Head Attention (MHA),
    Grouped-Query Attention (GQA), and Multi-Query Attention (MQA).
    """

    d_model: int
    num_query_heads: int
    num_kv_heads: int
    head_dim: int | None = None
    causal: bool = True
    dropout: float = 0.0
    use_rope: bool = False
    use_cache: bool = True

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.num_query_heads <= 0:
            raise ValueError(f"num_query_heads must be positive, got {self.num_query_heads}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        if self.d_model % self.num_query_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_query_heads ({self.num_query_heads})"
            )
        if self.num_query_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_query_heads ({self.num_query_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.num_kv_heads > self.num_query_heads:
            raise ValueError(
                f"num_kv_heads ({self.num_kv_heads}) cannot exceed num_query_heads ({self.num_query_heads})"
            )

        if self.head_dim is None:
            self.head_dim = self.d_model // self.num_query_heads

    @property
    def group_size(self) -> int:
        """Returns number of query heads assigned to each key/value head."""
        return self.num_query_heads // self.num_kv_heads

    @property
    def is_mha(self) -> bool:
        """True if Multi-Head Attention (num_kv_heads == num_query_heads)."""
        return self.num_kv_heads == self.num_query_heads

    @property
    def is_gqa(self) -> bool:
        """True if Grouped-Query Attention (1 < num_kv_heads < num_query_heads)."""
        return 1 < self.num_kv_heads < self.num_query_heads

    @property
    def is_mqa(self) -> bool:
        """True if Multi-Query Attention (num_kv_heads == 1)."""
        return self.num_kv_heads == 1

    def to_dict(self) -> dict[str, Any]:
        """Serializes configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttentionConfig":
        """Deserializes configuration from dictionary."""
        return cls(**data)

    def to_json(self) -> str:
        """Serializes configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "AttentionConfig":
        """Deserializes configuration from JSON string."""
        return cls.from_dict(json.loads(json_str))
