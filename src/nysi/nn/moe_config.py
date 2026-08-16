"""
17A — MoE Hyperparameter Configuration for Sparse Mixture-of-Experts.
"""

from dataclasses import asdict, dataclass
import json
import math
from typing import Any


@dataclass
class MoEConfig:
    """
    MoE Hyperparameter Configuration for Sparse Mixture-of-Experts architectures.
    """

    d_model: int
    d_ff: int
    num_experts: int = 8
    top_k: int = 2
    capacity_factor: float = 1.25
    router_type: str = "top_k"
    normalize_router_weights: bool = True
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(
                f"top_k ({self.top_k}) must be between 1 and num_experts ({self.num_experts})"
            )
        if self.capacity_factor <= 0:
            raise ValueError(f"capacity_factor must be positive, got {self.capacity_factor}")

    @property
    def is_dense(self) -> bool:
        """True if single-expert dense baseline."""
        return self.num_experts <= 1

    @property
    def is_sparse(self) -> bool:
        """True if multi-expert sparse routing."""
        return self.num_experts > 1

    def routing_capacity(self, seq_len: int) -> int:
        """Calculates expert token capacity for sequence length."""
        tokens_per_expert = (seq_len * self.top_k) / float(self.num_experts)
        return int(math.ceil(self.capacity_factor * tokens_per_expert))

    def to_dict(self) -> dict[str, Any]:
        """Serializes configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MoEConfig":
        """Deserializes configuration from dictionary."""
        return cls(**data)

    def to_json(self) -> str:
        """Serializes configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "MoEConfig":
        """Deserializes configuration from JSON string."""
        return cls.from_dict(json.loads(json_str))
