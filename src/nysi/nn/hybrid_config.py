"""
20A — Hybrid Transformer + Selective SSM Configuration with strict validation.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


@dataclass
class HybridConfig:
    """
    Configuration for Hybrid Transformer + Selective SSM blocks and stacks.
    """

    d_model: int = 16
    num_attention_heads: int = 2
    num_kv_heads: int = 2
    d_state: int = 16
    attention_ratio: float = 0.5
    ssm_ratio: float = 0.5
    merge_strategy: str = "learned_gate"  # residual, weighted, learned_gate
    use_rope: bool = True
    use_rmsnorm: bool = True
    use_cache: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.d_model % self.num_attention_heads != 0:
            raise ValueError(f"d_model {self.d_model} must be positive and divisible by heads {self.num_attention_heads}")
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(f"num_attention_heads {self.num_attention_heads} must be divisible by num_kv_heads {self.num_kv_heads}")
        if abs((self.attention_ratio + self.ssm_ratio) - 1.0) > 1e-5:
            raise ValueError(f"attention_ratio ({self.attention_ratio}) + ssm_ratio ({self.ssm_ratio}) must equal 1.0")
        if self.merge_strategy not in ("residual", "weighted", "learned_gate"):
            raise ValueError(f"Unknown merge strategy {self.merge_strategy}")

    def generate_hash(self) -> str:
        """Generates deterministic configuration hash."""
        s = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
