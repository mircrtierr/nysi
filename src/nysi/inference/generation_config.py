"""
Generation Configuration for NYSI Production Inference Runtime.
"""

from dataclasses import asdict, dataclass
import json
import os
from typing import Any


@dataclass
class GenerationConfig:
    """
    Configuration parameters for autoregressive text generation.

    Attributes:
        max_new_tokens    : Maximum number of new tokens to generate.
        min_new_tokens    : Minimum number of new tokens to generate before EOS can stop generation.
        temperature       : Sampling temperature (T > 0). Higher -> flatter, lower -> sharper.
        top_k             : Top-K sampling cutoff (k >= 0). 0 or >= vocab_size disables top-k.
        top_p             : Top-P / Nucleus sampling cumulative probability threshold (0 < p <= 1.0).
        repetition_penalty: Penalty factor for previously generated tokens (r >= 1.0).
        do_sample         : If False, uses greedy decoding (argmax). If True, uses sampling.
        eos_token_id      : End-of-sequence token ID.
        bos_token_id      : Begin-of-sequence token ID.
        pad_token_id      : Padding token ID.
        seed              : Random seed for deterministic reproducible sampling.
        use_cache         : If True, uses KV-caching to accelerate autoregressive inference.
    """

    max_new_tokens: int = 20
    min_new_tokens: int = 0
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    do_sample: bool = True
    eos_token_id: int | None = None
    bos_token_id: int | None = None
    pad_token_id: int | None = None
    seed: int | None = None
    use_cache: bool = True

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {self.max_new_tokens}")
        if self.min_new_tokens < 0:
            raise ValueError(f"min_new_tokens must be non-negative, got {self.min_new_tokens}")
        if self.min_new_tokens > self.max_new_tokens:
            raise ValueError(
                f"min_new_tokens ({self.min_new_tokens}) cannot exceed max_new_tokens ({self.max_new_tokens})"
            )
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be non-negative, got {self.top_k}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in range (0, 1.0], got {self.top_p}")
        if self.repetition_penalty < 1.0:
            raise ValueError(f"repetition_penalty must be >= 1.0, got {self.repetition_penalty}")

    def to_dict(self) -> dict[str, Any]:
        """Converts GenerationConfig to dictionary representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationConfig":
        """Creates GenerationConfig from dictionary representation."""
        valid_keys = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    def to_json(self, indent: int = 2) -> str:
        """Serializes GenerationConfig to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "GenerationConfig":
        """Deserializes GenerationConfig from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)

    def save_json(self, filepath: str) -> None:
        """Saves GenerationConfig to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    @classmethod
    def load_json(cls, filepath: str) -> "GenerationConfig":
        """Loads GenerationConfig from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_json(f.read())
