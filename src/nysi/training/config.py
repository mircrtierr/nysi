"""
Structured Pretraining Configuration V2 for model architecture, dataset, gradient accumulation,
and experiment parameters.
"""

from dataclasses import asdict, dataclass
import json
import os


@dataclass
class PretrainingConfig:
    """Configuration parameters V2 for pretraining NYSI Transformer model."""

    vocab_size: int = 300
    d_model: int = 16
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 128
    dropout: float = 0.0
    tie_embeddings: bool = False

    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 10
    total_steps: int = 100
    gradient_clip_norm: float = 1.0

    dataset_dir: str = ".nysi/dataset"
    checkpoint_dir: str = ".nysi/checkpoints"
    validation_interval: int = 20
    checkpoint_interval: int = 50
    keep_last_n_checkpoints: int = 3
    seed: int = 42
    experiment_id: str | None = None

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                f"gradient_accumulation_steps must be positive, got {self.gradient_accumulation_steps}"
            )

    @property
    def effective_batch_size(self) -> int:
        """Returns total effective batch size (batch_size * gradient_accumulation_steps)."""
        return self.batch_size * self.gradient_accumulation_steps

    def save_json(self, filepath: str) -> None:
        """Saves configuration to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load_json(cls, filepath: str) -> "PretrainingConfig":
        """Loads configuration from a JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Config file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls(**data)
