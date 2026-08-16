"""
Training Metrics, History tracking, and Perplexity calculation with numerical overflow protection.
"""

import csv
from dataclasses import asdict, dataclass, field
import json
import math
import os


@dataclass
class TrainingMetrics:
    """Represents a single step or epoch training metric record."""

    step: int
    epoch: int
    training_loss: float
    validation_loss: float | None = None
    perplexity: float | None = None
    learning_rate: float = 0.0
    gradient_norm: float = 0.0
    tokens_per_second: float = 0.0
    elapsed_time: float = 0.0

    def __post_init__(self) -> None:
        if self.perplexity is None and self.training_loss is not None:
            self.perplexity = compute_perplexity(self.training_loss)


def compute_perplexity(loss: float) -> float:
    """Computes perplexity PPL = exp(loss) with numerical overflow protection."""
    if math.isnan(loss) or math.isinf(loss):
        return 1e9
    try:
        # Cap max loss at 20.0 to prevent float overflow (exp(20) ~ 4.85e8)
        clipped_loss = min(max(loss, 0.0), 20.0)
        return math.exp(clipped_loss)
    except OverflowError:
        return 1e9


@dataclass
class TrainingHistory:
    """Container managing training metric history with JSON and CSV export/import."""

    metrics_list: list[TrainingMetrics] = field(default_factory=list)

    def add(self, metrics: TrainingMetrics) -> None:
        """Adds a TrainingMetrics record to history."""
        self.metrics_list.append(metrics)

    def save_json(self, filepath: str) -> None:
        """Exports metrics history to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = [asdict(m) for m in self.metrics_list]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def save_csv(self, filepath: str) -> None:
        """Exports metrics history to a CSV file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        if not self.metrics_list:
            return

        fields = list(asdict(self.metrics_list[0]).keys())
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for m in self.metrics_list:
                writer.writerow(asdict(m))

    def load_json(self, filepath: str) -> None:
        """Loads metrics history from a JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Metrics file not found: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.metrics_list = [TrainingMetrics(**d) for d in data]
