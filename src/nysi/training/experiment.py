"""
Experiment Tracker logging and persisting experiment metadata, configs, metrics, and CSV logs.
"""

from dataclasses import asdict, dataclass
import datetime
import json
import os
from typing import Any
from nysi.training.config import PretrainingConfig
from nysi.training.metrics import TrainingHistory


@dataclass
class ExperimentSummary:
    """Summary metrics record for a completed training experiment."""

    experiment_id: str
    timestamp: str
    model_name: str
    parameter_count: int
    total_training_tokens: int
    final_training_loss: float
    final_validation_loss: float | None
    final_perplexity: float | None
    tokens_per_second: float
    training_duration_sec: float
    checkpoint_path: str


class ExperimentTracker:
    """
    Experiment Tracker creating .nysi/experiments/<experiment_id>/ directories
    containing config.json, metrics.json, history.csv, and summary.json files.
    """

    def __init__(self, experiment_id: str | None = None, experiments_dir: str = ".nysi/experiments") -> None:
        if experiment_id is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_id = f"exp_{ts}"

        self.experiment_id = experiment_id
        self.experiments_dir = experiments_dir
        self.exp_dir = os.path.join(experiments_dir, experiment_id)
        os.makedirs(self.exp_dir, exist_ok=True)

    def log_config(self, config: PretrainingConfig) -> None:
        """Saves experiment PretrainingConfig to config.json."""
        config.save_json(os.path.join(self.exp_dir, "config.json"))

    def log_history(self, history: TrainingHistory) -> None:
        """Saves experiment metrics history to history.csv and metrics.json."""
        history.save_csv(os.path.join(self.exp_dir, "history.csv"))
        history.save_json(os.path.join(self.exp_dir, "metrics.json"))

    def log_summary(self, summary: ExperimentSummary) -> None:
        """Saves experiment summary to summary.json."""
        summary_path = os.path.join(self.exp_dir, "summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(asdict(summary), f, indent=2)

    @classmethod
    def load_summary(cls, experiment_dir: str) -> ExperimentSummary:
        """Loads ExperimentSummary from summary.json in experiment_dir."""
        summary_path = os.path.join(experiment_dir, "summary.json")
        if not os.path.exists(summary_path):
            raise FileNotFoundError(f"Experiment summary not found: {summary_path}")

        with open(summary_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return ExperimentSummary(**data)
