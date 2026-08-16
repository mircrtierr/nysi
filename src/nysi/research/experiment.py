"""
18L — Unified Scientific Experiment Tracking & Registry Infrastructure.
"""

from dataclasses import asdict, dataclass, field
import datetime
import json
import os
from typing import Any, Dict
from nysi.research.reproducibility import ReproducibilityFramework


@dataclass
class ExperimentResult:
    experiment_id: str
    timestamp: str
    seed: int
    model_config: dict[str, Any]
    metrics: dict[str, Any]
    fingerprint: str
    status: str = "COMPLETED"  # COMPLETED, FAILED, INCONCLUSIVE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExperimentRegistry:
    """
    Tracks, records, saves, and compares scientific experiments.
    """

    def __init__(self, registry_dir: str = "experiments") -> None:
        self.registry_dir = registry_dir
        self.results: dict[str, ExperimentResult] = {}

    def record_experiment(
        self,
        exp_id: str,
        seed: int,
        model_config: dict[str, Any],
        metrics: dict[str, Any],
        status: str = "COMPLETED",
    ) -> ExperimentResult:
        """Records a new experiment result."""
        now_str = datetime.datetime.now().isoformat()
        fp = ReproducibilityFramework.generate_fingerprint(seed=seed).source_hash

        res = ExperimentResult(
            experiment_id=exp_id,
            timestamp=now_str,
            seed=seed,
            model_config=model_config,
            metrics=metrics,
            fingerprint=fp,
            status=status,
        )
        self.results[exp_id] = res
        return res

    def save_result(self, res: ExperimentResult, filepath: str) -> None:
        """Saves experiment result to JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(res.to_dict(), f, indent=2)

    def load_result(self, filepath: str) -> ExperimentResult:
        """Loads experiment result from JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return ExperimentResult(**data)
