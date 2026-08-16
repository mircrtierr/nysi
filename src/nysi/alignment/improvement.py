"""
20Q — Self-Improvement Manager (SelfImprovementManager) tracking dataset growth and iteration bounds.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any
from nysi.alignment.feedback_cycle import FeedbackCyclePipeline
from nysi.alignment.rlaif_dataset import RLAIFPair


@dataclass
class ImprovementIterationReport:
    iteration_step: int
    prompts_evaluated: int
    accepted_samples: int
    rejected_samples: int
    total_dataset_size: int
    rejection_rate_pct: float
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SelfImprovementManager:
    """
    Manages iterative self-improvement cycles with configurable iteration limits and dataset growth tracking.
    """

    def __init__(self, max_iterations: int = 5, seed: int = 42) -> None:
        self.max_iterations = max_iterations
        self.seed = seed
        self.current_iteration = 0
        self.dataset: list[RLAIFPair] = []
        self.history: list[ImprovementIterationReport] = []

    def execute_iteration(self, prompts: list[str]) -> ImprovementIterationReport:
        """Executes a single self-improvement iteration."""
        if self.current_iteration >= self.max_iterations:
            raise RuntimeError(f"Maximum iteration limit ({self.max_iterations}) reached.")

        self.current_iteration += 1
        valid_pairs, report = FeedbackCyclePipeline.run_cycle(prompts, seed=self.seed + self.current_iteration * 100)

        self.dataset.extend(valid_pairs)

        fp = hashlib.sha256(f"{self.current_iteration}||{len(self.dataset)}".encode("utf-8")).hexdigest()[:16]

        iter_report = ImprovementIterationReport(
            iteration_step=self.current_iteration,
            prompts_evaluated=len(prompts),
            accepted_samples=report.passed_pairs,
            rejected_samples=report.rejected_pairs,
            total_dataset_size=len(self.dataset),
            rejection_rate_pct=report.rejection_rate_pct,
            fingerprint=fp,
        )

        self.history.append(iter_report)
        return iter_report
