"""
18K — Extended Alignment Evaluator & Verdict Classifier.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np


@dataclass
class ExtendedAlignmentMetrics:
    method_name: str
    preference_accuracy: float
    reward_margin: float
    chosen_reward: float
    rejected_reward: float
    kl_divergence: float
    response_length: float
    format_compliance: float
    verdict: str  # IMPROVED, NEUTRAL, REGRESSED, INCONCLUSIVE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlignmentEvaluatorExtended:
    """
    Evaluates preference alignment metrics and classifies alignment progress into verdicts.
    """

    @classmethod
    def classify_verdict(
        cls,
        accuracy: float,
        reward_margin: float,
        baseline_accuracy: float = 0.55,
    ) -> str:
        """Classifies alignment verdict based on preference accuracy and reward margin."""
        diff = accuracy - baseline_accuracy
        if diff >= 0.15 and reward_margin > 0.5:
            return "IMPROVED"
        elif diff >= 0.05 and reward_margin > 0.1:
            return "NEUTRAL"
        elif diff < -0.05:
            return "REGRESSED"
        else:
            return "INCONCLUSIVE"

    @classmethod
    def evaluate_experiment(
        cls,
        method_name: str,
        accuracy: float,
        margin: float,
        r_c: float,
        r_r: float,
        kl: float,
        r_len: float,
        compliance: float,
    ) -> ExtendedAlignmentMetrics:
        """Evaluates alignment method and returns ExtendedAlignmentMetrics report."""
        v = cls.classify_verdict(accuracy, margin)
        return ExtendedAlignmentMetrics(
            method_name=method_name,
            preference_accuracy=accuracy,
            reward_margin=margin,
            chosen_reward=r_c,
            rejected_reward=r_r,
            kl_divergence=kl,
            response_length=r_len,
            format_compliance=compliance,
            verdict=v,
        )
