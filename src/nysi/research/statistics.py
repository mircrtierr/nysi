"""
18M — Pure NumPy/Stdlib Statistical Comparison Utilities.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np


@dataclass
class StatisticalSummary:
    count: int
    mean: float
    std_dev: float
    std_error: float
    ci_95_lower: float
    ci_95_upper: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class StatisticalAnalyzer:
    """
    Computes summary statistics, standard error, 95% confidence intervals, and effect size.
    """

    @classmethod
    def compute_summary(cls, values: list[float] | np.ndarray) -> StatisticalSummary:
        """Computes mean, std, std_err, and 95% confidence intervals."""
        arr = np.asarray(values, dtype=np.float64)
        n = len(arr)

        if n == 0:
            return StatisticalSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)

        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        std_err = float(std_val / np.sqrt(n)) if n > 1 else 0.0

        # 95% CI multiplier (~1.96 for normal)
        ci_lower = mean_val - 1.96 * std_err
        ci_upper = mean_val + 1.96 * std_err

        return StatisticalSummary(
            count=n,
            mean=round(mean_val, 4),
            std_dev=round(std_val, 4),
            std_error=round(std_err, 4),
            ci_95_lower=round(ci_lower, 4),
            ci_95_upper=round(ci_upper, 4),
        )

    @classmethod
    def cohens_d(cls, group1: list[float], group2: list[float]) -> float:
        """Calculates Cohen's d effect size between two sample groups."""
        a = np.asarray(group1, dtype=np.float64)
        b = np.asarray(group2, dtype=np.float64)

        n1, n2 = len(a), len(b)
        if n1 < 2 or n2 < 2:
            return 0.0

        var1 = np.var(a, ddof=1)
        var2 = np.var(b, ddof=1)

        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        if pooled_std == 0:
            return 0.0

        return float((np.mean(a) - np.mean(b)) / pooled_std)
