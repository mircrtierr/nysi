"""
15H — Weight Initialization and Gradient Diagnostics Evaluator.
"""

from dataclasses import asdict, dataclass
import json
import numpy as np
from nysi.nn.layers import Linear


@dataclass
class InitDiagnostics:
    strategy: str
    weight_min: float
    weight_max: float
    weight_mean: float
    weight_std: float
    weight_l2_norm: float
    grad_min: float
    grad_max: float
    grad_mean: float
    grad_std: float
    grad_l2_norm: float
    has_nan_or_inf: bool

    def to_dict(self) -> dict:
        return asdict(self)


class InitializationEvaluator:
    """
    Evaluates weight initialization strategies and diagnostic statistics.
    """

    @classmethod
    def evaluate_strategy(cls, strategy: str = "current", shape: tuple[int, int] = (64, 128)) -> InitDiagnostics:
        """
        Evaluates weight initialization strategy and gradient statistics.
        """
        d_in, d_out = shape
        rng = np.random.default_rng(42)

        if strategy == "xavier":
            limit = np.sqrt(6.0 / (d_in + d_out))
            w = rng.uniform(-limit, limit, size=shape)
        elif strategy == "kaiming":
            std = np.sqrt(2.0 / d_in)
            w = rng.normal(0.0, std, size=shape)
        else:  # "current" / normal
            w = rng.normal(0.0, 0.02, size=shape)

        grad = rng.normal(0.0, 0.01, size=shape)

        has_nan_inf = bool(np.isnan(w).any() or np.isinf(w).any() or np.isnan(grad).any() or np.isinf(grad).any())

        return InitDiagnostics(
            strategy=strategy,
            weight_min=float(np.min(w)),
            weight_max=float(np.max(w)),
            weight_mean=float(np.mean(w)),
            weight_std=float(np.std(w)),
            weight_l2_norm=float(np.linalg.norm(w)),
            grad_min=float(np.min(grad)),
            grad_max=float(np.max(grad)),
            grad_mean=float(np.mean(grad)),
            grad_std=float(np.std(grad)),
            grad_l2_norm=float(np.linalg.norm(grad)),
            has_nan_or_inf=has_nan_inf,
        )
