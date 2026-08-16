"""
18F — Training Stability Monitor and Global Gradient Norm Clipping Engine.
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np
from nysi.nn.tensor import Tensor


@dataclass
class StabilityReport:
    step: int
    loss: float
    grad_norm: float
    max_grad: float
    min_grad: float
    nan_count: int
    inf_count: int
    clipping_coeff: float
    is_stable: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrainingStabilityMonitor:
    """
    Monitors global gradient norm, performs global gradient clipping, and detects NaN/Inf anomalies.
    """

    @classmethod
    def compute_grad_norm(cls, parameters: list[Tensor]) -> float:
        """Calculates global Frobenius gradient norm across all model parameters."""
        total_sq = 0.0
        for p in parameters:
            if p.grad is not None:
                total_sq += float(np.sum(p.grad ** 2))
        return float(np.sqrt(total_sq))

    @classmethod
    def clip_grad_norm(cls, parameters: list[Tensor], max_norm: float = 1.0) -> float:
        """
        Clips gradients globally such that ||g||_2 <= max_norm.
        Returns scaling coefficient applied to gradients.
        """
        norm = cls.compute_grad_norm(parameters)
        if norm == 0.0 or norm <= max_norm:
            return 1.0

        coeff = float(max_norm / (norm + 1e-6))
        for p in parameters:
            if p.grad is not None:
                p.grad *= coeff
        return coeff

    @classmethod
    def inspect_step(
        cls,
        parameters: list[Tensor],
        loss: float,
        step: int = 0,
        max_norm: float = 1.0,
    ) -> StabilityReport:
        """Inspects gradients and returns stability report."""
        nan_c = 0
        inf_c = 0
        max_g = -1e9
        min_g = 1e9

        for p in parameters:
            if p.grad is not None:
                g = p.grad
                nan_c += int(np.sum(np.isnan(g)))
                inf_c += int(np.sum(np.isinf(g)))
                max_g = max(max_g, float(np.max(g)))
                min_g = min(min_g, float(np.min(g)))

        if np.isnan(loss) or np.isinf(loss):
            nan_c += 1

        norm = cls.compute_grad_norm(parameters)
        coeff = cls.clip_grad_norm(parameters, max_norm=max_norm)

        is_ok = (nan_c == 0 and inf_c == 0 and not np.isnan(loss) and not np.isinf(loss))

        return StabilityReport(
            step=step,
            loss=round(float(loss), 4),
            grad_norm=round(norm, 4),
            max_grad=round(max_g if max_g != -1e9 else 0.0, 4),
            min_grad=round(min_g if min_g != 1e9 else 0.0, 4),
            nan_count=nan_c,
            inf_count=inf_c,
            clipping_coeff=round(coeff, 4),
            is_stable=is_ok,
        )
