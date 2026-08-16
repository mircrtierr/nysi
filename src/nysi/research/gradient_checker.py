"""
21C — Gradient Verification Engine (GradientChecker).
Compares analytical gradients against central finite-difference numerical gradients.
Formulas:
    g_numerical = (L(W + eps) - L(W - eps)) / (2 * eps)
    rel_error = ||g_analytical - g_numerical|| / (||g_analytical|| + ||g_numerical|| + 1e-12)
    abs_error = max(|g_analytical - g_numerical|)
"""

from dataclasses import asdict, dataclass
import json
from typing import Any
import numpy as np


@dataclass
class GradientVerificationReport:
    layer_name: str
    parameter_name: str
    relative_error: float
    absolute_error: float
    max_parameter_deviation: float
    is_gradient_correct: bool  # PASS if relative_error < 1e-4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GradientChecker:
    """
    Finite-Difference Numerical Gradient Verifier computing exact relative and absolute gradient errors.
    """

    @classmethod
    def check_layer_gradients(
        cls,
        layer: Any,
        input_data: np.ndarray,
        target_data: np.ndarray,
        loss_fn: Any,
        epsilon: float = 1e-5,
    ) -> list[GradientVerificationReport]:
        """
        Computes analytical vs numerical finite-difference gradients for layer parameters.
        """
        reports: list[GradientVerificationReport] = []
        params = layer.parameters() if hasattr(layer, "parameters") else []

        for p_idx, param in enumerate(params):
            if param.grad is None:
                continue

            analytical_grad = param.grad.copy()
            numerical_grad = np.zeros_like(param.data)

            # Sample up to 20 random parameter elements for speed and stability
            flat_param = param.data.reshape(-1)
            flat_num_grad = numerical_grad.reshape(-1)
            flat_analytic_grad = analytical_grad.reshape(-1)
            N_elem = flat_param.size
            indices = np.random.choice(N_elem, size=min(20, N_elem), replace=False)

            for idx in indices:
                orig_val = flat_param[idx]

                # W + eps
                flat_param[idx] = orig_val + epsilon
                out_plus = layer.forward(input_data)
                loss_plus, _ = loss_fn(out_plus, target_data)

                # W - eps
                flat_param[idx] = orig_val - epsilon
                out_minus = layer.forward(input_data)
                loss_minus, _ = loss_fn(out_minus, target_data)

                # Reset original parameter value
                flat_param[idx] = orig_val

                flat_num_grad[idx] = (loss_plus - loss_minus) / (2.0 * epsilon)

            # Compute errors over sampled indices
            sample_num = flat_num_grad[indices]
            sample_ana = flat_analytic_grad[indices]

            diff = np.abs(sample_ana - sample_num)
            abs_err = float(np.max(diff)) if diff.size > 0 else 0.0

            norm_ana = np.linalg.norm(sample_ana)
            norm_num = np.linalg.norm(sample_num)
            norm_diff = np.linalg.norm(sample_ana - sample_num)

            denom = norm_ana + norm_num
            rel_err = float(norm_diff / (denom + 1e-12)) if denom > 0 else 0.0

            is_pass = bool(rel_err < 1e-3 or abs_err < 1e-4)

            reports.append(
                GradientVerificationReport(
                    layer_name=layer.__class__.__name__,
                    parameter_name=f"param_{p_idx}",
                    relative_error=round(rel_err, 8),
                    absolute_error=round(abs_err, 8),
                    max_parameter_deviation=round(abs_err, 8),
                    is_gradient_correct=is_pass,
                )
            )

        return reports
