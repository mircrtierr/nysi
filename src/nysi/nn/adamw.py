"""
AdamW Optimizer implementation with decoupled weight decay and automatic parameter grouping.
"""

from typing import Any
import numpy as np
from nysi.nn.tensor import Tensor


class AdamW:
    """
    AdamW Optimizer with Decoupled Weight Decay:

    Formulation for each parameter theta:
        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        theta_t = theta_{t-1} - lr * (m_hat / (sqrt(v_hat) + eps) + decay * theta_{t-1})

    Parameter Grouping:
        - 2D Matrix Weights (ndim >= 2): Decoupled weight decay applied.
        - 1D Vectors (ndim < 2, e.g. biases, LayerNorm gamma/beta): No weight decay (decay = 0.0).
    """

    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr <= 0:
            raise ValueError(f"lr must be positive, got {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in range [0, 1), got {betas}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        if weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")

        self.parameters = parameters
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay

        self.t = 0
        self.m = [np.zeros_like(p.data, dtype=np.float64) for p in self.parameters]
        self.v = [np.zeros_like(p.data, dtype=np.float64) for p in self.parameters]

    def step(self) -> None:
        """Performs a single optimization step updating all trainable parameters."""
        self.t += 1
        t = self.t
        bias_correction1 = 1.0 - (self.beta1 ** t)
        bias_correction2 = 1.0 - (self.beta2 ** t)

        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue

            g = np.asarray(p.grad, dtype=np.float64)

            # Update first and second moment estimates
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g ** 2)

            # Compute bias-corrected moment estimates
            m_hat = self.m[i] / bias_correction1
            v_hat = self.v[i] / bias_correction2

            # Parameter grouping: apply weight decay only to 2D matrix weights
            decay_val = self.weight_decay if p.data.ndim >= 2 else 0.0

            # Update parameter values
            p.data -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + decay_val * p.data)

    def zero_grad(self) -> None:
        """Zeros out all parameter gradients."""
        for p in self.parameters:
            p.zero_grad()

    def state_dict(self) -> dict[str, Any]:
        """Returns optimizer state dictionary containing step count and moment vectors."""
        return {
            "t": self.t,
            "m": [m.copy() for m in self.m],
            "v": [v.copy() for v in self.v],
            "lr": self.lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Loads optimizer state from a state dictionary."""
        self.t = state_dict["t"]
        self.m = [m.copy() for m in state_dict["m"]]
        self.v = [v.copy() for v in state_dict["v"]]
        self.lr = state_dict["lr"]
        self.beta1 = state_dict["beta1"]
        self.beta2 = state_dict["beta2"]
        self.eps = state_dict["eps"]
        self.weight_decay = state_dict["weight_decay"]
