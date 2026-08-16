"""
20B — MergeGate combining Attention and SSM branch outputs via residual, weighted, or learned gating.
Formulas:
    Residual:     y = x_attn + x_ssm
    Weighted:     y = alpha * x_attn + (1 - alpha) * x_ssm
    Learned Gate: g = sigmoid(X @ W_g + b_g)
                  y = g * x_attn + (1 - g) * x_ssm
"""

from typing import Any
import numpy as np
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor


class MergeGate(Layer):
    """
    Combines Attention and SSM outputs using configurable merge strategies.
    """

    def __init__(self, config: HybridConfig | None = None, seed: int = 42) -> None:
        super().__init__()
        self.config = config if config is not None else HybridConfig()
        np.random.seed(seed)

        d_m = self.config.d_model
        self.strategy = self.config.merge_strategy
        self.alpha = float(self.config.attention_ratio)

        # Learned gate parameters if strategy == "learned_gate"
        if self.strategy == "learned_gate":
            self.W_g = Tensor(np.random.randn(d_m, d_m) * 0.1)
            self.b_g = Tensor(np.zeros(d_m, dtype=np.float64))
        else:
            self.W_g = None
            self.b_g = None

        self.last_gate_values: np.ndarray | None = None

    @classmethod
    def sigmoid(cls, x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def forward(
        self,
        x_attn: np.ndarray,
        x_ssm: np.ndarray,
        x_input: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Combines Attention and SSM output tensors.
        x_attn shape: (B, S, d_model)
        x_ssm shape: (B, S, d_model)
        """
        xa = np.asarray(x_attn, dtype=np.float64)
        xs = np.asarray(x_ssm, dtype=np.float64)

        if self.strategy == "residual":
            self.last_gate_values = np.ones_like(xa) * 0.5
            return xa + xs

        elif self.strategy == "weighted":
            self.last_gate_values = np.ones_like(xa) * self.alpha
            return self.alpha * xa + (1.0 - self.alpha) * xs

        elif self.strategy == "learned_gate":
            inp = xa if x_input is None else np.asarray(x_input, dtype=np.float64)
            gate = self.sigmoid(inp @ self.W_g.data + self.b_g.data)
            self.last_gate_values = gate
            return gate * xa + (1.0 - gate) * xs

        else:
            return xa + xs

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass gradient identity fallback."""
        return grad_output

    def parameters(self) -> list[Tensor]:
        if self.W_g is not None and self.b_g is not None:
            return [self.W_g, self.b_g]
        return []
