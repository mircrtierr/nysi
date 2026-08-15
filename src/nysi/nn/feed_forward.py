"""
Position-wise Feed-Forward Network (FFN) implementation from first principles.
"""

import numpy as np
from nysi.nn.activations import GELU
from nysi.nn.layers import Layer, Linear
from nysi.nn.tensor import Tensor


class FeedForwardNetwork(Layer):
    """
    Position-wise Feed-Forward Network (FFN):

    Mathematical Architecture:
        Z1 = X * W1 + b1
        A1 = GELU(Z1)
        Y  = A1 * W2 + b2

    Dimensions:
        X  in R^(..., d_model)
        W1 in R^(d_model x d_ff)
        b1 in R^(d_ff)
        W2 in R^(d_ff x d_model)
        b2 in R^(d_model)

        Output Y in R^(..., d_model) (preserves feature dimension)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        seed: int | None = None,
    ) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        default_d_ff = 4 * d_model
        resolved_d_ff = default_d_ff if d_ff is None else d_ff

        if resolved_d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {resolved_d_ff}")

        self.d_model = d_model
        self.d_ff = resolved_d_ff

        seed1 = seed if seed is None else seed
        seed2 = seed if seed is None else seed + 1

        self.linear1 = Linear(d_model, self.d_ff, seed=seed1)
        self.gelu = GELU()
        self.linear2 = Linear(self.d_ff, d_model, seed=seed2)

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass for Position-wise Feed-Forward Network.

        Supports Shapes:
            2D: (sequence_length, d_model) -> Output: (sequence_length, d_model)
            3D: (batch_size, sequence_length, d_model) -> Output: (batch_size, sequence_length, d_model)
        """
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Input final dimension {x.shape[-1]} does not match d_model={self.d_model}"
            )

        z1 = self.linear1.forward(x)
        a1 = self.gelu.forward(z1)
        y = self.linear2.forward(a1)
        return y

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass propagating gradients through:
        linear2 -> GELU -> linear1.
        """
        grad_output = np.asarray(grad_output, dtype=np.float64)
        grad_a1 = self.linear2.backward(grad_output)
        grad_z1 = self.gelu.backward(grad_a1)
        grad_x = self.linear1.backward(grad_z1)
        return grad_x

    def parameters(self) -> list[Tensor]:
        """Exposes trainable parameters for linear1 (W1, b1) and linear2 (W2, b2)."""
        return self.linear1.parameters() + self.linear2.parameters()
