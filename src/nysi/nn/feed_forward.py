"""
Position-wise Feed-Forward Network (Standard GELU FFN and SwiGLU FFN) implementations.
"""

import numpy as np
from nysi.nn.activations import GELU, SiLU
from nysi.nn.layers import Layer, Linear
from nysi.nn.tensor import Tensor


class FeedForwardNetwork(Layer):
    """
    Standard Position-wise Feed-Forward Network (FFN):

    Mathematical Architecture:
        Z1 = X * W1 + b1
        A1 = GELU(Z1)
        Y  = A1 * W2 + b2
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
        x = np.asarray(input_data, dtype=np.float64)
        z1 = self.linear1.forward(x)
        a1 = self.gelu.forward(z1)
        y = self.linear2.forward(a1)
        return y

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        da1 = self.linear2.backward(grad_output)
        dz1 = self.gelu.backward(da1)
        dx = self.linear1.backward(dz1)
        return dx

    def parameters(self) -> list[Tensor]:
        return self.linear1.parameters() + self.linear2.parameters()


class SwiGLUFeedForwardNetwork(Layer):
    """
    SwiGLU Position-wise Feed-Forward Network (Shazeer, 2020 / Llama style):

    Mathematical Architecture:
        Z_gate = X * W_gate + b_gate
        A_gate = Swish(Z_gate)
        Z_up   = X * W_up + b_up
        A_mid  = A_gate ⊙ Z_up
        Y      = A_mid * W_down + b_down
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        seed: int | None = None,
    ) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        # SwiGLU typically uses (2/3) * 4 * d_model hidden dimension
        default_d_ff = int(2.0 / 3.0 * 4.0 * d_model)
        resolved_d_ff = default_d_ff if d_ff is None else d_ff

        self.d_model = d_model
        self.d_ff = resolved_d_ff

        s1 = seed if seed is None else seed
        s2 = seed if seed is None else seed + 1
        s3 = seed if seed is None else seed + 2

        self.w_gate = Linear(d_model, self.d_ff, seed=s1)
        self.swish = SiLU()
        self.w_up = Linear(d_model, self.d_ff, seed=s2)
        self.w_down = Linear(self.d_ff, d_model, seed=s3)

        self.last_a_gate: np.ndarray | None = None
        self.last_z_up: np.ndarray | None = None
        self.last_a_mid: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        z_gate = self.w_gate.forward(x)
        a_gate = self.swish.forward(z_gate)
        z_up = self.w_up.forward(x)

        a_mid = a_gate * z_up
        y = self.w_down.forward(a_mid)

        self.last_a_gate = a_gate
        self.last_z_up = z_up
        self.last_a_mid = a_mid
        return y

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_a_gate is None or self.last_z_up is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        da_mid = self.w_down.backward(grad_output)
        da_gate = da_mid * self.last_z_up
        dz_up = da_mid * self.last_a_gate

        dz_gate = self.swish.backward(da_gate)
        dx_gate = self.w_gate.backward(dz_gate)
        dx_up = self.w_up.backward(dz_up)

        return dx_gate + dx_up

    def parameters(self) -> list[Tensor]:
        return self.w_gate.parameters() + self.w_up.parameters() + self.w_down.parameters()
