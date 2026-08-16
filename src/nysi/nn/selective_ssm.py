"""
19D, 19E & 19F — Mamba-inspired Selective State-Space Mechanism (SelectiveStateSpace).
Formulation:
    delta_t = softplus(u_t @ W_delta)
    B_t = u_t @ W_B
    C_t = u_t @ W_C
    A_bar_t = exp(delta_t * A)
    h_t = A_bar_t * h_{t-1} + delta_t * B_t * u_t
    y_t = sum(C_t * h_t) + D * u_t
"""

from typing import Tuple
import numpy as np
from nysi.nn.ssm_config import StateSpaceConfig


class SelectiveStateSpace:
    """
    Mamba-inspired Selective State-Space Model with learned input-dependent parameters.
    """

    def __init__(self, config: StateSpaceConfig | None = None, seed: int = 42) -> None:
        self.config = config if config is not None else StateSpaceConfig()
        np.random.seed(seed)

        d_m = self.config.d_model
        d_s = self.config.d_state

        # Base A matrix (d_m, d_s)
        self.A = -0.5 * np.ones((d_m, d_s), dtype=np.float64)

        # Learned projections for delta, B, C
        self.W_delta = np.random.randn(d_m, d_m) * 0.1
        self.W_B = np.random.randn(d_m, d_s) * 0.1
        self.W_C = np.random.randn(d_m, d_s) * 0.1
        self.D = np.random.randn(d_m) * 0.01

        # Recurrent state h_t (B, d_m, d_s)
        self.state: np.ndarray | None = None

    @classmethod
    def softplus(cls, x: np.ndarray) -> np.ndarray:
        """Numerically stable softplus(x) = log(1 + exp(x))."""
        return np.where(x > 20, x, np.log1p(np.exp(np.clip(x, -20, 20))))

    def reset_state(self, batch_size: int = 1) -> None:
        """Resets hidden state h_t to zeros."""
        self.state = np.zeros((batch_size, self.config.d_model, self.config.d_state), dtype=np.float64)

    def step(self, u_t: np.ndarray) -> np.ndarray:
        """
        Executes single-step selective forward pass.
        u_t shape: (B, d_model)
        Output shape: (B, d_model)
        """
        u = np.asarray(u_t, dtype=np.float64)
        if u.ndim == 1:
            u = u[np.newaxis, :]
        B_size, d_m = u.shape

        if self.state is None or self.state.shape[0] != B_size:
            self.reset_state(batch_size=B_size)

        # Compute input-dependent delta, B_t, C_t
        delta_t = self.softplus(u @ self.W_delta)  # (B, d_m)
        B_t = u @ self.W_B                          # (B, d_s)
        C_t = u @ self.W_C                          # (B, d_s)

        y_t = np.zeros((B_size, d_m), dtype=np.float64)

        for b in range(B_size):
            # Compute A_bar per feature channel: (d_m, d_s)
            delta_b = delta_t[b, :, np.newaxis]
            A_bar_b = np.exp(delta_b * self.A)
            B_b = B_t[b, np.newaxis, :]

            # Update state h_t: (d_m, d_s)
            self.state[b] = A_bar_b * self.state[b] + delta_b * B_b * u[b, :, np.newaxis]

            # Compute output y_t: (d_m,)
            C_b = C_t[b, np.newaxis, :]
            y_t[b] = np.sum(C_b * self.state[b], axis=-1) + self.D * u[b]

        return y_t

    def forward(self, u_sequence: np.ndarray) -> np.ndarray:
        """
        Executes sequence forward pass across sequence length S.
        Input u_sequence shape: (B, S, d_model)
        Output y_sequence shape: (B, S, d_model)
        """
        u_seq = np.asarray(u_sequence, dtype=np.float64)
        if u_seq.ndim == 2:
            u_seq = u_seq[np.newaxis, ...]

        B_size, S, d_m = u_seq.shape
        self.reset_state(batch_size=B_size)

        y_out = np.zeros((B_size, S, d_m), dtype=np.float64)
        for s in range(S):
            y_out[:, s, :] = self.step(u_seq[:, s, :])

        return y_out
