"""
19B & 19C — Discrete Linear State Space Model (SSM) from first principles.
Formulation:
    x_t = A_bar * x_{t-1} + B_bar * u_t
    y_t = C * x_t + D * u_t
"""

from typing import Tuple
import numpy as np
from nysi.nn.ssm_config import StateSpaceConfig


class StateSpaceModel:
    """
    Discrete Linear State Space Model with deterministic initialization and stateful inference.
    """

    def __init__(self, config: StateSpaceConfig | None = None, seed: int = 42) -> None:
        self.config = config if config is not None else StateSpaceConfig()
        np.random.seed(seed)

        # Continuous-time state transition matrix A (d_state, d_state)
        # Initialized with negative diagonal for stability
        self.A = -0.5 * np.eye(self.config.d_state, dtype=np.float64)
        
        # Projection matrices
        self.B = np.random.randn(self.config.d_state, self.config.d_in) * 0.1
        self.C = np.random.randn(self.config.d_out, self.config.d_state) * 0.1
        self.D = np.random.randn(self.config.d_out, self.config.d_in) * 0.01

        # Fixed discretization step delta
        self.delta = (self.config.dt_min + self.config.dt_max) / 2.0

        # Precompute discrete state matrices: A_bar = exp(delta * A), B_bar = delta * B
        self.A_bar = np.exp(self.delta * self.A)
        self.B_bar = self.delta * self.B

        # Recurrent state x_t (B, d_state)
        self.state: np.ndarray | None = None

    def reset_state(self, batch_size: int = 1) -> None:
        """Resets recurrent hidden state x_t to zeros."""
        self.state = np.zeros((batch_size, self.config.d_state), dtype=np.float64)

    def step(self, u_t: np.ndarray) -> np.ndarray:
        """
        Executes a single-step recurrent forward pass:
            x_t = A_bar * x_{t-1} + B_bar * u_t
            y_t = C * x_t + D * u_t
        Input u_t shape: (B, d_in)
        Output y_t shape: (B, d_out)
        """
        u = np.asarray(u_t, dtype=np.float64)
        if u.ndim == 1:
            u = u[np.newaxis, :]
        B_size = u.shape[0]

        if self.state is None or self.state.shape[0] != B_size:
            self.reset_state(batch_size=B_size)

        # x_t = x_{t-1} @ A_bar.T + u_t @ B_bar.T
        self.state = self.state @ self.A_bar.T + u @ self.B_bar.T

        # y_t = x_t @ C.T + u_t @ D.T
        y_t = self.state @ self.C.T + u @ self.D.T
        return y_t

    def forward(self, u_sequence: np.ndarray) -> np.ndarray:
        """
        Executes sequence forward pass across sequence length S.
        Input u_sequence shape: (B, S, d_in)
        Output y_sequence shape: (B, S, d_out)
        """
        u_seq = np.asarray(u_sequence, dtype=np.float64)
        if u_seq.ndim == 2:
            u_seq = u_seq[np.newaxis, ...]

        B_size, S, _ = u_seq.shape
        self.reset_state(batch_size=B_size)

        y_out = np.zeros((B_size, S, self.config.d_out), dtype=np.float64)
        for s in range(S):
            y_out[:, s, :] = self.step(u_seq[:, s, :])

        return y_out
