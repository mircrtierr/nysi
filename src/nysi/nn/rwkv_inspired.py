"""
19G — Educational RWKV-inspired Recurrent Sequence Mechanism (RWKVInspiredRecurrence).
Linear-time O(N) sequence mechanism replacing quadratic self-attention.
"""

from typing import Tuple
import numpy as np
from nysi.nn.ssm_config import StateSpaceConfig


class RWKVInspiredRecurrence:
    """
    Educational RWKV-inspired linear-time recurrent attention alternative.
    """

    def __init__(self, config: StateSpaceConfig | None = None, seed: int = 42) -> None:
        self.config = config if config is not None else StateSpaceConfig()
        np.random.seed(seed)

        d_m = self.config.d_model

        # Linear projections for Key, Value, Receptance, Output
        self.W_k = np.random.randn(d_m, d_m) * 0.1
        self.W_v = np.random.randn(d_m, d_m) * 0.1
        self.W_r = np.random.randn(d_m, d_m) * 0.1
        self.W_o = np.random.randn(d_m, d_m) * 0.1

        # Time decay parameter (d_m,)
        self.W_w = np.random.randn(d_m) * 0.1

        # Recurrent state accumulators: a_t (B, d_m), b_t (B, d_m)
        self.state_a: np.ndarray | None = None
        self.state_b: np.ndarray | None = None

    @classmethod
    def sigmoid(cls, x: np.ndarray) -> np.ndarray:
        """Numerically stable sigmoid function."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    def reset_state(self, batch_size: int = 1) -> None:
        """Resets recurrent state accumulators a_t and b_t."""
        self.state_a = np.zeros((batch_size, self.config.d_model), dtype=np.float64)
        self.state_b = np.zeros((batch_size, self.config.d_model), dtype=np.float64)

    def step(self, u_t: np.ndarray) -> np.ndarray:
        """
        Executes single-step RWKV recurrent update.
        u_t shape: (B, d_model)
        Output shape: (B, d_model)
        """
        u = np.asarray(u_t, dtype=np.float64)
        if u.ndim == 1:
            u = u[np.newaxis, :]
        B_size, d_m = u.shape

        if self.state_a is None or self.state_a.shape[0] != B_size:
            self.reset_state(batch_size=B_size)

        k_t = u @ self.W_k
        v_t = u @ self.W_v
        r_t = self.sigmoid(u @ self.W_r)

        decay = np.exp(-np.log1p(np.exp(self.W_w)))  # exp(-softplus(W_w))
        exp_k = np.exp(np.clip(k_t, -10, 10))

        # Update accumulators
        self.state_a = decay * self.state_a + exp_k * v_t
        self.state_b = decay * self.state_b + exp_k

        wkv_t = self.state_a / (self.state_b + 1e-12)
        y_t = (r_t * wkv_t) @ self.W_o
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
