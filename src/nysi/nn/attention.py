"""
Scaled Dot-Product Self-Attention Layer implementation from first principles.
"""

from typing import Tuple, Union
import numpy as np
from nysi.nn.layers import Layer, Linear
from nysi.nn.tensor import Tensor


class ScaledDotProductAttention(Layer):
    """
    Scaled Dot-Product Self-Attention Layer:

    Mathematical Equations:
        Q = X * W_Q + b_Q
        K = X * W_K + b_K
        V = X * W_V + b_V

        Scores = (Q * K^T) / sqrt(d_k)
        Attention_Weights (A) = Softmax(Scores_masked)
        Output = A * V

    Causal Masking:
        If causal=True, scores[i, j] = -1e9 for j > i prior to Softmax,
        ensuring token i can only attend to positions <= i.
    """

    def __init__(
        self,
        d_model: int,
        d_k: int | None = None,
        seed: int | None = None,
        causal: bool = False,
    ) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")

        self.d_model = d_model
        self.d_k = d_k if d_k is not None else d_model
        self.causal = causal

        seed_q = seed if seed is None else seed
        seed_k = seed if seed is None else seed + 1
        seed_v = seed if seed is None else seed + 2

        self.q_proj = Linear(d_model, self.d_k, seed=seed_q)
        self.k_proj = Linear(d_model, self.d_k, seed=seed_k)
        self.v_proj = Linear(d_model, self.d_k, seed=seed_v)

        self.last_input: np.ndarray | None = None
        self.last_was_2d: bool = False
        self.last_Q: np.ndarray | None = None
        self.last_K: np.ndarray | None = None
        self.last_V: np.ndarray | None = None
        self.last_scores: np.ndarray | None = None
        self.last_attention_weights: np.ndarray | None = None

    @property
    def attention_weights(self) -> np.ndarray | None:
        """Returns inspectable attention weights matrix from the last forward pass."""
        if self.last_attention_weights is None:
            return None
        if self.last_was_2d:
            return self.last_attention_weights[0]
        return self.last_attention_weights

    def forward(
        self,
        input_data: np.ndarray,
        return_attention: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Forward pass for Scaled Dot-Product Self-Attention.

        Supports Shapes:
            2D: (sequence_length, d_model) -> Output: (sequence_length, d_k)
            3D: (batch_size, sequence_length, d_model) -> Output: (batch_size, sequence_length, d_k)

        Returns:
            Output array or tuple (output_array, attention_weights_array) if return_attention=True.
        """
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"Input dimension {x.shape[-1]} does not match d_model={self.d_model}"
            )

        was_2d = x.ndim == 2
        X_3d = x[np.newaxis, :, :] if was_2d else x
        B, N, D = X_3d.shape

        # Step 1: Linear Projections for Q, K, V
        Q = self.q_proj.forward(X_3d)  # (B, N, d_k)
        K = self.k_proj.forward(X_3d)  # (B, N, d_k)
        V = self.v_proj.forward(X_3d)  # (B, N, d_k)

        # Step 2: Compute scaled dot-product attention scores QK^T / sqrt(d_k)
        scale = 1.0 / np.sqrt(self.d_k)
        scores = np.matmul(Q, np.swapaxes(K, -1, -2)) * scale  # (B, N, N)

        # Step 3: Causal Masking (if enabled)
        scores_masked = scores.copy()
        if self.causal:
            causal_mask = np.triu(np.ones((N, N), dtype=bool), k=1)
            scores_masked[:, causal_mask] = -1e9

        # Step 4: Numerically stable row-wise Softmax to compute attention weights A
        max_scores = np.max(scores_masked, axis=-1, keepdims=True)
        exp_scores = np.exp(scores_masked - max_scores)
        A = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)  # (B, N, N)

        # Step 5: Weighted Value aggregation Output = A * V
        O = np.matmul(A, V)  # (B, N, d_k)

        # Cache states for backward pass and inspection
        self.last_input = X_3d
        self.last_was_2d = was_2d
        self.last_Q = Q
        self.last_K = K
        self.last_V = V
        self.last_scores = scores_masked
        self.last_attention_weights = A

        output = O[0] if was_2d else O
        attn = A[0] if was_2d else A

        if return_attention:
            return output, attn
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass implementing chain rule gradients for:
        W_Q, b_Q, W_K, b_K, W_V, b_V, and dL/dX.
        """
        if (
            self.last_input is None
            or self.last_Q is None
            or self.last_K is None
            or self.last_V is None
            or self.last_attention_weights is None
        ):
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad_O = np.asarray(grad_output, dtype=np.float64)
        if self.last_was_2d and grad_O.ndim == 2:
            grad_O_3d = grad_O[np.newaxis, :, :]
        else:
            grad_O_3d = grad_O

        A = self.last_attention_weights
        V = self.last_V
        Q = self.last_Q
        K = self.last_K
        scale = 1.0 / np.sqrt(self.d_k)

        # 1. Gradients with respect to V and A
        # O = A * V -> dL/dV = A^T * grad_O, dL/dA = grad_O * V^T
        grad_V = np.matmul(np.swapaxes(A, -1, -2), grad_O_3d)
        grad_A = np.matmul(grad_O_3d, np.swapaxes(V, -1, -2))

        # 2. Softmax Jacobian-Vector product
        # dL/dS = A * (dL/dA - sum(dL/dA * A))
        sum_grad_A = np.sum(grad_A * A, axis=-1, keepdims=True)
        grad_S = A * (grad_A - sum_grad_A)

        # 3. Gradients with respect to Q and K
        # S = scale * (Q * K^T)
        grad_S_scaled = grad_S * scale
        grad_Q = np.matmul(grad_S_scaled, K)
        grad_K = np.matmul(np.swapaxes(grad_S_scaled, -1, -2), Q)

        # 4. Backpropagate into linear projections
        grad_X_Q = self.q_proj.backward(grad_Q)
        grad_X_K = self.k_proj.backward(grad_K)
        grad_X_V = self.v_proj.backward(grad_V)

        # 5. Total input gradient dL/dX = dL/dX_Q + dL/dX_K + dL/dX_V
        grad_X_3d = grad_X_Q + grad_X_K + grad_X_V

        if self.last_was_2d:
            return grad_X_3d[0]
        return grad_X_3d

    def parameters(self) -> list[Tensor]:
        """Exposes trainable parameter tensors for Q, K, and V linear projections."""
        return self.q_proj.parameters() + self.k_proj.parameters() + self.v_proj.parameters()
