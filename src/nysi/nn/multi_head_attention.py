"""
Multi-Head Self-Attention Layer implementation from first principles with optional KV-cache support.
"""

from typing import Any, Tuple, Union
import numpy as np
from nysi.nn.layers import Layer, Linear
from nysi.nn.tensor import Tensor


class MultiHeadSelfAttention(Layer):
    """
    Multi-Head Self-Attention Layer with KV-Cache Support:

    Mathematical Architecture:
        For input X in R^(B x N x d_model) and h attention heads (where d_head = d_model / h):
            Q_full = X * W_Q + b_Q  -> split into h heads Q_i in R^(B x h x N x d_head)
            K_full = X * W_K + b_K  -> split into h heads K_i in R^(B x h x N x d_head)
            V_full = X * W_V + b_V  -> split into h heads V_i in R^(B x h x N x d_head)

        With KV-Cache (if use_cache=True):
            K_full, V_full = cache.update(layer_idx, K_new, V_new)

        Scaled Dot-Product Attention:
            Scores_i = (Q_i * K_full_i^T) / sqrt(d_head)
            A_i = Softmax(Scores_i_masked)
            head_i = A_i * V_full_i

            H_concat = Concat(head_1, ..., head_h) in R^(B x N x d_model)
            Output = H_concat * W_O + b_O

    Trainable Parameters:
        W_Q, b_Q, W_K, b_K, W_V, b_V, W_O, b_O
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        causal: bool = False,
        seed: int | None = None,
    ) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.causal = causal

        seed_q = seed if seed is None else seed
        seed_k = seed if seed is None else seed + 1
        seed_v = seed if seed is None else seed + 2
        seed_o = seed if seed is None else seed + 3

        self.q_proj = Linear(d_model, d_model, seed=seed_q)
        self.k_proj = Linear(d_model, d_model, seed=seed_k)
        self.v_proj = Linear(d_model, d_model, seed=seed_v)
        self.o_proj = Linear(d_model, d_model, seed=seed_o)

        self.last_input: np.ndarray | None = None
        self.last_was_2d: bool = False
        self.last_Q: np.ndarray | None = None
        self.last_K: np.ndarray | None = None
        self.last_V: np.ndarray | None = None
        self.last_attention_weights: np.ndarray | None = None
        self.last_O_concat: np.ndarray | None = None

    @property
    def attention_weights(self) -> np.ndarray | None:
        """Returns per-head attention weights matrix from the last forward pass."""
        if self.last_attention_weights is None:
            return None
        if self.last_was_2d:
            return self.last_attention_weights[0]  # Shape: (num_heads, N_new, S_full)
        return self.last_attention_weights  # Shape: (batch_size, num_heads, N_new, S_full)

    def forward(
        self,
        input_data: np.ndarray,
        return_attention: bool = False,
        kv_cache: Any = None,
        layer_idx: int = 0,
        use_cache: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Forward pass for Multi-Head Self-Attention with optional KV-cache support.

        Supports Shapes:
            2D: (sequence_length, d_model) -> Output: (sequence_length, d_model)
            3D: (batch_size, sequence_length, d_model) -> Output: (batch_size, sequence_length, d_model)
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
        B, N_new, D = X_3d.shape
        H = self.num_heads
        d_head = self.d_head

        # Step 1: Linear projections Q, K_new, V_new for incoming tokens
        Q_full = self.q_proj.forward(X_3d)      # (B, N_new, D)
        K_new_full = self.k_proj.forward(X_3d)  # (B, N_new, D)
        V_new_full = self.v_proj.forward(X_3d)  # (B, N_new, D)

        # Step 2: Reshape and transpose into per-head tensors (B, H, N_new, d_head)
        Q = np.transpose(Q_full.reshape(B, N_new, H, d_head), (0, 2, 1, 3))
        K_new = np.transpose(K_new_full.reshape(B, N_new, H, d_head), (0, 2, 1, 3))
        V_new = np.transpose(V_new_full.reshape(B, N_new, H, d_head), (0, 2, 1, 3))

        # Step 3: KV-Cache Retrieval & Update
        if use_cache and kv_cache is not None:
            K, V = kv_cache.update(layer_idx, K_new, V_new)
        else:
            K, V = K_new, V_new

        S_full = K.shape[-2]  # Total cached/full sequence length

        # Step 4: Scaled dot-product scores per head Q_i * K_full_i^T / sqrt(d_head)
        scale = 1.0 / np.sqrt(d_head)
        scores = np.matmul(Q, np.swapaxes(K, -1, -2)) * scale  # (B, H, N_new, S_full)

        # Step 5: Causal masking
        scores_masked = scores.copy()
        if self.causal:
            offset = S_full - N_new
            row_indices = np.arange(N_new)[:, None] + offset
            col_indices = np.arange(S_full)[None, :]
            causal_mask = col_indices > row_indices
            scores_masked[:, :, causal_mask] = -1e9

        # Step 6: Numerically stable row-wise Softmax per head
        max_scores = np.max(scores_masked, axis=-1, keepdims=True)
        exp_scores = np.exp(scores_masked - max_scores)
        A = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)  # (B, H, N_new, S_full)

        # Step 7: Weighted Value aggregation per head and concatenation
        O_heads = np.matmul(A, V)  # (B, H, N_new, d_head)
        O_concat = np.transpose(O_heads, (0, 2, 1, 3)).reshape(B, N_new, D)  # (B, N_new, D)

        # Step 8: Output Linear Projection
        Y_3d = self.o_proj.forward(O_concat)  # (B, N_new, D)

        # Cache states for backward pass and inspection
        self.last_input = X_3d
        self.last_was_2d = was_2d
        self.last_Q = Q
        self.last_K = K
        self.last_V = V
        self.last_attention_weights = A
        self.last_O_concat = O_concat

        output = Y_3d[0] if was_2d else Y_3d
        attn = A[0] if was_2d else A

        if return_attention:
            return output, attn
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass implementing chain-rule gradients for:
        W_Q, b_Q, W_K, b_K, W_V, b_V, W_O, b_O, and input dL/dX.
        """
        if (
            self.last_input is None
            or self.last_Q is None
            or self.last_K is None
            or self.last_V is None
            or self.last_attention_weights is None
            or self.last_O_concat is None
        ):
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad_Y = np.asarray(grad_output, dtype=np.float64)
        if self.last_was_2d and grad_Y.ndim == 2:
            grad_Y_3d = grad_Y[np.newaxis, :, :]
        else:
            grad_Y_3d = grad_Y

        B, N, D = self.last_input.shape
        H = self.num_heads
        d_head = self.d_head
        scale = 1.0 / np.sqrt(d_head)

        # 1. Output Projection Backward
        grad_O_concat = self.o_proj.backward(grad_Y_3d)  # (B, N, D)

        # 2. Reshape and Transpose to per-head gradients (B, H, N, d_head)
        grad_O_heads = np.transpose(grad_O_concat.reshape(B, N, H, d_head), (0, 2, 1, 3))

        A = self.last_attention_weights  # (B, H, N, S)
        V = self.last_V                  # (B, H, S, d_head)
        Q = self.last_Q                  # (B, H, N, d_head)
        K = self.last_K                  # (B, H, S, d_head)

        # 3. Gradients w.r.t. V and A per head
        grad_V = np.matmul(np.swapaxes(A, -1, -2), grad_O_heads)  # (B, H, S, d_head)
        grad_A = np.matmul(grad_O_heads, np.swapaxes(V, -1, -2))  # (B, H, N, S)

        # 4. Softmax Jacobian-Vector product per head
        sum_grad_A = np.sum(grad_A * A, axis=-1, keepdims=True)
        grad_S = A * (grad_A - sum_grad_A)  # (B, H, N, S)

        # 5. Gradients w.r.t. Q and K per head
        grad_S_scaled = grad_S * scale
        grad_Q = np.matmul(grad_S_scaled, K)  # (B, H, N, d_head)
        grad_K = np.matmul(np.swapaxes(grad_S_scaled, -1, -2), Q)  # (B, H, S, d_head)

        # 6. Combine per-head gradients back into (B, N, D)
        grad_Q_full = np.transpose(grad_Q, (0, 2, 1, 3)).reshape(B, N, D)
        grad_K_full = np.transpose(grad_K[:, :, :N, :], (0, 2, 1, 3)).reshape(B, N, D)
        grad_V_full = np.transpose(grad_V[:, :, :N, :], (0, 2, 1, 3)).reshape(B, N, D)

        # 7. Backpropagate into linear Q, K, V projections
        grad_X_Q = self.q_proj.backward(grad_Q_full)
        grad_X_K = self.k_proj.backward(grad_K_full)
        grad_X_V = self.v_proj.backward(grad_V_full)

        # 8. Total input gradient dL/dX
        grad_X_3d = grad_X_Q + grad_X_K + grad_X_V

        if self.last_was_2d:
            return grad_X_3d[0]
        return grad_X_3d

    def parameters(self) -> list[Tensor]:
        """Exposes trainable parameters for Q, K, V, and O linear projections."""
        return (
            self.q_proj.parameters()
            + self.k_proj.parameters()
            + self.v_proj.parameters()
            + self.o_proj.parameters()
        )
