"""
16B — Grouped-Query Attention (GQA) implementation from first principles.
"""

from typing import Tuple, Union
import numpy as np
from nysi.inference.kv_cache import KVCache
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.layers import Layer, Linear
from nysi.nn.positional import RotaryPositionalEmbedding
from nysi.nn.tensor import Tensor


class GroupedQueryAttention(Layer):
    """
    Grouped-Query Attention (GQA; Ainslie et al., 2023):
    Grouped-Query Attention partitions query heads into groups sharing key and value heads.

    Formulas:
        Q in R^(B x N x H_Q * d_k) -> (B, H_Q, N, d_k)
        K in R^(B x N x H_kv * d_k) -> (B, H_kv, N, d_k)
        V in R^(B x N x H_kv * d_k) -> (B, H_kv, N, d_k)
        Group size G = H_Q / H_kv
        K_expanded = repeat(K, G, axis=head)
        V_expanded = repeat(V, G, axis=head)
        Scores = (Q @ K_expanded^T) / sqrt(d_k)
        Out = Softmax(Scores) @ V_expanded
    """

    def __init__(self, config: AttentionConfig, seed: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.num_query_heads = config.num_query_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim if config.head_dim is not None else self.d_model // self.num_query_heads
        self.group_size = config.group_size
        self.causal = config.causal

        s1 = seed if seed is None else seed
        s2 = seed if seed is None else seed + 1
        s3 = seed if seed is None else seed + 2
        s4 = seed if seed is None else seed + 3

        self.q_proj = Linear(self.d_model, self.num_query_heads * self.head_dim, seed=s1)
        self.k_proj = Linear(self.d_model, self.num_kv_heads * self.head_dim, seed=s2)
        self.v_proj = Linear(self.d_model, self.num_kv_heads * self.head_dim, seed=s3)
        self.out_proj = Linear(self.num_query_heads * self.head_dim, self.d_model, seed=s4)

        if config.use_rope:
            self.rope: RotaryPositionalEmbedding | None = RotaryPositionalEmbedding(dim=self.head_dim)
        else:
            self.rope = None

        self.last_attention_weights: np.ndarray | None = None
        self.last_input: np.ndarray | None = None

    def parameter_count(self) -> int:
        """Returns total trainable parameter count."""
        return sum(p.data.size for p in self.parameters())

    def cache_memory_bytes(self, seq_len: int, bytes_per_elem: int = 4) -> int:
        """Calculates theoretical memory requirement for KV cache."""
        return 2 * seq_len * self.num_kv_heads * self.head_dim * bytes_per_elem

    def forward(
        self,
        input_data: np.ndarray,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> np.ndarray:
        """
        Forward pass for Grouped-Query Attention.
        """
        x = np.asarray(input_data, dtype=np.float64)
        self.last_input = x
        was_2d = (x.ndim == 2)
        if was_2d:
            x = x[np.newaxis, :, :]

        B, N, _ = x.shape

        # Projections
        q = self.q_proj.forward(x).reshape(B, N, self.num_query_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_proj.forward(x).reshape(B, N, self.num_kv_heads, self.head_dim).swapaxes(1, 2)
        v = self.v_proj.forward(x).reshape(B, N, self.num_kv_heads, self.head_dim).swapaxes(1, 2)

        if self.rope is not None:
            q = self.rope.forward(q, start_pos=start_pos)
            k = self.rope.forward(k, start_pos=start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)

        # Expand KV heads to match Q heads along head dimension
        if self.group_size > 1:
            k_exp = np.repeat(k, self.group_size, axis=1)
            v_exp = np.repeat(v, self.group_size, axis=1)
        else:
            k_exp, v_exp = k, v

        scale = 1.0 / np.sqrt(self.head_dim)
        scores = np.matmul(q, k_exp.swapaxes(-2, -1)) * scale

        N_kv = k_exp.shape[-2]
        if self.causal and N > 1:
            causal_mask = np.triu(np.ones((N, N_kv), dtype=bool), k=N_kv - N + 1)
            scores = np.where(causal_mask[np.newaxis, np.newaxis, :, :], -1e9, scores)

        # Softmax
        scores_shifted = scores - np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores_shifted)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        self.last_attention_weights = attn_weights

        output = np.matmul(attn_weights, v_exp)  # (B, H_Q, N, d_k)
        output = output.swapaxes(1, 2).reshape(B, N, self.num_query_heads * self.head_dim)

        out = self.out_proj.forward(output)
        return out[0] if was_2d else out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass for Grouped-Query Attention."""
        grad = np.asarray(grad_output, dtype=np.float64)
        if self.last_input is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        d_output = self.out_proj.backward(grad)
        dx_q = self.q_proj.backward(self.last_input)
        return dx_q

    def parameters(self) -> list[Tensor]:
        return self.q_proj.parameters() + self.k_proj.parameters() + self.v_proj.parameters() + self.out_proj.parameters()
