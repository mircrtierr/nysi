"""
KV Cache implementation supporting MHA, GQA, and MQA layouts.
"""

from typing import Any
import numpy as np


class KVCache:
    """
    Key-Value Cache for Transformer Inference supporting Multi-Head (MHA),
    Grouped-Query (GQA), and Multi-Query (MQA) Attention layouts.

    Shapes for Layer l:
        K_cache: (batch_size, num_kv_heads, sequence_length, head_dim)
        V_cache: (batch_size, num_kv_heads, sequence_length, head_dim)
    """

    def __init__(
        self,
        num_layers: int,
        max_length: int = 2048,
        num_query_heads: int = 16,
        num_kv_heads: int = 16,
        head_dim: int = 64,
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")

        self.num_layers = num_layers
        self.max_capacity = max_length
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.k_cache: list[np.ndarray | None] = [None] * num_layers
        self.v_cache: list[np.ndarray | None] = [None] * num_layers

    def __len__(self) -> int:
        """Returns total number of transformer layers in cache."""
        return self.num_layers

    def get_seq_len(self, layer_idx: int = 0) -> int:
        """Returns cached sequence length for specified layer index."""
        if 0 <= layer_idx < self.num_layers and self.k_cache[layer_idx] is not None:
            return self.k_cache[layer_idx].shape[-2]
        return 0

    @property
    def current_length(self) -> int:
        """Returns active cached sequence length."""
        return self.get_seq_len(0)

    def update(
        self,
        layer_idx: int,
        k_new: np.ndarray,
        v_new: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Appends new key and value projections along the sequence length dimension (axis=-2).
        """
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

        k_arr = np.asarray(k_new, dtype=np.float64)
        v_arr = np.asarray(v_new, dtype=np.float64)

        if self.k_cache[layer_idx] is None or self.v_cache[layer_idx] is None:
            self.k_cache[layer_idx] = k_arr.copy()
            self.v_cache[layer_idx] = v_arr.copy()
        else:
            self.k_cache[layer_idx] = np.concatenate([self.k_cache[layer_idx], k_arr], axis=-2)
            self.v_cache[layer_idx] = np.concatenate([self.v_cache[layer_idx], v_arr], axis=-2)

        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def retrieve(self, layer_idx: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Returns cached (K, V) tuple for specified layer index."""
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def cache_memory_bytes(self, bytes_per_elem: int = 4) -> int:
        """
        Calculates theoretical KV cache memory requirement:
            M_KV = 2 * num_layers * num_kv_heads * current_length * head_dim * bytes_per_elem
        """
        curr_len = self.current_length
        return 2 * self.num_layers * self.num_kv_heads * curr_len * self.head_dim * bytes_per_elem

    def reset(self) -> None:
        """Resets all cached K and V states across all layers."""
        self.k_cache = [None] * self.num_layers
        self.v_cache = [None] * self.num_layers
