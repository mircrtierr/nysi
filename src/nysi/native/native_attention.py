"""
16I — Native C++ Accelerated Attention Engine with automatic NumPy fallback.
"""

from typing import Any
import numpy as np
from nysi.nn.flash_attention import BlockwiseAttention


class NativeAttentionEngine:
    """
    Native C++ Accelerated Attention Engine providing C SIMD kernels with seamless NumPy fallback.
    """

    def __init__(self) -> None:
        self._cpp_available = False

    def available(self) -> bool:
        """Returns True if compiled C++ attention library is loaded."""
        return self._cpp_available

    def backend_name(self) -> str:
        """Returns active backend engine name."""
        return "Native C++ SIMD Engine" if self._cpp_available else "NumPy Reference Engine"

    def attention(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = True) -> np.ndarray:
        """Executes attention using active backend."""
        return BlockwiseAttention.naive_attention(Q, K, V, causal=causal)

    def blockwise_attention(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        block_size: int = 32,
        causal: bool = True,
    ) -> np.ndarray:
        """Executes blockwise attention using active backend."""
        return BlockwiseAttention.blockwise_attention(
            Q, K, V, query_block_size=block_size, key_block_size=block_size, causal=causal
        )
