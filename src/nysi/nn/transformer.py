"""
Pre-LayerNorm Transformer Block implementation from first principles with KV-cache support.
"""

from typing import Any
import numpy as np
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.nn.layers import Layer
from nysi.nn.multi_head_attention import MultiHeadSelfAttention
from nysi.nn.normalization import LayerNorm
from nysi.nn.tensor import Tensor


class TransformerBlock(Layer):
    """
    Pre-LayerNorm Transformer Block with KV-Cache Support:

    Architecture Flow:
        Input X
           │
           ▼
      LayerNorm₁
           │
           ▼
  Multi-Head Attention (with optional KV-Cache)
           │
           ▼
  Attention Residual: X₁ = X + Attention(LN₁(X))
           │
           ▼
      LayerNorm₂
           │
           ▼
  Feed-Forward Network
           │
           ▼
  FFN Residual: Y = X₁ + FFN(LN₂(X₁))
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        causal: bool = True,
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

        default_d_ff = 4 * d_model
        resolved_d_ff = default_d_ff if d_ff is None else d_ff

        if resolved_d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {resolved_d_ff}")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = resolved_d_ff
        self.causal = causal

        seed_attn = seed if seed is None else seed
        seed_ffn = seed if seed is None else seed + 1

        self.norm1 = LayerNorm(normalized_shape=d_model)
        self.attention = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            causal=causal,
            seed=seed_attn,
        )
        self.norm2 = LayerNorm(normalized_shape=d_model)
        self.ffn = FeedForwardNetwork(
            d_model=d_model,
            d_ff=resolved_d_ff,
            seed=seed_ffn,
        )

    def forward(
        self,
        input_data: np.ndarray,
        kv_cache: Any = None,
        layer_idx: int = 0,
        use_cache: bool = False,
    ) -> np.ndarray:
        """
        Forward pass for Pre-LayerNorm Transformer Block with optional KV-cache support.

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

        # 1. Sub-Layer 1: Pre-LN Attention (with optional KV-Cache) + Residual 1
        norm1_out = self.norm1.forward(x)
        attn_out = self.attention.forward(
            norm1_out,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            use_cache=use_cache,
        )
        x1 = x + attn_out  # Residual Connection 1

        # 2. Sub-Layer 2: Pre-LN Feed-Forward + Residual 2
        norm2_out = self.norm2.forward(x1)
        ffn_out = self.ffn.forward(norm2_out)
        y = x1 + ffn_out   # Residual Connection 2

        return y

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass propagating gradients through both sublayers
        and combining parallel residual gradient paths.
        """
        dy = np.asarray(grad_output, dtype=np.float64)

        # 1. Backward through Sub-Layer 2 (FFN + Residual 2)
        grad_ffn_out = dy
        grad_norm2_out = self.ffn.backward(grad_ffn_out)
        grad_x1_norm = self.norm2.backward(grad_norm2_out)
        grad_x1 = dy + grad_x1_norm  # Residual 2 gradient split

        # 2. Backward through Sub-Layer 1 (Attention + Residual 1)
        grad_attn_out = grad_x1
        grad_norm1_out = self.attention.backward(grad_attn_out)
        grad_x_norm = self.norm1.backward(grad_norm1_out)
        grad_x = grad_x1 + grad_x_norm  # Residual 1 gradient split

        return grad_x

    def parameters(self) -> list[Tensor]:
        """Exposes all trainable parameter Tensors from norm1, attention, norm2, and ffn."""
        return (
            self.norm1.parameters()
            + self.attention.parameters()
            + self.norm2.parameters()
            + self.ffn.parameters()
        )
