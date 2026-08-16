"""
Transformer Stack implementation containing L Pre-LayerNorm Transformer Blocks and a Final LayerNorm.
"""

from typing import Any
import numpy as np
from nysi.nn.layers import Layer
from nysi.nn.normalization import LayerNorm
from nysi.nn.tensor import Tensor
from nysi.nn.transformer import TransformerBlock


class TransformerStack(Layer):
    """
    Transformer Stack with KV-Cache Support:

    Architecture Flow:
        Input X_0
           │
           ▼
    TransformerBlock₁ (layer_idx=0)
           │
           ▼
    TransformerBlock₂ (layer_idx=1)
           │
           ▼
          ...
           │
           ▼
    TransformerBlock_L (layer_idx=L-1)
           │
           ▼
     Final LayerNorm
           │
           ▼
        Output H
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int | None = None,
        causal: bool = True,
        seed: int | None = None,
    ) -> None:
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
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
        self.num_layers = num_layers
        self.d_ff = resolved_d_ff
        self.causal = causal

        self.blocks: list[TransformerBlock] = []
        for l in range(num_layers):
            seed_l = seed if seed is None else seed + l * 10
            block = TransformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=resolved_d_ff,
                causal=causal,
                seed=seed_l,
            )
            self.blocks.append(block)

        self.final_norm = LayerNorm(normalized_shape=d_model)

    def forward(
        self,
        input_data: np.ndarray,
        kv_cache: Any = None,
        use_cache: bool = False,
    ) -> np.ndarray:
        """
        Forward pass through L Transformer blocks and Final LayerNorm with optional KV-cache support.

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

        current_x = x
        for l, block in enumerate(self.blocks):
            current_x = block.forward(
                current_x,
                kv_cache=kv_cache,
                layer_idx=l,
                use_cache=use_cache,
            )

        h = self.final_norm.forward(current_x)
        return h

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass propagating gradients through:
        Final LayerNorm -> TransformerBlock_L -> ... -> TransformerBlock_1.
        """
        dh = np.asarray(grad_output, dtype=np.float64)
        grad_current = self.final_norm.backward(dh)

        for block in reversed(self.blocks):
            grad_current = block.backward(grad_current)

        return grad_current

    def parameters(self) -> list[Tensor]:
        """Returns all parameter Tensors from L Transformer blocks and Final LayerNorm."""
        params: list[Tensor] = []
        for block in self.blocks:
            params.extend(block.parameters())
        params.extend(self.final_norm.parameters())
        return params
