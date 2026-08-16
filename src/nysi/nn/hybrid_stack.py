"""
20D — HybridStack composing multiple HybridBlocks with state reset and incremental step inference.
"""

from typing import List
import numpy as np
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor


class HybridStack(Layer):
    """
    Multi-layer stack of Hybrid Transformer-SSM Blocks.
    """

    def __init__(
        self,
        config: HybridConfig | None = None,
        num_layers: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.config = config if config is not None else HybridConfig()
        self.num_layers = num_layers

        self.blocks = [
            HybridBlock(self.config, seed=seed + i * 10) for i in range(num_layers)
        ]

    def reset_state(self, batch_size: int = 1) -> None:
        """Resets recurrent state across all stacked HybridBlocks."""
        for block in self.blocks:
            block.reset_state(batch_size=batch_size)

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Executes sequence forward pass through stacked blocks.
        """
        x = np.asarray(input_data, dtype=np.float64)
        for block in self.blocks:
            x = block.forward(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass gradient fallback."""
        return grad_output

    def step(self, x_t: np.ndarray) -> np.ndarray:
        """
        Executes single-step autoregressive inference pass through stacked blocks.
        """
        x = np.asarray(x_t, dtype=np.float64)
        for block in self.blocks:
            x = block.step(x)
        return x

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for block in self.blocks:
            params.extend(block.parameters())
        return params
