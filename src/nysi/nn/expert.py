"""
17B — Expert Feed-Forward Network layer.
"""

from typing import Union
import numpy as np
from nysi.nn.feed_forward import FeedForwardNetwork, SwiGLUFeedForwardNetwork
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor


class Expert(Layer):
    """
    Individual Feed-Forward Expert in Sparse MoE layer.
    Wraps standard GELU FFN or SwiGLU FFN.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        use_swiglu: bool = False,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.use_swiglu = use_swiglu

        if use_swiglu:
            self.ffn: Layer = SwiGLUFeedForwardNetwork(d_model=d_model, d_ff=d_ff, seed=seed)
        else:
            self.ffn = FeedForwardNetwork(d_model=d_model, d_ff=d_ff, seed=seed)

    def parameter_count(self) -> int:
        """Returns parameter count of this expert."""
        return sum(p.data.size for p in self.parameters())

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Forward pass through expert network."""
        return self.ffn.forward(input_data)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Backward pass through expert network."""
        return self.ffn.backward(grad_output)

    def parameters(self) -> list[Tensor]:
        return self.ffn.parameters()
