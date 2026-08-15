"""
Sequential model container for chaining neural network layers.
"""

import numpy as np
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor


class Sequential(Layer):
    """
    Sequential container that executes a list of layers in series
    during forward pass, and in reverse order during backward pass.
    """

    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers

    def forward(self, input_data: any) -> np.ndarray:
        """Executes forward pass sequentially through all layers."""
        x = input_data
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Executes backward pass in reverse layer order, chaining gradients."""
        grad = np.asarray(grad_output, dtype=np.float64)
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self) -> list[Tensor]:
        """Collects all trainable parameter tensors from child layers."""
        params: list[Tensor] = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self) -> None:
        """Resets gradients across all layers."""
        for layer in self.layers:
            layer.zero_grad()
