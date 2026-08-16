"""
Base Layer abstraction and Linear (Fully Connected) layer implementation.
"""

from abc import ABC, abstractmethod
import numpy as np
from nysi.nn.tensor import Tensor


class Layer(ABC):
    """Abstract base class for all neural network layers."""

    def __init__(self) -> None:
        self.training: bool = True

    @abstractmethod
    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """Computes layer output for the given input array."""
        pass

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Computes gradient with respect to input and accumulates parameter gradients."""
        pass

    def parameters(self) -> list[Tensor]:
        """Returns list of trainable parameters (Tensors) in the layer."""
        return []

    def zero_grad(self) -> None:
        """Resets gradients of all trainable parameters in the layer."""
        for param in self.parameters():
            param.zero_grad()

    def train(self, mode: bool = True) -> "Layer":
        """Sets the module in training or evaluation mode."""
        self.training = mode
        for attr in self.__dict__.values():
            if isinstance(attr, Layer):
                attr.train(mode)
            elif isinstance(attr, (list, tuple)):
                for item in attr:
                    if isinstance(item, Layer):
                        item.train(mode)
        return self

    def eval(self) -> "Layer":
        """Sets the module in evaluation mode (disables training behaviors like dropout)."""
        return self.train(False)


class Linear(Layer):
    """
    Fully Connected (Dense) Linear Layer:
    Mathematical equation:
        y = xW + b
    
    Gradient Equations:
        dL/dW = x^T * (dL/dy)
        dL/db = sum_rows(dL/dy)
        dL/dx = (dL/dy) * W^T

    Supports 2D (N, D) and N-D batch arrays (B, N, D).
    """

    def __init__(self, in_features: int, out_features: int, seed: int | None = None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        rng = np.random.default_rng(seed)
        # He / Kaiming Normal initialization: std = sqrt(2 / in_features)
        std = np.sqrt(2.0 / in_features)
        weights_data = rng.normal(0.0, std, size=(in_features, out_features))
        bias_data = np.zeros(out_features)

        self.weights = Tensor(weights_data, requires_grad=True)
        self.bias = Tensor(bias_data, requires_grad=True)
        self.last_input: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Input final dimension {x.shape[-1]} does not match in_features={self.in_features}")
        self.last_input = x
        output = np.matmul(x, self.weights.data) + self.bias.data
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_input is None:
            raise RuntimeError("Cannot call backward before forward pass.")
        dy = np.asarray(grad_output, dtype=np.float64)
        x = self.last_input

        if dy.ndim == 2:
            dW = np.matmul(x.T, dy)
            db = np.sum(dy, axis=0)
            dx = np.matmul(dy, self.weights.data.T)
        elif dy.ndim == 3:
            dW = np.tensordot(x, dy, axes=([0, 1], [0, 1]))
            db = np.sum(dy, axis=(0, 1))
            dx = np.matmul(dy, self.weights.data.T)
        else:
            raise ValueError(f"Unsupported gradient shape ndim={dy.ndim}")

        if self.weights.requires_grad:
            if self.weights.grad is None:
                self.weights.grad = dW
            else:
                self.weights.grad += dW

        if self.bias.requires_grad:
            if self.bias.grad is None:
                self.bias.grad = db
            else:
                self.bias.grad += db

        return dx

    def parameters(self) -> list[Tensor]:
        return [self.weights, self.bias]
