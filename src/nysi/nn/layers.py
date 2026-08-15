"""
Base Layer abstraction and Linear (Fully Connected) layer implementation.
"""

from abc import ABC, abstractmethod
import numpy as np
from nysi.nn.tensor import Tensor


class Layer(ABC):
    """Abstract base class for all neural network layers."""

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
        """
        Forward pass: y = xW + b
        Supports 2D (N, in_features) and 3D (B, N, in_features) inputs.
        """
        self.last_input = np.asarray(input_data, dtype=np.float64)
        return np.matmul(self.last_input, self.weights.data) + self.bias.data

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Backward pass calculating parameter gradients and input gradient:
        dL/dW = x^T * grad_output
        dL/db = sum(grad_output)
        dL/dx = grad_output * W^T
        """
        if self.last_input is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad_output = np.asarray(grad_output, dtype=np.float64)

        # Flatten leading dimensions to 2D for unified matrix operations
        X_flat = self.last_input.reshape(-1, self.in_features)
        grad_flat = grad_output.reshape(-1, self.out_features)

        # Accumulate parameter gradients
        grad_W = np.dot(X_flat.T, grad_flat)
        grad_b = np.sum(grad_flat, axis=0)

        if self.weights.grad is not None:
            self.weights.grad += grad_W
        if self.bias.grad is not None:
            self.bias.grad += grad_b

        # Compute gradient with respect to input and reshape to original input shape
        grad_input_flat = np.dot(grad_flat, self.weights.data.T)
        return grad_input_flat.reshape(self.last_input.shape)

    def parameters(self) -> list[Tensor]:
        return [self.weights, self.bias]
