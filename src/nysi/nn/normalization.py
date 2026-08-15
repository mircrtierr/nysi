"""
Layer Normalization (LayerNorm) implementation from first principles.
"""

import numpy as np
from nysi.nn.layers import Layer
from nysi.nn.tensor import Tensor


class LayerNorm(Layer):
    """
    Layer Normalization (LayerNorm):

    Normalizes the feature dimension D independently for each token in a sequence:
        μ = mean(X, axis=-1, keepdims=True)
        σ² = var(X, axis=-1, keepdims=True)
        X_hat = (X - μ) / sqrt(σ² + ε)
        Y = γ ⊙ X_hat + β

    Trainable Parameters:
        gamma: Scale parameter tensor initialized to 1s of shape (D,)
        beta:  Shift parameter tensor initialized to 0s of shape (D,)
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        if normalized_shape <= 0:
            raise ValueError(f"normalized_shape must be positive, got {normalized_shape}")

        self.normalized_shape = normalized_shape
        self.eps = eps

        # Trainable affine parameters gamma (scale) and beta (shift)
        gamma_data = np.ones(normalized_shape, dtype=np.float64)
        beta_data = np.zeros(normalized_shape, dtype=np.float64)

        self.gamma = Tensor(gamma_data, requires_grad=True)
        self.beta = Tensor(beta_data, requires_grad=True)

        self.last_input: np.ndarray | None = None
        self.last_x_hat: np.ndarray | None = None
        self.last_inv_std: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass for LayerNorm.

        Supports Shapes:
            2D: (sequence_length, normalized_shape)
            3D: (batch_size, sequence_length, normalized_shape)
        """
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        if x.shape[-1] != self.normalized_shape:
            raise ValueError(
                f"Input final dimension {x.shape[-1]} does not match normalized_shape={self.normalized_shape}"
            )

        # Step 1: Compute token mean mu across the final dimension D
        mean = np.mean(x, axis=-1, keepdims=True)

        # Step 2: Compute token variance sigma^2 across the final dimension D
        var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)

        # Step 3: Compute inverse standard deviation 1 / sqrt(sigma^2 + eps)
        inv_std = 1.0 / np.sqrt(var + self.eps)

        # Step 4: Compute normalized values X_hat
        x_hat = (x - mean) * inv_std

        # Step 5: Apply learnable affine transformation Y = gamma * X_hat + beta
        output = self.gamma.data * x_hat + self.beta.data

        # Cache intermediate states for manual backpropagation
        self.last_input = x
        self.last_x_hat = x_hat
        self.last_inv_std = inv_std

        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Explicit manual backward pass implementing chain rule gradients for:
        dL/d_gamma, dL/d_beta, and dL/dX.
        """
        if self.last_input is None or self.last_x_hat is None or self.last_inv_std is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad_output = np.asarray(grad_output, dtype=np.float64)
        if grad_output.shape != self.last_input.shape:
            raise ValueError(
                f"Gradient shape {grad_output.shape} does not match input shape {self.last_input.shape}"
            )

        # Reduce axes for gamma and beta (all axes except final feature axis -1)
        reduce_axes = tuple(range(grad_output.ndim - 1))

        # 1. Parameter Gradients: dL/d_gamma = sum(grad_output * X_hat), dL/d_beta = sum(grad_output)
        grad_gamma = np.sum(grad_output * self.last_x_hat, axis=reduce_axes)
        grad_beta = np.sum(grad_output, axis=reduce_axes)

        if self.gamma.grad is not None:
            self.gamma.grad += grad_gamma
        if self.beta.grad is not None:
            self.beta.grad += grad_beta

        # 2. Gradient w.r.t. normalized input X_hat: dL/dX_hat = grad_output * gamma
        grad_x_hat = grad_output * self.gamma.data

        # 3. Exact closed-form input gradient dL/dX:
        # dL/dX = inv_std * (dL/dX_hat - mean(dL/dX_hat) - X_hat * mean(dL/dX_hat * X_hat))
        mean_dx = np.mean(grad_x_hat, axis=-1, keepdims=True)
        mean_dx_xhat = np.mean(grad_x_hat * self.last_x_hat, axis=-1, keepdims=True)

        grad_input = self.last_inv_std * (grad_x_hat - mean_dx - self.last_x_hat * mean_dx_xhat)
        return grad_input

    def parameters(self) -> list[Tensor]:
        """Returns trainable parameters gamma and beta."""
        return [self.gamma, self.beta]
