"""
Layer Normalization (LayerNorm) and Root Mean Square Normalization (RMSNorm) implementations.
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
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        if normalized_shape <= 0:
            raise ValueError(f"normalized_shape must be positive, got {normalized_shape}")

        self.normalized_shape = normalized_shape
        self.eps = eps

        gamma_data = np.ones(normalized_shape, dtype=np.float64)
        beta_data = np.zeros(normalized_shape, dtype=np.float64)

        self.gamma = Tensor(gamma_data, requires_grad=True)
        self.beta = Tensor(beta_data, requires_grad=True)

        self.last_input: np.ndarray | None = None
        self.last_x_hat: np.ndarray | None = None
        self.last_inv_std: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        if x.shape[-1] != self.normalized_shape:
            raise ValueError(
                f"Input final dimension {x.shape[-1]} does not match normalized_shape={self.normalized_shape}"
            )

        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)

        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mean) * inv_std
        output = self.gamma.data * x_hat + self.beta.data

        self.last_input = x
        self.last_x_hat = x_hat
        self.last_inv_std = inv_std
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_input is None or self.last_x_hat is None or self.last_inv_std is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad = np.asarray(grad_output, dtype=np.float64)
        d_dim = self.normalized_shape

        if grad.ndim == 3:
            d_gamma = np.sum(grad * self.last_x_hat, axis=(0, 1))
            d_beta = np.sum(grad, axis=(0, 1))
        else:
            d_gamma = np.sum(grad * self.last_x_hat, axis=0)
            d_beta = np.sum(grad, axis=0)

        self.gamma.grad += d_gamma
        self.beta.grad += d_beta

        dx_hat = grad * self.gamma.data
        sum_dx_hat = np.sum(dx_hat, axis=-1, keepdims=True)
        sum_dx_hat_x_hat = np.sum(dx_hat * self.last_x_hat, axis=-1, keepdims=True)

        dx = (self.last_inv_std / d_dim) * (
            d_dim * dx_hat - sum_dx_hat - self.last_x_hat * sum_dx_hat_x_hat
        )
        return dx

    def parameters(self) -> list[Tensor]:
        return [self.gamma, self.beta]


class RMSNorm(Layer):
    """
    Root Mean Square Normalization (RMSNorm; Zhang & Sennrich, 2019 / Llama style):

    Formulas:
        rms = sqrt(mean(X^2, axis=-1, keepdims=True) + eps)
        X_hat = X / rms
        Y = gamma ⊙ X_hat
    """

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        if normalized_shape <= 0:
            raise ValueError(f"normalized_shape must be positive, got {normalized_shape}")

        self.normalized_shape = normalized_shape
        self.eps = eps

        gamma_data = np.ones(normalized_shape, dtype=np.float64)
        self.gamma = Tensor(gamma_data, requires_grad=True)

        self.last_input: np.ndarray | None = None
        self.last_rms: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D input array, got {x.ndim}D array of shape {x.shape}")

        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        x_hat = x / rms
        output = self.gamma.data * x_hat

        self.last_input = x
        self.last_rms = rms
        return output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_input is None or self.last_rms is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        grad = np.asarray(grad_output, dtype=np.float64)
        x_hat = self.last_input / self.last_rms

        if grad.ndim == 3:
            d_gamma = np.sum(grad * x_hat, axis=(0, 1))
        else:
            d_gamma = np.sum(grad * x_hat, axis=0)

        self.gamma.grad += d_gamma
        dx_hat = grad * self.gamma.data

        d_dim = self.normalized_shape
        sum_dx_hat_x = np.sum(dx_hat * self.last_input, axis=-1, keepdims=True)
        dx = (dx_hat / self.last_rms) - (self.last_input / (d_dim * (self.last_rms ** 3))) * sum_dx_hat_x
        return dx

    def parameters(self) -> list[Tensor]:
        return [self.gamma]
