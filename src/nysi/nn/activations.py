"""
Activation layers: ReLU, Sigmoid, Tanh, Softmax, GELU, and SiLU.
"""

import numpy as np
from nysi.nn.layers import Layer


class ReLU(Layer):
    """
    Rectified Linear Unit (ReLU) activation:
        Forward:  f(x) = max(0, x)
        Backward: df/dx = 1 if x > 0 else 0
    """

    def __init__(self) -> None:
        self.last_input: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        self.last_input = np.asarray(input_data, dtype=np.float64)
        return np.maximum(0.0, self.last_input)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_input is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        grad_output = np.asarray(grad_output, dtype=np.float64)
        relu_grad = (self.last_input > 0.0).astype(np.float64)
        return grad_output * relu_grad


class Sigmoid(Layer):
    """
    Sigmoid activation:
        Forward:  sigma(x) = 1 / (1 + exp(-x))
        Backward: dsigma/dx = sigma(x) * (1 - sigma(x))
    """

    def __init__(self) -> None:
        self.last_output: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        x_clipped = np.clip(x, -500.0, 500.0)
        self.last_output = 1.0 / (1.0 + np.exp(-x_clipped))
        return self.last_output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_output is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        grad_output = np.asarray(grad_output, dtype=np.float64)
        sigmoid_grad = self.last_output * (1.0 - self.last_output)
        return grad_output * sigmoid_grad


class Tanh(Layer):
    """
    Hyperbolic Tangent (Tanh) activation:
        Forward:  f(x) = tanh(x)
        Backward: df/dx = 1 - tanh^2(x)
    """

    def __init__(self) -> None:
        self.last_output: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        self.last_output = np.tanh(x)
        return self.last_output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_output is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        grad_output = np.asarray(grad_output, dtype=np.float64)
        tanh_grad = 1.0 - (self.last_output ** 2)
        return grad_output * tanh_grad


class Softmax(Layer):
    """
    Numerically Stable Softmax activation:
        Forward:  S(x)_i = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
        Backward: dL/dx_k = S_k * (dL/dS_k - sum_j(dL/dS_j * S_j))
    """

    def __init__(self) -> None:
        self.last_output: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        shifted_x = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(shifted_x)
        self.last_output = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.last_output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_output is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        grad_output = np.asarray(grad_output, dtype=np.float64)
        sum_grad_S = np.sum(grad_output * self.last_output, axis=-1, keepdims=True)
        return self.last_output * (grad_output - sum_grad_S)


class GELU(Layer):
    """
    Gaussian Error Linear Unit (GELU) activation with Tanh approximation.
    """

    C = np.sqrt(2.0 / np.pi)
    K = 0.044715

    def __init__(self) -> None:
        self.last_x: np.ndarray | None = None
        self.last_t: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        u = self.C * (x + self.K * (x ** 3))
        t = np.tanh(u)
        out = 0.5 * x * (1.0 + t)

        self.last_x = x
        self.last_t = t
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_x is None or self.last_t is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        grad_output = np.asarray(grad_output, dtype=np.float64)

        du_dx = self.C * (1.0 + 3.0 * self.K * (self.last_x ** 2))
        dgelu_dx = 0.5 * (1.0 + self.last_t) + 0.5 * self.last_x * (1.0 - (self.last_t ** 2)) * du_dx
        return grad_output * dgelu_dx


class SiLU(Layer):
    """
    Sigmoid Linear Unit (SiLU / Swish) activation:
        Forward:  f(x) = x * sigma(x)
        Backward: df/dx = sigma(x) + x * sigma(x) * (1 - sigma(x))
    """

    def __init__(self) -> None:
        self.last_x: np.ndarray | None = None
        self.last_sig: np.ndarray | None = None

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        x = np.asarray(input_data, dtype=np.float64)
        x_clipped = np.clip(x, -500.0, 500.0)
        sig = 1.0 / (1.0 + np.exp(-x_clipped))
        out = x * sig

        self.last_x = x
        self.last_sig = sig
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self.last_x is None or self.last_sig is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")
        grad_output = np.asarray(grad_output, dtype=np.float64)
        dsilu_dx = self.last_sig + self.last_x * self.last_sig * (1.0 - self.last_sig)
        return grad_output * dsilu_dx
