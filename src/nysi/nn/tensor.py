"""
Tensor abstraction wrapping NumPy arrays for explicit data and gradient tracking.
"""

from typing import Union
import numpy as np

ArrayLike = Union[np.ndarray, list, float, int]


class Tensor:
    """
    A lightweight container wrapping a NumPy array data buffer and an optional gradient array.
    Used to explicitly manage parameters and gradient accumulation during forward and backward passes.
    """

    def __init__(self, data: ArrayLike, requires_grad: bool = True) -> None:
        if isinstance(data, np.ndarray):
            self.data: np.ndarray = data.astype(np.float64)
        else:
            self.data: np.ndarray = np.array(data, dtype=np.float64)

        self.requires_grad: bool = requires_grad
        self.grad: np.ndarray | None = np.zeros_like(self.data) if requires_grad else None

    @property
    def shape(self) -> tuple[int, ...]:
        """Returns the shape of the underlying NumPy data array."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Returns the number of dimensions of the data array."""
        return self.data.ndim

    def zero_grad(self) -> None:
        """Resets gradient values to zeros."""
        if self.grad is not None:
            self.grad.fill(0.0)

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, dtype={self.data.dtype}, requires_grad={self.requires_grad})"
