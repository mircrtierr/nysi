"""
Stochastic Gradient Descent (SGD) Optimizer.
"""

from nysi.nn.tensor import Tensor


class SGD:
    """
    Stochastic Gradient Descent (SGD) optimizer:
        theta = theta - lr * grad
    """

    def __init__(self, parameters: list[Tensor], lr: float = 0.01) -> None:
        self.parameters = parameters
        self.lr = lr

    def step(self) -> None:
        """Performs a single optimization step updating all parameters."""
        for param in self.parameters:
            if param.requires_grad and param.grad is not None:
                param.data -= self.lr * param.grad

    def zero_grad(self) -> None:
        """Resets gradients of all parameters to zero."""
        for param in self.parameters:
            param.zero_grad()
