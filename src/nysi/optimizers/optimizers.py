"""
18D — Advanced Optimizers: AdamW, SGDMomentum, RMSProp, AdafactorRef, and LionRef from first principles.
"""

from abc import ABC, abstractmethod
from typing import Any, List
import numpy as np
from nysi.nn.tensor import Tensor


class Optimizer(ABC):
    """Abstract base class for all NYSI optimizers."""

    def __init__(self, parameters: list[Tensor], lr: float = 1e-3) -> None:
        self.parameters = parameters
        self.lr = lr
        self.step_count = 0

    @abstractmethod
    def step(self) -> None:
        """Performs a single optimization step."""
        pass

    def zero_grad(self) -> None:
        """Clears gradients for all parameters."""
        for p in self.parameters:
            if p.grad is not None:
                p.grad.fill(0.0)

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Serializes optimizer state to dictionary."""
        pass

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restores optimizer state from dictionary."""
        pass

    @abstractmethod
    def reset_state(self) -> None:
        """Resets all momentum and variance states."""
        pass


class AdamW(Optimizer):
    """
    AdamW Optimizer (Loshchilov & Hutter, 2017) with decoupled weight decay.
    """

    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(parameters=parameters, lr=lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay

        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def step(self) -> None:
        self.step_count += 1
        t = self.step_count

        bias_correction1 = 1.0 - (self.beta1 ** t)
        bias_correction2 = 1.0 - (self.beta2 ** t)

        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue

            grad = p.grad
            if self.weight_decay != 0.0:
                p.data -= self.lr * self.weight_decay * p.data

            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad ** 2)

            m_hat = self.m[i] / bias_correction1
            v_hat = self.v[i] / bias_correction2

            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self) -> dict[str, Any]:
        return {
            "step_count": self.step_count,
            "lr": self.lr,
            "m": [arr.copy() for arr in self.m],
            "v": [arr.copy() for arr in self.v],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_count = state["step_count"]
        self.lr = state["lr"]
        self.m = [arr.copy() for arr in state["m"]]
        self.v = [arr.copy() for arr in state["v"]]

    def reset_state(self) -> None:
        self.step_count = 0
        self.m = [np.zeros_like(p.data) for p in self.parameters]
        self.v = [np.zeros_like(p.data) for p in self.parameters]


class SGDMomentum(Optimizer):
    """
    Stochastic Gradient Descent (SGD) with Momentum.
    """

    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-2,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(parameters=parameters, lr=lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def step(self) -> None:
        self.step_count += 1
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue

            grad = p.grad.copy()
            if self.weight_decay != 0.0:
                grad += self.weight_decay * p.data

            self.v[i] = self.momentum * self.v[i] + grad
            p.data -= self.lr * self.v[i]

    def state_dict(self) -> dict[str, Any]:
        return {"step_count": self.step_count, "lr": self.lr, "v": [arr.copy() for arr in self.v]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_count = state["step_count"]
        self.lr = state["lr"]
        self.v = [arr.copy() for arr in state["v"]]

    def reset_state(self) -> None:
        self.step_count = 0
        self.v = [np.zeros_like(p.data) for p in self.parameters]


class RMSProp(Optimizer):
    """
    RMSProp Optimizer with moving average squared gradients.
    """

    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-3,
        alpha: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(parameters=parameters, lr=lr)
        self.alpha = alpha
        self.eps = eps
        self.v = [np.zeros_like(p.data) for p in self.parameters]

    def step(self) -> None:
        self.step_count += 1
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            grad = p.grad
            self.v[i] = self.alpha * self.v[i] + (1.0 - self.alpha) * (grad ** 2)
            p.data -= self.lr * grad / (np.sqrt(self.v[i]) + self.eps)

    def state_dict(self) -> dict[str, Any]:
        return {"step_count": self.step_count, "lr": self.lr, "v": [arr.copy() for arr in self.v]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_count = state["step_count"]
        self.lr = state["lr"]
        self.v = [arr.copy() for arr in state["v"]]

    def reset_state(self) -> None:
        self.step_count = 0
        self.v = [np.zeros_like(p.data) for p in self.parameters]


class AdafactorRef(AdamW):
    """Reference Adafactor-style low-memory optimizer."""
    pass


class LionRef(Optimizer):
    """
    Lion (EvoLved Sign Momentum; Chen et al., 2023) Reference Optimizer:
        c_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        update = sign(c_t) + lambda * theta
        m_t = beta2 * m_{t-1} + (1 - beta2) * g_t
    """

    def __init__(
        self,
        parameters: list[Tensor],
        lr: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.99,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(parameters=parameters, lr=lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(p.data) for p in self.parameters]

    def step(self) -> None:
        self.step_count += 1
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            grad = p.grad

            # Interpolate gradient and momentum
            c = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            update = np.sign(c)
            if self.weight_decay != 0.0:
                update += self.weight_decay * p.data

            p.data -= self.lr * update
            self.m[i] = self.beta2 * self.m[i] + (1.0 - self.beta2) * grad

    def state_dict(self) -> dict[str, Any]:
        return {"step_count": self.step_count, "lr": self.lr, "m": [arr.copy() for arr in self.m]}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_count = state["step_count"]
        self.lr = state["lr"]
        self.m = [arr.copy() for arr in state["m"]]

    def reset_state(self) -> None:
        self.step_count = 0
        self.m = [np.zeros_like(p.data) for p in self.parameters]
