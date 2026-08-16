"""
18E — Learning Rate Schedulers: ConstantLR, LinearWarmup, CosineDecay, CosineWithWarmup, InverseSqrt, and OneCycleLR.
"""

from abc import ABC, abstractmethod
from typing import Any
import math


class LRScheduler(ABC):
    """Abstract base class for all learning rate schedulers."""

    def __init__(self, base_lr: float = 1e-3) -> None:
        self.base_lr = base_lr
        self.step_count = 0

    @abstractmethod
    def get_lr(self, step: int) -> float:
        """Returns learning rate for step."""
        pass

    def state_dict(self) -> dict[str, Any]:
        """Serializes scheduler state."""
        return {"base_lr": self.base_lr, "step_count": self.step_count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restores scheduler state."""
        self.base_lr = state["base_lr"]
        self.step_count = state["step_count"]


class ConstantLR(LRScheduler):
    """Constant Learning Rate scheduler."""

    def get_lr(self, step: int) -> float:
        self.step_count = step
        return self.base_lr


class LinearWarmup(LRScheduler):
    """Linear Warmup Learning Rate scheduler."""

    def __init__(self, base_lr: float = 1e-3, warmup_steps: int = 100) -> None:
        super().__init__(base_lr=base_lr)
        self.warmup_steps = warmup_steps

    def get_lr(self, step: int) -> float:
        self.step_count = step
        if step < self.warmup_steps:
            return self.base_lr * float(step + 1) / float(max(1, self.warmup_steps))
        return self.base_lr


class CosineWithWarmup(LRScheduler):
    """
    Cosine Annealing with Warmup Learning Rate scheduler.
    """

    def __init__(
        self,
        base_lr: float = 1e-3,
        warmup_steps: int = 100,
        max_steps: int = 1000,
        min_lr: float = 1e-6,
    ) -> None:
        super().__init__(base_lr=base_lr)
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr = min_lr

    def get_lr(self, step: int) -> float:
        self.step_count = step
        if step < self.warmup_steps:
            return self.base_lr * float(step + 1) / float(max(1, self.warmup_steps))

        if step >= self.max_steps:
            return self.min_lr

        progress = float(step - self.warmup_steps) / float(max(1, self.max_steps - self.warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.base_lr - self.min_lr) * cosine_decay


class CosineDecay(CosineWithWarmup):
    """Cosine Decay scheduler without warmup."""

    def __init__(self, base_lr: float = 1e-3, max_steps: int = 1000, min_lr: float = 1e-6) -> None:
        super().__init__(base_lr=base_lr, warmup_steps=0, max_steps=max_steps, min_lr=min_lr)


class InverseSqrt(LRScheduler):
    """Inverse Square Root Learning Rate scheduler."""

    def __init__(self, base_lr: float = 1e-3, warmup_steps: int = 100) -> None:
        super().__init__(base_lr=base_lr)
        self.warmup_steps = warmup_steps

    def get_lr(self, step: int) -> float:
        self.step_count = step
        if step < self.warmup_steps:
            return self.base_lr * float(step + 1) / float(max(1, self.warmup_steps))
        return self.base_lr * math.sqrt(float(self.warmup_steps) / float(max(1, step)))


class OneCycleLR(CosineWithWarmup):
    """OneCycle Learning Rate scheduler."""

    pass
