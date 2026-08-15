"""
Learning rate schedulers: WarmupCosineScheduler implementation.
"""

from typing import Any
import numpy as np


class WarmupCosineScheduler:
    """
    Warmup + Cosine Decay Learning Rate Scheduler:

    Formulation:
        For t <= warmup_steps (Warmup Phase):
            lr(t) = initial_lr + (max_lr - initial_lr) * (t / warmup_steps)

        For t > warmup_steps (Cosine Decay Phase):
            progress = (t - warmup_steps) / (total_steps - warmup_steps)
            lr(t) = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * progress))
    """

    def __init__(
        self,
        optimizer: Any,
        warmup_steps: int,
        total_steps: int,
        max_lr: float,
        min_lr: float = 0.0,
        initial_lr: float = 0.0,
    ) -> None:
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        if total_steps < warmup_steps:
            raise ValueError(
                f"total_steps ({total_steps}) must be >= warmup_steps ({warmup_steps})"
            )
        if max_lr <= 0:
            raise ValueError(f"max_lr must be positive, got {max_lr}")
        if min_lr < 0:
            raise ValueError(f"min_lr must be non-negative, got {min_lr}")

        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.initial_lr = initial_lr

        self.current_step = 0

    def get_lr(self, step: int) -> float:
        """Calculates learning rate for a specific step number."""
        if step <= self.warmup_steps:
            if self.warmup_steps == 0:
                return float(self.max_lr)
            return float(self.initial_lr + (self.max_lr - self.initial_lr) * (step / self.warmup_steps))

        if step >= self.total_steps:
            return float(self.min_lr)

        decay_steps = self.total_steps - self.warmup_steps
        progress = (step - self.warmup_steps) / decay_steps
        lr_val = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + np.cos(np.pi * progress))
        return float(lr_val)

    def step(self) -> float:
        """Steps scheduler forward by 1 step and updates optimizer learning rate."""
        self.current_step += 1
        lr = self.get_lr(self.current_step)
        if hasattr(self.optimizer, "lr"):
            self.optimizer.lr = lr
        return lr

    def state_dict(self) -> dict[str, Any]:
        """Returns scheduler state dictionary."""
        return {
            "current_step": self.current_step,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "max_lr": self.max_lr,
            "min_lr": self.min_lr,
            "initial_lr": self.initial_lr,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Loads scheduler state from a state dictionary."""
        self.current_step = state_dict["current_step"]
        self.warmup_steps = state_dict["warmup_steps"]
        self.total_steps = state_dict["total_steps"]
        self.max_lr = state_dict["max_lr"]
        self.min_lr = state_dict["min_lr"]
        self.initial_lr = state_dict["initial_lr"]
        lr = self.get_lr(self.current_step)
        if hasattr(self.optimizer, "lr"):
            self.optimizer.lr = lr
