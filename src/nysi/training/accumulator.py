"""
Gradient Accumulator managing micro-batch gradient scaling and accumulation across steps.
"""

from typing import Sequence
import numpy as np
from nysi.nn.tensor import Tensor


class GradientAccumulator:
    """
    Gradient Accumulator for micro-batch training. Accumulates gradients across K micro-batches
    and divides total accumulated gradients by K on the update step before optimizer step.
    """

    def __init__(self, parameters: Sequence[Tensor], accumulation_steps: int = 1) -> None:
        if accumulation_steps <= 0:
            raise ValueError(f"accumulation_steps must be positive, got {accumulation_steps}")

        self.parameters = list(parameters)
        self.accumulation_steps = accumulation_steps
        self.current_micro_step = 0

    def accumulate(self) -> bool:
        """
        Increments micro-step counter. On the update step (K-th micro-step),
        scales total accumulated gradients by 1 / K.
        Returns True if the current micro-step completes an accumulation cycle.
        """
        self.current_micro_step += 1
        is_update = (self.current_micro_step % self.accumulation_steps == 0)

        if is_update and self.accumulation_steps > 1:
            scale = 1.0 / self.accumulation_steps
            for p in self.parameters:
                if p.grad is not None:
                    p.grad *= scale

        return is_update

    def is_update_step(self) -> bool:
        """Returns True if the current step is an optimizer update step."""
        return (self.current_micro_step > 0) and (self.current_micro_step % self.accumulation_steps == 0)

    def reset(self) -> None:
        """Resets micro-step counter and zeros parameter gradients."""
        self.current_micro_step = 0
        for p in self.parameters:
            p.zero_grad()
