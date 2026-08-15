"""
Trainer implementation orchestrating forward pass, loss calculation, backward pass,
global gradient clipping, optimizer step, learning rate scheduling, and validation evaluation.
"""

from typing import Any
import numpy as np
from nysi.data.dataset import DataLoader
from nysi.nn.layers import Layer
from nysi.nn.losses import CrossEntropyLoss


class Trainer:
    """
    NYSI Trainer orchestrating causal language model training loops.
    """

    def __init__(
        self,
        model: Layer,
        optimizer: Any,
        scheduler: Any = None,
        max_norm: float = 1.0,
    ) -> None:
        if max_norm <= 0:
            raise ValueError(f"max_norm must be positive, got {max_norm}")

        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_norm = max_norm
        self.loss_fn = CrossEntropyLoss()

        self.step_count = 0

    def clip_gradients(self, max_norm: float) -> float:
        """
        Global L2 gradient norm clipping:
            norm = sqrt(sum(g^2))
            if norm > max_norm: g = g * (max_norm / norm)
        """
        params_with_grad = [p for p in self.model.parameters() if p.grad is not None]
        if not params_with_grad:
            return 0.0

        total_norm_sq = sum(np.sum(p.grad ** 2) for p in params_with_grad)
        total_norm = float(np.sqrt(total_norm_sq))

        if total_norm > max_norm and total_norm > 0:
            scale = max_norm / total_norm
            for p in params_with_grad:
                p.grad *= scale

        return total_norm

    def train_step(self, input_ids: np.ndarray, target_ids: np.ndarray) -> dict[str, float]:
        """Performs a single training step (zero_grad -> forward -> loss -> backward -> clip -> optimizer -> scheduler)."""
        self.step_count += 1
        self.optimizer.zero_grad()

        # 1. Forward pass logits
        logits = self.model.forward(input_ids)

        # 2. Numerically stable row-wise Softmax probability transformation
        probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs /= np.sum(probs, axis=-1, keepdims=True)

        # 3. CrossEntropyLoss calculation
        loss = self.loss_fn.forward(probs, target_ids)

        # 4. Backward pass
        grad_probs = self.loss_fn.backward()
        self.model.backward(grad_probs)

        # 5. Global gradient norm clipping
        grad_norm = self.clip_gradients(self.max_norm)

        # 6. Optimizer & Scheduler step
        self.optimizer.step()
        lr = self.optimizer.lr

        if self.scheduler is not None:
            lr = self.scheduler.step()

        return {
            "step": self.step_count,
            "loss": loss,
            "lr": lr,
            "grad_norm": grad_norm,
        }

    def evaluate(self, val_loader: DataLoader) -> float:
        """Runs validation evaluation computing mean loss without updating parameters."""
        val_losses = []
        for inputs, targets in val_loader:
            logits = self.model.forward(inputs)
            probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            probs /= np.sum(probs, axis=-1, keepdims=True)
            loss = self.loss_fn.forward(probs, targets)
            val_losses.append(loss)

        return float(np.mean(val_losses)) if val_losses else 0.0

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        epochs: int = 1,
    ) -> list[dict[str, float]]:
        """Runs training across multiple epochs."""
        history = []
        for epoch in range(1, epochs + 1):
            for inputs, targets in train_loader:
                metrics = self.train_step(inputs, targets)
                if val_loader is not None:
                    metrics["val_loss"] = self.evaluate(val_loader)
                history.append(metrics)
        return history
