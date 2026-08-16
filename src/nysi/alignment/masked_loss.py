"""
Masked Cross-Entropy Loss for Supervised Fine-Tuning with analytical manual backward pass.
"""

import numpy as np


class MaskedCrossEntropyLoss:
    """
    Masked Cross-Entropy Loss for Causal Language Modeling SFT training.
    Computes loss ONLY over positions where loss_mask m_i == 1.

    L = - sum_i (m_i * log P(y_i | x_i)) / max(sum_i m_i, 1e-15)
    """

    def __init__(self, eps: float = 1e-15) -> None:
        self.eps = eps
        self.last_probs: np.ndarray | None = None
        self.last_targets: np.ndarray | None = None
        self.last_mask: np.ndarray | None = None
        self.last_sum_mask: float = 0.0

    def forward(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        loss_mask: np.ndarray,
    ) -> float:
        """
        Forward pass computing masked cross-entropy loss.
        predictions: (B, N, V) probability distribution over vocabulary V (softmax output).
        targets: (B, N) target token IDs.
        loss_mask: (B, N) binary mask in {0, 1}.
        """
        self.last_probs = predictions.copy()
        self.last_targets = targets.copy()
        self.last_mask = loss_mask.copy()

        total_mask = float(np.sum(loss_mask))
        self.last_sum_mask = total_mask

        if total_mask <= 0.0:
            return 0.0

        B, N, V = predictions.shape

        # Extract target probabilities
        batch_idx = np.arange(B)[:, None]
        seq_idx = np.arange(N)[None, :]

        target_probs = predictions[batch_idx, seq_idx, targets]
        target_probs_clipped = np.clip(target_probs, self.eps, 1.0)

        log_probs = np.log(target_probs_clipped)
        masked_log_probs = loss_mask * log_probs

        loss = - float(np.sum(masked_log_probs)) / total_mask
        return loss

    def backward(self) -> np.ndarray:
        """
        Analytical backward pass computing gradient dL / dP.
        Returns array of shape (B, N, V) matching predictions.
        For masked positions (loss_mask == 0), gradient is strictly 0.0.
        """
        if self.last_probs is None or self.last_targets is None or self.last_mask is None:
            raise RuntimeError("Must call forward before backward")

        probs = self.last_probs
        targets = self.last_targets
        mask = self.last_mask
        total_mask = self.last_sum_mask

        B, N, V = probs.shape
        grad_probs = np.zeros_like(probs, dtype=np.float64)

        if total_mask <= 0.0:
            return grad_probs

        batch_idx = np.arange(B)[:, None]
        seq_idx = np.arange(N)[None, :]

        target_probs = probs[batch_idx, seq_idx, targets]
        target_probs_clipped = np.clip(target_probs, self.eps, 1.0)

        # Gradient wrt P(y_i | x_i) is - m_i / (P(y_i | x_i) * total_mask)
        grad_target = - (mask / (target_probs_clipped * total_mask))

        grad_probs[batch_idx, seq_idx, targets] = grad_target
        return grad_probs
