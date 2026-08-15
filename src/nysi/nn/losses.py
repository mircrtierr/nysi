"""
Loss functions: Mean Squared Error (MSELoss) and Cross Entropy Loss (CrossEntropyLoss).
"""

from abc import ABC, abstractmethod
import numpy as np


class Loss(ABC):
    """Abstract base class for loss functions."""

    @abstractmethod
    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """Computes scalar loss value."""
        pass

    @abstractmethod
    def backward(self) -> np.ndarray:
        """Computes gradient of loss with respect to predictions."""
        pass


class MSELoss(Loss):
    """
    Mean Squared Error (MSE) Loss:
        L = (1 / N) * sum((pred - target)^2)
        dL/dpred = (2 / N) * (pred - target)
    """

    def __init__(self) -> None:
        self.last_predictions: np.ndarray | None = None
        self.last_targets: np.ndarray | None = None

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        self.last_predictions = np.asarray(predictions, dtype=np.float64)
        self.last_targets = np.asarray(targets, dtype=np.float64)

        if self.last_predictions.shape != self.last_targets.shape:
            raise ValueError(
                f"Shape mismatch in MSELoss: predictions {self.last_predictions.shape} vs targets {self.last_targets.shape}"
            )

        loss = np.mean((self.last_predictions - self.last_targets) ** 2)
        return float(loss)

    def backward(self) -> np.ndarray:
        if self.last_predictions is None or self.last_targets is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        N = self.last_predictions.size
        return (2.0 / N) * (self.last_predictions - self.last_targets)


class CrossEntropyLoss(Loss):
    """
    Cross Entropy Loss for categorical classification and language modeling:
        L = - (1 / M) * sum(log(P_{i, y_i} + eps))
        dL/dP = - (1 / M) * (Y_onehot / (P + eps))
    
    Supports:
        2D Predictions (N, num_classes) with 1D Target class indices (N,)
        3D Predictions (B, N, num_classes) with 2D Target class indices (B, N)
        2D One-hot probability targets (N, num_classes)
    """

    def __init__(self, eps: float = 1e-15) -> None:
        self.eps = eps
        self.last_predictions: np.ndarray | None = None
        self.last_one_hot_targets: np.ndarray | None = None
        self.last_orig_shape: tuple[int, ...] | None = None

    def forward(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        preds = np.asarray(predictions, dtype=np.float64)
        raw_targets = np.asarray(targets)

        self.last_orig_shape = preds.shape
        num_classes = preds.shape[-1]

        # Reshape leading dimensions to 2D for unified loss calculation
        preds_2d = preds.reshape(-1, num_classes)
        M = preds_2d.shape[0]

        # Clip predictions for numerical stability against log(0)
        preds_clipped = np.clip(preds_2d, self.eps, 1.0 - self.eps)

        # Convert targets to one-hot matrix if given as class indices
        if raw_targets.shape != preds.shape:
            class_indices = raw_targets.ravel().astype(int)
            one_hot = np.zeros((M, num_classes), dtype=np.float64)
            one_hot[np.arange(M), class_indices] = 1.0
        else:
            one_hot = raw_targets.reshape(-1, num_classes).astype(np.float64)

        self.last_predictions = preds_clipped
        self.last_one_hot_targets = one_hot

        # Negative log likelihood loss
        loss = -np.mean(np.sum(one_hot * np.log(preds_clipped), axis=-1))
        return float(loss)

    def backward(self) -> np.ndarray:
        if self.last_predictions is None or self.last_one_hot_targets is None or self.last_orig_shape is None:
            raise RuntimeError("Cannot perform backward pass before forward pass.")

        M = self.last_predictions.shape[0]
        # Gradient with respect to input probability/logit array
        grad_2d = - (self.last_one_hot_targets / self.last_predictions) / M
        return grad_2d.reshape(self.last_orig_shape)
