"""
Numerical gradient checking using finite differences.
"""

from typing import Callable
import numpy as np
from nysi.nn.layers import Layer
from nysi.nn.losses import Loss
from nysi.nn.tensor import Tensor


def compute_numerical_gradient(
    model: Layer,
    loss_fn: Loss,
    X: np.ndarray,
    Y: np.ndarray,
    param: Tensor,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Computes numerical gradient for a single parameter tensor using central finite differences:
        g_num[i] = (L(theta + eps) - L(theta - eps)) / (2 * eps)
    """
    param_data = param.data
    num_grad = np.zeros_like(param_data)
    it = np.nditer(param_data, flags=["multi_index"], op_flags=["readwrite"])

    while not it.finished:
        idx = it.multi_index
        original_val = param_data[idx]

        # Evaluate loss at (theta + eps)
        param_data[idx] = original_val + eps
        loss_plus = loss_fn.forward(model.forward(X), Y)

        # Evaluate loss at (theta - eps)
        param_data[idx] = original_val - eps
        loss_minus = loss_fn.forward(model.forward(X), Y)

        # Restore original parameter value
        param_data[idx] = original_val

        # Central difference approximation
        num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        it.iternext()

    return num_grad


def check_gradient(
    model: Layer,
    loss_fn: Loss,
    X: np.ndarray,
    Y: np.ndarray,
    eps: float = 1e-5,
    threshold: float = 1e-5,
) -> tuple[bool, list[float]]:
    """
    Performs numerical gradient checking against analytical gradients for all model parameters.

    Returns:
        tuple (passed: bool, relative_errors: list[float])
    """
    # Step 1: Compute analytical gradients via backward pass
    model.zero_grad()
    predictions = model.forward(X)
    _ = loss_fn.forward(predictions, Y)
    grad_loss = loss_fn.backward()
    model.backward(grad_loss)

    relative_errors: list[float] = []
    all_passed = True

    for param in model.parameters():
        if param.grad is None:
            continue

        analytical_grad = param.grad.copy()
        numerical_grad = compute_numerical_gradient(model, loss_fn, X, Y, param, eps=eps)

        # Handle zero-gradient invariant (e.g. Key bias invariance under softmax)
        if np.all(np.abs(analytical_grad) < 1e-6) and np.all(np.abs(numerical_grad) < 1e-6):
            rel_error = 0.0
        else:
            diff = np.linalg.norm(analytical_grad - numerical_grad)
            norm_sum = np.linalg.norm(analytical_grad) + np.linalg.norm(numerical_grad)
            rel_error = diff / max(1e-8, norm_sum)

        relative_errors.append(float(rel_error))

        if rel_error > threshold:
            all_passed = False

    return all_passed, relative_errors
