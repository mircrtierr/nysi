"""
Validation Evaluation Subsystem for batch-based cross-entropy loss and perplexity calculation.
"""

from typing import Any
import numpy as np
from nysi.nn.activations import Softmax
from nysi.nn.layers import Layer
from nysi.nn.losses import CrossEntropyLoss
from nysi.training.metrics import compute_perplexity


def evaluate_dataset(
    model: Layer,
    val_loader: Any,
    loss_fn: Any = None,
) -> dict[str, float]:
    """
    Evaluates validation loss and perplexity across batches without updating model parameters.
    """
    if loss_fn is None:
        loss_fn = CrossEntropyLoss()

    softmax = Softmax()
    total_loss = 0.0
    total_batches = 0
    total_tokens = 0

    for batch in val_loader:
        logits = model.forward(batch.inputs, use_cache=False)
        probs = softmax.forward(logits)
        loss = float(loss_fn.forward(probs, batch.targets))

        if not np.isnan(loss) and not np.isinf(loss):
            total_loss += loss
            total_batches += 1
            total_tokens += int(batch.inputs.size)

    if total_batches == 0:
        return {"loss": 0.0, "perplexity": 1e9, "tokens": 0, "batches": 0}

    avg_loss = total_loss / total_batches
    ppl = compute_perplexity(avg_loss)

    return {
        "loss": float(avg_loss),
        "perplexity": float(ppl),
        "tokens": int(total_tokens),
        "batches": int(total_batches),
    }
