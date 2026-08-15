"""
Checkpoint Save and Load utilities for NYSI model, optimizer, scheduler, and step metadata.
"""

import os
import pickle
from typing import Any
from nysi.nn.layers import Layer


def save_checkpoint(
    filepath: str,
    model: Layer,
    optimizer: Any,
    scheduler: Any = None,
    step: int = 0,
    config: dict[str, Any] | None = None,
) -> None:
    """
    Saves model parameters, optimizer state, scheduler state, step count, and config metadata to disk.
    """
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

    checkpoint = {
        "model_params": [p.data.copy() for p in model.parameters()],
        "optimizer_state": optimizer.state_dict() if hasattr(optimizer, "state_dict") else None,
        "scheduler_state": scheduler.state_dict() if scheduler and hasattr(scheduler, "state_dict") else None,
        "step": step,
        "config": config or {},
    }

    with open(filepath, "wb") as f:
        pickle.dump(checkpoint, f)


def load_checkpoint(
    filepath: str,
    model: Layer,
    optimizer: Any = None,
    scheduler: Any = None,
) -> dict[str, Any]:
    """
    Loads model parameters, optimizer state, and scheduler state from disk.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    with open(filepath, "rb") as f:
        checkpoint = pickle.load(f)

    # Load model parameter data
    model_params = model.parameters()
    saved_params = checkpoint["model_params"]

    if len(model_params) != len(saved_params):
        raise ValueError(
            f"Model parameter count mismatch: expected {len(model_params)}, got {len(saved_params)} in checkpoint"
        )

    for p, saved_data in zip(model_params, saved_params):
        p.data[...] = saved_data[...]

    # Load optimizer state if provided
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    # Load scheduler state if provided
    if scheduler is not None and checkpoint.get("scheduler_state") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    return {
        "step": checkpoint.get("step", 0),
        "config": checkpoint.get("config", {}),
    }
