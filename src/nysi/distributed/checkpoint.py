"""
Distributed Checkpointing and Fault Recovery.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import pickle
import time
from typing import Any
import numpy as np


@dataclass
class DistributedCheckpointMetadata:
    """Metadata payload stored inside a distributed checkpoint."""

    world_size: int
    rank: int
    step: int
    epoch: int
    tensor_parallel_dim: int = 1
    pipeline_stages: int = 1
    timestamp: float = field(default_factory=time.time)


def save_distributed_checkpoint(
    filepath: str,
    weights: dict[str, np.ndarray],
    metadata: DistributedCheckpointMetadata,
    optimizer_state: dict[str, Any] | None = None,
) -> str:
    """
    Saves a rank-partitioned distributed checkpoint to disk.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    payload = {
        "metadata": asdict(metadata),
        "weights": weights,
        "optimizer_state": optimizer_state or {},
    }

    with open(filepath, "wb") as f:
        pickle.dump(payload, f)

    return filepath


def load_distributed_checkpoint(filepath: str) -> tuple[dict[str, np.ndarray], DistributedCheckpointMetadata, dict[str, Any]]:
    """
    Loads a rank-partitioned distributed checkpoint from disk.

    Returns:
        tuple of (weights, metadata, optimizer_state)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Distributed checkpoint not found: {filepath}")

    with open(filepath, "rb") as f:
        payload = pickle.load(f)

    meta_dict = payload["metadata"]
    metadata = DistributedCheckpointMetadata(
        world_size=meta_dict["world_size"],
        rank=meta_dict["rank"],
        step=meta_dict["step"],
        epoch=meta_dict["epoch"],
        tensor_parallel_dim=meta_dict.get("tensor_parallel_dim", 1),
        pipeline_stages=meta_dict.get("pipeline_stages", 1),
        timestamp=meta_dict.get("timestamp", time.time()),
    )

    return payload["weights"], metadata, payload.get("optimizer_state", {})
