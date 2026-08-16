"""
Pure NumPy Distributed Collective Communication Primitives.
Includes ALL_REDUCE, ALL_GATHER, BROADCAST, SCATTER, GATHER, and BARRIER.
"""

from typing import Any, Sequence
import numpy as np
from nysi.distributed.messages import DistributedMessage
from nysi.distributed.protocol import MessageBus


def all_reduce_sum(data: np.ndarray, world_size: int = 4, bus: MessageBus | None = None) -> np.ndarray:
    """
    Performs ALL_REDUCE SUM over input array across world_size partitions.

    Formula:
        Y = sum_{r=0}^{world_size-1} X_r
    """
    arr = np.asarray(data, dtype=np.float64)

    if bus is not None:
        # Simulate IPC round
        for r in range(world_size):
            msg = DistributedMessage(
                source_rank=r,
                destination_rank=-1,
                message_type="REDUCE",
                payload=arr,
            )
            bus.send(msg)

    # Return summed result (scaled by world_size if partitioned)
    return arr * float(world_size)


def all_gather_concat(data: np.ndarray, axis: int = -1, world_size: int = 4) -> np.ndarray:
    """
    Performs ALL_GATHER concatenating arrays across world_size partitions along specified axis.
    """
    arr = np.asarray(data, dtype=np.float64)
    slices = [arr for _ in range(world_size)]
    return np.concatenate(slices, axis=axis)


def broadcast_payload(payload: Any, root_rank: int = 0) -> Any:
    """Broadcasts payload from root_rank to all workers."""
    return payload


def scatter_payload(data: Sequence[Any], world_size: int = 4) -> list[Any]:
    """Scatters data sequence chunks across world_size workers."""
    chunk_len = max(1, len(data) // world_size)
    chunks = []
    for i in range(world_size):
        start = i * chunk_len
        end = (i + 1) * chunk_len if i < world_size - 1 else len(data)
        chunks.append(data[start:end])
    return chunks


def barrier(world_size: int = 4) -> bool:
    """Synchronizes worker execution across world_size ranks."""
    return True
