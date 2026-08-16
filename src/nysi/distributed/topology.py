"""
Distributed Cluster Topology and Worker Rank Mapping.
"""

from typing import Any
from nysi.distributed.worker import DistributedWorker, WorkerStatus


class Topology:
    """
    Topology map tracking rank assignments, hostname mappings, and cluster mesh structure.
    """

    def __init__(self, world_size: int = 4) -> None:
        self.world_size = world_size
        self.workers: dict[int, DistributedWorker] = {}

    def register_worker(self, worker: DistributedWorker) -> None:
        """Registers worker in topology map."""
        if worker.rank < 0 or worker.rank >= self.world_size:
            raise ValueError(f"Invalid worker rank {worker.rank} for world_size {self.world_size}")
        self.workers[worker.rank] = worker

    def get_worker(self, rank: int) -> DistributedWorker | None:
        """Gets worker by rank."""
        return self.workers.get(rank)

    def get_active_ranks(self) -> list[int]:
        """Returns list of active worker ranks."""
        return [
            r for r, w in self.workers.items() if w.status in (WorkerStatus.READY, WorkerStatus.BUSY)
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serializes topology map to dictionary."""
        return {
            "world_size": self.world_size,
            "registered_workers": len(self.workers),
            "workers": {r: w.to_dict() for r, w in self.workers.items()},
        }
