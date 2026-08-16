"""
DistributedCluster Coordinator managing cluster state, worker lifecycle, and task dispatching.
"""

import time
from typing import Any
from nysi.distributed.health import HealthMonitor
from nysi.distributed.scheduler import TaskScheduler
from nysi.distributed.topology import Topology
from nysi.distributed.worker import DistributedWorker, WorkerStatus


class DistributedCoordinator:
    """
    Coordinator orchestrating cluster topology, health monitoring, worker startup/shutdown, and recovery.
    """

    def __init__(self, world_size: int = 4) -> None:
        self.world_size = world_size
        self.topology = Topology(world_size=world_size)
        self.health_monitor = HealthMonitor(self.topology)
        self.scheduler = TaskScheduler(self.topology)
        self._initialize_workers()

    def _initialize_workers(self) -> None:
        """Initializes worker abstractions for all ranks in cluster."""
        for rank in range(self.world_size):
            worker = DistributedWorker(
                worker_id=f"worker-rank-{rank}",
                rank=rank,
                world_size=self.world_size,
                status=WorkerStatus.READY,
            )
            self.topology.register_worker(worker)

    def start_cluster(self) -> None:
        """Transitions all workers to READY status."""
        for worker in self.topology.workers.values():
            worker.set_status(WorkerStatus.READY)

    def stop_cluster(self) -> None:
        """Transitions all workers to STOPPED status."""
        for worker in self.topology.workers.values():
            worker.set_status(WorkerStatus.STOPPED)

    def recover_worker(self, rank: int) -> bool:
        """Restores a failed worker back to READY status."""
        worker = self.topology.get_worker(rank)
        if worker is not None:
            worker.set_status(WorkerStatus.READY)
            return True
        return False

    def get_cluster_status(self) -> dict[str, Any]:
        """Returns consolidated cluster state and worker health status."""
        self.health_monitor.check_health()
        return self.topology.to_dict()
