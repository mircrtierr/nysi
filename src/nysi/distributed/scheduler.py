"""
Distributed Task Scheduler.
"""

from typing import Any
from nysi.distributed.topology import Topology
from nysi.distributed.worker import WorkerStatus


class TaskScheduler:
    """
    Schedules task partitions across available ready workers in cluster.
    """

    def __init__(self, topology: Topology) -> None:
        self.topology = topology

    def schedule_task(self, task_name: str, payload: Any) -> dict[int, Any]:
        """
        Distributes task across active worker ranks.
        """
        active_ranks = self.topology.get_active_ranks()
        if not active_ranks:
            raise RuntimeError("No active ready workers available in cluster topology")

        assignments: dict[int, Any] = {}
        for rank in active_ranks:
            worker = self.topology.get_worker(rank)
            if worker is not None:
                worker.set_status(WorkerStatus.BUSY, task=task_name)
                assignments[rank] = payload

        return assignments
