"""
Worker Health and Heartbeat Monitor for Fault Detection.
"""

import time
from typing import Any
from nysi.distributed.topology import Topology
from nysi.distributed.worker import WorkerStatus


class HealthMonitor:
    """
    Monitors worker heartbeats and flags timed-out workers as FAILED.
    """

    def __init__(self, topology: Topology, heartbeat_timeout_sec: float = 5.0) -> None:
        self.topology = topology
        self.timeout_sec = heartbeat_timeout_sec

    def check_health(self) -> dict[int, str]:
        """
        Checks all registered workers and updates status of stale workers to FAILED.

        Returns:
            map of rank to status
        """
        now = time.time()
        statuses: dict[int, str] = {}

        for rank, worker in self.topology.workers.items():
            if worker.status in (WorkerStatus.READY, WorkerStatus.BUSY):
                if now - worker.last_heartbeat > self.timeout_sec:
                    worker.set_status(WorkerStatus.FAILED, task="Heartbeat Timeout")
            statuses[rank] = worker.status

        return statuses
