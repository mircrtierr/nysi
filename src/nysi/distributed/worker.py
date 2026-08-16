"""
DistributedWorker Process Abstraction and Lifecycle Management.
"""

from dataclasses import asdict, dataclass, field
import os
import socket
import time
from typing import Any


class WorkerStatus:
    STARTING = "STARTING"
    READY = "READY"
    BUSY = "BUSY"
    FAILED = "FAILED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"


@dataclass
class DistributedWorker:
    """
    Independent Worker process abstraction managing rank, state, task execution, and heartbeats.
    """

    worker_id: str
    rank: int
    world_size: int
    hostname: str = field(default_factory=socket.gethostname)
    pid: int = field(default_factory=os.getpid)
    status: str = WorkerStatus.STARTING
    current_task: str | None = None
    capabilities: list[str] = field(default_factory=lambda: ["tensor_parallel", "pipeline_parallel"])
    last_heartbeat: float = field(default_factory=time.time)

    def report_heartbeat(self, cpu_util: float = 0.0, ram_usage_mb: float = 64.0) -> dict[str, Any]:
        """Reports current worker status payload."""
        self.last_heartbeat = time.time()
        return {
            "worker_id": self.worker_id,
            "rank": self.rank,
            "world_size": self.world_size,
            "hostname": self.hostname,
            "pid": self.pid,
            "status": self.status,
            "current_task": self.current_task,
            "cpu_utilization_pct": cpu_util,
            "ram_usage_mb": ram_usage_mb,
            "timestamp": self.last_heartbeat,
        }

    def set_status(self, new_status: str, task: str | None = None) -> None:
        """Updates worker status and active task description."""
        self.status = new_status
        self.current_task = task
        self.last_heartbeat = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Serializes worker information to dictionary."""
        return asdict(self)
