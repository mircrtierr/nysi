"""
Inter-Process Communication Channels and Message Bus Protocol.
"""

from queue import Empty, Queue
from typing import Any
from nysi.distributed.messages import DistributedMessage


class MessageBus:
    """
    Standard library inter-process message bus routing DistributedMessage instances across worker ranks.
    """

    def __init__(self, world_size: int = 4) -> None:
        self.world_size = world_size
        self.queues: dict[int, Queue] = {r: Queue() for r in range(world_size)}

    def send(self, msg: DistributedMessage) -> None:
        """Enqueues message to target destination rank."""
        if msg.destination_rank in self.queues:
            self.queues[msg.destination_rank].put(msg)
        elif msg.destination_rank == -1:  # Broadcast
            for r, q in self.queues.items():
                if r != msg.source_rank:
                    q.put(msg)

    def receive(self, rank: int, timeout: float = 1.0) -> DistributedMessage | None:
        """Dequeues message for specified worker rank."""
        if rank not in self.queues:
            return None
        try:
            return self.queues[rank].get(timeout=timeout)
        except Empty:
            return None
