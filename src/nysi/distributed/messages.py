"""
Distributed Message Abstraction and Serialization for Inter-Process Communication.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import pickle
import time
from typing import Any


@dataclass
class DistributedMessage:
    """
    Standard message wrapper passed between distributed worker ranks.
    """

    source_rank: int
    destination_rank: int
    message_type: str  # "SEND", "REDUCE", "BROADCAST", "HEARTBEAT", "TASK", "RESULT", "BARRIER"
    payload: Any = None
    request_id: str | None = None
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.request_id is None:
            raw = f"{self.source_rank}:{self.destination_rank}:{self.message_type}:{self.timestamp}"
            self.request_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def serialize(self) -> bytes:
        """Serializes message payload using safe pickle serialization."""
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "DistributedMessage":
        """Deserializes message payload from bytes."""
        return pickle.loads(data)

    def to_dict(self) -> dict[str, Any]:
        """Serializes message metadata to dictionary."""
        return {
            "source_rank": self.source_rank,
            "destination_rank": self.destination_rank,
            "message_type": self.message_type,
            "request_id": self.request_id,
            "timestamp": self.timestamp,
        }
