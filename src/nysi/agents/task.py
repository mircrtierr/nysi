"""
AgentTask Data Model tracking step objectives, status, and outputs.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import time
from typing import Any


@dataclass
class AgentTask:
    """A discrete task step assigned to a specialized agent."""

    objective: str
    assigned_agent: str
    task_id: str | None = None
    input_data: str = ""
    status: str = "pending"  # "pending", "in_progress", "completed", "failed"
    result: str = ""
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    completed_at: float | None = None

    def __post_init__(self) -> None:
        if self.task_id is None:
            raw = f"{self.objective}:{self.assigned_agent}:{self.created_at}"
            self.task_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def mark_completed(self, result_text: str) -> None:
        """Marks task as completed with output result."""
        self.status = "completed"
        self.result = result_text.strip()
        self.completed_at = time.time()

    def mark_failed(self, error_msg: str) -> None:
        """Marks task as failed with error description."""
        self.status = "failed"
        self.error = error_msg.strip()
        self.completed_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        """Serializes AgentTask to dictionary."""
        return asdict(self)
