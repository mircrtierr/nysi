"""
AgentNode Data Model representing a node step in an Agent DAG.
"""

from dataclasses import asdict, dataclass, field
import time
from typing import Any


@dataclass
class AgentNode:
    """A task node within an Agent Execution DAG."""

    node_id: str
    assigned_agent: str
    objective: str
    dependencies: list[str] = field(default_factory=list)
    input_data: str = ""
    output_data: str = ""
    status: str = "pending"  # "pending", "running", "completed", "failed"
    fallback_agent: str | None = None
    timeout_sec: float = 10.0
    max_retries: int = 2
    retry_count: int = 0
    error: str | None = None

    def mark_completed(self, output: str) -> None:
        """Marks node as completed with output result."""
        self.status = "completed"
        self.output_data = output

    def mark_failed(self, err_msg: str) -> None:
        """Marks node as failed with error description."""
        self.status = "failed"
        self.error = err_msg

    def to_dict(self) -> dict[str, Any]:
        """Serializes node information to dictionary."""
        return asdict(self)
