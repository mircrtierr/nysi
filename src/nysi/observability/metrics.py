"""
Observability Subsystem for tracking Runtime, Worker, Inference, Agent, and Context metrics.
"""

from dataclasses import asdict, dataclass, field
import csv
import io
import json
import time
from typing import Any


@dataclass
class RuntimeMetrics:
    """Consolidated observability metrics package."""

    total_requests: int = 0
    total_tokens_generated: int = 0
    avg_latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    active_workers: int = 4
    worker_failures: int = 0
    context_compression_ratio: float = 1.0
    agent_dag_completion_rate: float = 1.0
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Serializes metrics to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Serializes metrics to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def to_csv(self) -> str:
        """Serializes metrics to CSV string."""
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(self.to_dict().keys()))
        writer.writeheader()
        writer.writerow(self.to_dict())
        return output.getvalue()
