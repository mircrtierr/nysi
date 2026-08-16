"""
GraphState tracking node execution outputs, errors, and timing metadata.
"""

from dataclasses import dataclass, field
import time
from typing import Any


@dataclass
class GraphState:
    """Consolidated state payload of an AgentGraph execution run."""

    graph_id: str
    outputs: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    execution_time_sec: float = 0.0
    status: str = "pending"
