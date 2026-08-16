"""
AgentEdge Data Model representing directed dependencies between DAG nodes.
"""

from dataclasses import asdict, dataclass


@dataclass
class AgentEdge:
    """A directed dependency edge from source node to target node."""

    source_id: str
    target_id: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)
