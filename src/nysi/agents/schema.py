"""
Multi-Agent Orchestration Engine Schemas and Data Models.
"""

from dataclasses import asdict, dataclass, field
import hashlib
import time
from typing import Any, Sequence


@dataclass
class AgentCapability:
    """Capability permission flag for an Agent."""

    can_use_tools: bool = True
    can_use_rag: bool = True
    can_use_memory: bool = True
    can_generate: bool = True


@dataclass
class AgentDefinition:
    """Definition of a specialized Agent persona and capability configuration."""

    name: str
    description: str
    system_prompt: str
    capabilities: AgentCapability = field(default_factory=AgentCapability)
    allowed_tools: list[str] = field(default_factory=list)
    max_iterations: int = 5
    temperature: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        """Serializes AgentDefinition to dictionary."""
        return asdict(self)


@dataclass
class AgentMessage:
    """Inter-agent structured message."""

    task_id: str
    from_agent: str
    to_agent: str
    message_type: str  # "request", "result", "error", "info"
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Serializes AgentMessage to dictionary."""
        return asdict(self)
