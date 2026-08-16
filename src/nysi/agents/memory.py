"""
Agent-Scoped Memory Access Control.
"""

from typing import Any
from nysi.agents.schema import AgentDefinition
from nysi.memory.memory import MemoryManager


class AgentMemoryContext:
    """
    Wraps MemoryManager with agent capability permissions.
    """

    def __init__(self, memory_mgr: MemoryManager | None, agent_def: AgentDefinition) -> None:
        self.memory_mgr = memory_mgr
        self.agent_def = agent_def

    def recall(self, query: str, top_k: int = 3) -> list[str]:
        """Recalls memories if agent has can_use_memory capability."""
        if not self.agent_def.capabilities.can_use_memory or self.memory_mgr is None:
            return []
        memories = self.memory_mgr.recall(query, top_k=top_k)
        return [m.content for m in memories]
