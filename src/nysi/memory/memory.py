"""
MemoryManager unified interface for short-term history and long-term memory.
"""

from typing import Any
from nysi.memory.retrieval import MemoryRetriever
from nysi.memory.store import MemoryItem, MemoryStore


class MemoryManager:
    """
    High-Level Memory Subsystem Manager orchestrating persistent store and retrieval.
    """

    def __init__(self, filepath: str | None = None) -> None:
        self.store = MemoryStore(filepath=filepath)

    def remember(
        self,
        content: str,
        importance: float = 1.0,
        source: str = "user",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Stores a new memory item into long-term memory."""
        item = MemoryItem(
            content=content.strip(),
            importance=importance,
            source=source,
            metadata=metadata or {},
        )
        return self.store.store(item)

    def recall(self, query: str, top_k: int = 3) -> list[MemoryItem]:
        """Retrieves relevant memory items for query string."""
        results = MemoryRetriever.retrieve(self.store, query=query, top_k=top_k)
        return [item for item, score in results]

    def forget(self, memory_id: str) -> bool:
        """Deletes a memory item by ID."""
        return self.store.delete(memory_id)

    def clear(self) -> None:
        """Clears all stored memories."""
        self.store.clear()
