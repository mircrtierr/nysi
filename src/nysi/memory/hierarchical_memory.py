"""
Hierarchical Memory Manager: Working Memory -> Short-Term Memory -> Compression -> Long-Term Memory.
"""

from dataclasses import dataclass, field
import time
from typing import Any, Sequence
from nysi.context_compression.compressor import ContextCompressor, ContextSegment
from nysi.memory.memory import MemoryManager
from nysi.memory.store import MemoryItem


@dataclass
class HierarchicalMemoryItem:
    """Entry stored within HierarchicalMemoryManager."""

    content: str
    tier: str = "working"  # "working", "short_term", "long_term"
    importance: float = 1.0
    recency_timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class HierarchicalMemoryManager:
    """
    Hierarchical Memory System managing Working, Short-Term, Compressed, and Long-Term Persistent Memory.
    """

    def __init__(self, persistent_memory_mgr: MemoryManager | None = None) -> None:
        self.working_memory: list[HierarchicalMemoryItem] = []
        self.short_term_memory: list[HierarchicalMemoryItem] = []
        self.long_term_memory = persistent_memory_mgr if persistent_memory_mgr is not None else MemoryManager()
        self.compressor = ContextCompressor(target_max_tokens=128)

    def add(self, content: str, tier: str = "working", importance: float = 1.0) -> None:
        """Adds a memory item to the specified tier."""
        item = HierarchicalMemoryItem(content=content, tier=tier, importance=importance)
        if tier == "working":
            self.working_memory.append(item)
        elif tier == "short_term":
            self.short_term_memory.append(item)
        elif tier == "long_term":
            self.long_term_memory.remember(content, importance=importance)

    def promote(self, item: HierarchicalMemoryItem, target_tier: str) -> None:
        """Promotes a memory item to a higher tier."""
        item.tier = target_tier
        if target_tier == "long_term":
            self.long_term_memory.remember(item.content, importance=item.importance)

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        """
        Unified memory retrieval combining working memory, short-term memory, and long-term persistent store.
        """
        results: list[tuple[float, str]] = []

        # 1. Search working memory
        for idx, item in enumerate(self.working_memory):
            if query.lower() in item.content.lower():
                results.append((10.0 + item.importance, item.content))

        # 2. Search short-term memory
        for idx, item in enumerate(self.short_term_memory):
            if query.lower() in item.content.lower():
                results.append((5.0 + item.importance, item.content))

        # 3. Search long-term persistent memory
        lt_items = self.long_term_memory.recall(query, top_k=top_k)
        for m in lt_items:
            results.append((2.0 + m.importance, m.content))

        results.sort(key=lambda x: x[0], reverse=True)
        return [text for score, text in results[:top_k]]

    def compress_working_memory(self) -> int:
        """Compresses working memory into short-term memory."""
        if not self.working_memory:
            return 0

        segs = [
            ContextSegment(text=m.content, recency_index=i, explicit_importance=m.importance)
            for i, m in enumerate(self.working_memory)
        ]
        res = self.compressor.compress(segs)

        count = len(self.working_memory)
        self.working_memory.clear()

        for s in res.compressed_segments:
            self.short_term_memory.append(
                HierarchicalMemoryItem(content=s.text, tier="short_term", importance=s.explicit_importance)
            )

        return count
