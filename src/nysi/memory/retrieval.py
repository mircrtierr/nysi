"""
Memory Retrieval matching query text against MemoryStore entries using term overlap and importance scoring.
"""

import re
from typing import Sequence
from nysi.memory.store import MemoryItem, MemoryStore


def tokenize_words(text: str) -> set[str]:
    """Tokenizes text into lowercase word tokens."""
    return set(re.findall(r"\b\w+\b", text.lower()))


class MemoryRetriever:
    """
    Retrieves relevant long-term memory entries based on query relevance and importance weighting.
    """

    @staticmethod
    def retrieve(
        store: MemoryStore,
        query: str,
        top_k: int = 3,
        minimum_score: float = 0.0,
    ) -> list[tuple[MemoryItem, float]]:
        """
        Retrieves top-k relevant MemoryItem instances matching query text.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        items = store.list_all()
        if not items or not query.strip():
            return []

        q_tokens = tokenize_words(query)
        if not q_tokens:
            return []

        candidates: list[tuple[float, MemoryItem]] = []
        for item in items:
            item_tokens = tokenize_words(item.content)
            matches = q_tokens.intersection(item_tokens)
            if not matches:
                continue

            # Score = (matched_terms / query_terms) * importance
            overlap = len(matches) / float(len(q_tokens))
            score = overlap * float(item.importance)

            if score >= minimum_score:
                candidates.append((score, item))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [(item, score) for score, item in candidates[:top_k]]
