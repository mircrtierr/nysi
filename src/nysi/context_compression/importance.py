"""
Context Segment Importance Scoring using deterministic signals.
"""

from dataclasses import dataclass
import re
from typing import Sequence


@dataclass
class ContextSegment:
    """A segment of context (e.g. system prompt, user turn, assistant turn, retrieved document)."""

    text: str
    role: str = "user"  # "system", "user", "assistant", "context"
    recency_index: int = 0  # Higher index = more recent
    explicit_importance: float = 1.0


class ImportanceScorer:
    """
    Computes deterministic importance scores for context segments based on:
    - Role Priority (system prompts highest priority!)
    - Recency (recent turns weighted higher)
    - Query Overlap (keyword matches)
    - Explicit Importance Weights
    """

    @classmethod
    def score_segment(
        cls,
        segment: ContextSegment,
        total_segments: int,
        query: str | None = None,
    ) -> float:
        """Computes composite importance score in range [0.0, 10.0]."""

        # 1. System Prompt Preservation Priority
        if segment.role == "system":
            return 10.0  # System prompts are never pruned!

        score = 1.0

        # 2. Recency Factor (Linear weight in range [0.5, 2.0])
        if total_segments > 0:
            recency_weight = 0.5 + 1.5 * (segment.recency_index / float(total_segments))
            score *= recency_weight

        # 3. Query Overlap Factor
        if query:
            q_words = set(re.findall(r"\b\w+\b", query.lower()))
            seg_words = set(re.findall(r"\b\w+\b", segment.text.lower()))
            matches = q_words.intersection(seg_words)
            if matches:
                score += 1.5 * len(matches)

        # 4. Explicit Importance Factor
        score *= max(0.1, segment.explicit_importance)

        return round(score, 4)
