"""
Context Compression Strategies: Turn Pruning, Redundancy Removal, and Summarization.
"""

import re
from typing import Sequence
from nysi.context_compression.importance import ContextSegment, ImportanceScorer


def remove_redundant_sentences(text: str) -> str:
    """Removes duplicated sentences within text block."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    seen: set[str] = set()
    cleaned: list[str] = []

    for s in sentences:
        s_clean = s.strip().lower()
        if s_clean and s_clean not in seen:
            seen.add(s_clean)
            cleaned.append(s.strip())

    return " ".join(cleaned)


def summarize_segment_group(segments: Sequence[ContextSegment]) -> ContextSegment:
    """Combines multiple ContextSegments into a single summary segment."""
    text_blocks = [s.text for s in segments if s.role != "system"]
    combined = " ".join(text_blocks)
    summary_text = f"[Summary of {len(segments)} turns: {combined[:120]}...]"
    return ContextSegment(text=summary_text, role="context", recency_index=0, explicit_importance=1.2)
