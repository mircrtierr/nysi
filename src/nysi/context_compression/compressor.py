"""
ContextCompressor enforcing system prompt preservation and dynamic token budgeting.
"""

from dataclasses import dataclass
from typing import Sequence
from nysi.context_compression.importance import ContextSegment, ImportanceScorer
from nysi.context_compression.strategies import remove_redundant_sentences, summarize_segment_group


@dataclass
class CompressionResult:
    """Output package of context compression operation."""

    compressed_segments: list[ContextSegment]
    original_token_estimate: int
    compressed_token_estimate: int
    compression_ratio: float
    system_prompt_preserved: bool


class ContextCompressor:
    """
    Intelligent Dynamic Context Compressor preserving system instructions and recent conversation state.
    """

    def __init__(self, target_max_tokens: int = 256) -> None:
        self.target_max_tokens = target_max_tokens

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Rough token estimate based on word count."""
        return max(1, len(text.split()))

    def compress(
        self,
        segments: Sequence[ContextSegment],
        query: str | None = None,
        max_tokens: int | None = None,
    ) -> CompressionResult:
        """
        Compresses input segments to fit within max_tokens budget:
        1. Always preserves system prompts.
        2. Scores remaining segments by importance (recency + query overlap).
        3. Prunes or summarizes lower-importance segments.
        """
        budget = max_tokens if max_tokens is not None else self.target_max_tokens
        total_segs = len(segments)

        # Estimate original tokens
        orig_tokens = sum(self.estimate_tokens(s.text) for s in segments)

        system_segments: list[ContextSegment] = []
        non_system_segments: list[ContextSegment] = []

        for s in segments:
            if s.role == "system":
                system_segments.append(s)
            else:
                non_system_segments.append(s)

        # Deduplicate sentences in non-system segments
        for s in non_system_segments:
            s.text = remove_redundant_sentences(s.text)

        # Calculate importance scores
        scored_segs: list[tuple[float, ContextSegment]] = []
        for s in non_system_segments:
            score = ImportanceScorer.score_segment(s, total_segs, query=query)
            scored_segs.append((score, s))

        # Sort non-system segments by score descending
        scored_segs.sort(key=lambda x: x[0], reverse=True)

        kept_segments: list[ContextSegment] = list(system_segments)
        used_tokens = sum(self.estimate_tokens(s.text) for s in system_segments)

        # Keep highest importance non-system segments
        selected_non_system: list[ContextSegment] = []
        for score, seg in scored_segs:
            seg_tokens = self.estimate_tokens(seg.text)
            if used_tokens + seg_tokens <= budget:
                selected_non_system.append(seg)
                used_tokens += seg_tokens

        # Restore original chronological sequence order
        selected_non_system.sort(key=lambda s: s.recency_index)
        kept_segments.extend(selected_non_system)

        final_tokens = sum(self.estimate_tokens(s.text) for s in kept_segments)
        ratio = (orig_tokens / float(final_tokens)) if final_tokens > 0 else 1.0

        return CompressionResult(
            compressed_segments=kept_segments,
            original_token_estimate=orig_tokens,
            compressed_token_estimate=final_tokens,
            compression_ratio=ratio,
            system_prompt_preserved=len(system_segments) > 0,
        )
