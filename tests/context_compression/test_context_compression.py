"""
Unit tests for ContextCompressor, ImportanceScorer, and HierarchicalMemoryManager.
"""

import unittest
from nysi.context_compression.compressor import ContextCompressor
from nysi.context_compression.importance import ContextSegment, ImportanceScorer
from nysi.memory.hierarchical_memory import HierarchicalMemoryManager


class TestContextCompression(unittest.TestCase):

    def test_importance_scoring_system_priority(self) -> None:
        seg_sys = ContextSegment(text="System instructions", role="system")
        seg_user = ContextSegment(text="User query", role="user")

        score_sys = ImportanceScorer.score_segment(seg_sys, total_segments=2)
        score_user = ImportanceScorer.score_segment(seg_user, total_segments=2)

        self.assertEqual(score_sys, 10.0)
        self.assertLess(score_user, score_sys)

    def test_context_compressor_preserves_system_prompt(self) -> None:
        compressor = ContextCompressor(target_max_tokens=10)
        segments = [
            ContextSegment(text="You are NYSI system assistant.", role="system", recency_index=0),
            ContextSegment(text="Long user turn with many unnecessary words to force pruning.", role="user", recency_index=1),
        ]

        res = compressor.compress(segments, max_tokens=10)
        self.assertTrue(res.system_prompt_preserved)
        self.assertEqual(res.compressed_segments[0].role, "system")

    def test_hierarchical_memory_manager(self) -> None:
        hmm = HierarchicalMemoryManager()
        hmm.add("Working fact: User prefers Python.", tier="working", importance=2.0)
        hmm.add("Short term fact: Project is NYSI.", tier="short_term", importance=1.0)

        retrieved = hmm.retrieve("Python", top_k=1)
        self.assertEqual(len(retrieved), 1)
        self.assertIn("Python", retrieved[0])

        count = hmm.compress_working_memory()
        self.assertEqual(count, 1)
        self.assertEqual(len(hmm.working_memory), 0)
        self.assertGreater(len(hmm.short_term_memory), 0)


if __name__ == "__main__":
    unittest.main()
