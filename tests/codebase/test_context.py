"""
Unit tests for ContextBuilder prompt formatting and duplicate chunk removal.
"""

import unittest
from nysi.codebase.chunker import CodeChunk
from nysi.codebase.context import ContextBuilder
from nysi.codebase.retriever import RankedCodeContext


class TestContext(unittest.TestCase):

    def test_context_building_and_duplicate_removal(self) -> None:
        c1 = CodeChunk(
            chunk_id="c1",
            file_path="src/main.py",
            language="python",
            symbol_name="main",
            symbol_type="function",
            start_line=1,
            end_line=5,
            parent_symbol=None,
            source_code="def main(): print('hello')",
        )

        r1 = RankedCodeContext(chunk=c1, score=0.9, rank=1, reason="Exact match")
        r2 = RankedCodeContext(chunk=c1, score=0.9, rank=2, reason="Duplicate match")

        builder = ContextBuilder(max_context_characters=1000)
        prompt = builder.build("Where is main?", [r1, r2])

        self.assertIn("SYSTEM CONTEXT:", prompt)
        self.assertIn("src/main.py:1-5", prompt)
        self.assertIn("USER QUESTION:", prompt)
        # Should contain src/main.py header only once due to duplicate removal
        self.assertEqual(prompt.count("--- src/main.py:1-5"), 1)


if __name__ == "__main__":
    unittest.main()
