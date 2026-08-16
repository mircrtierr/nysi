"""
Unit tests for CodeChunker structure-aware and line-based chunking.
"""

import unittest
from nysi.codebase.chunker import CodeChunker


class TestChunker(unittest.TestCase):

    def setUp(self) -> None:
        self.chunker = CodeChunker(max_characters=500, overlap_lines=1)

    def test_structure_aware_python_symbol_chunking(self) -> None:
        code = (
            "class UserService:\n"
            "    def get_user(self, user_id: int):\n"
            "        return {'id': user_id}\n\n"
            "def global_helper():\n"
            "    return 'ok'\n"
        )

        chunks = self.chunker.chunk_file("user.py", code, "python")
        self.assertGreaterEqual(len(chunks), 2)

        sym_names = [c.symbol_name for c in chunks if c.symbol_name]
        self.assertIn("UserService", sym_names)
        self.assertIn("get_user", sym_names)
        self.assertIn("global_helper", sym_names)

    def test_fallback_line_based_chunking(self) -> None:
        code = "\n".join([f"line {i} = {i}" for i in range(1, 100)])
        chunks = self.chunker.chunk_file("data.txt", code, "unknown")

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].symbol_type, "code_block")


if __name__ == "__main__":
    unittest.main()
