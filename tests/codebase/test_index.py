"""
Unit tests for CodeIndex TF-IDF vector computation and disk persistence.
"""

import os
import shutil
import tempfile
import unittest
from nysi.codebase.chunker import CodeChunk
from nysi.codebase.index import CodeIndex, tokenize_code_identifier


class TestIndex(unittest.TestCase):

    def test_identifier_tokenization(self) -> None:
        tokens = tokenize_code_identifier("getUserProfile_by_id")
        self.assertIn("get", tokens)
        self.assertIn("user", tokens)
        self.assertIn("profile", tokens)
        self.assertIn("id", tokens)

    def test_index_add_remove_and_tfidf_matrix(self) -> None:
        index = CodeIndex()

        c1 = CodeChunk(
            chunk_id="c1",
            file_path="app/auth.py",
            language="python",
            symbol_name="login_user",
            symbol_type="function",
            start_line=1,
            end_line=5,
            parent_symbol=None,
            source_code="def login_user(username, password):\n    return authenticate(username, password)",
        )
        c2 = CodeChunk(
            chunk_id="c2",
            file_path="app/db.py",
            language="python",
            symbol_name="connect_database",
            symbol_type="function",
            start_line=1,
            end_line=5,
            parent_symbol=None,
            source_code="def connect_database(uri):\n    return create_connection(uri)",
        )

        index.add(c1)
        index.add(c2)
        index.build_index()

        self.assertIsNotNone(index.tfidf_matrix)
        self.assertEqual(index.tfidf_matrix.shape[0], 2)

        q_vec = index.query_vector("login authentication")
        self.assertIsNotNone(q_vec)

    def test_index_persistence_save_load(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            index = CodeIndex()
            c1 = CodeChunk(
                chunk_id="c1",
                file_path="src/main.py",
                language="python",
                symbol_name="main",
                symbol_type="function",
                start_line=1,
                end_line=3,
                parent_symbol=None,
                source_code="def main(): print('hello')",
            )
            index.add(c1)
            index.save(temp_dir)

            fresh_index = CodeIndex()
            fresh_index.load(temp_dir)

            self.assertEqual(len(fresh_index.chunks), 1)
            self.assertEqual(fresh_index.chunks[0].symbol_name, "main")
            self.assertIsNotNone(fresh_index.tfidf_matrix)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
