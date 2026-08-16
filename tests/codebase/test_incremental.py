"""
Unit tests for IncrementalIndexer SHA-256 fingerprinting and change detection.
"""

import os
import shutil
import tempfile
import unittest
from nysi.codebase.incremental import IncrementalIndexer
from nysi.codebase.index import CodeIndex
from nysi.codebase.repository import RepositoryScanner


class TestIncremental(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.nysi_dir = os.path.join(self.temp_dir, ".nysi")
        self.file1 = os.path.join(self.temp_dir, "f1.py")

        with open(self.file1, "w", encoding="utf-8") as f:
            f.write("def func1(): pass\n")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_incremental_indexing_skips_unchanged_and_detects_changes(self) -> None:
        index = CodeIndex()
        indexer = IncrementalIndexer(index)

        # 1. Initial Scan & Index
        scanner = RepositoryScanner(self.temp_dir)
        repo1 = scanner.scan()
        stats1 = indexer.update_index(repo1, self.nysi_dir)

        self.assertEqual(stats1["new_files"], 1)
        self.assertEqual(stats1["unchanged_files"], 0)

        # 2. Second Scan (No Changes) -> Should skip re-parsing
        repo2 = scanner.scan()
        stats2 = indexer.update_index(repo2, self.nysi_dir)

        self.assertEqual(stats2["new_files"], 0)
        self.assertEqual(stats2["unchanged_files"], 1)

        # 3. Modify File -> Should detect modification
        with open(self.file1, "w", encoding="utf-8") as f:
            f.write("def func1(): return 'modified'\n")

        repo3 = scanner.scan()
        stats3 = indexer.update_index(repo3, self.nysi_dir)

        self.assertEqual(stats3["modified_files"], 1)

        # 4. Delete File -> Should detect deletion
        os.remove(self.file1)
        repo4 = scanner.scan()
        stats4 = indexer.update_index(repo4, self.nysi_dir)

        self.assertEqual(stats4["deleted_files"], 1)
        self.assertEqual(stats4["total_indexed_chunks"], 0)


if __name__ == "__main__":
    unittest.main()
