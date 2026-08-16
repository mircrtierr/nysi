"""
Unit tests for RepositoryScanner and file metadata.
"""

import os
import shutil
import tempfile
import unittest
from nysi.codebase.repository import RepositoryScanner


class TestRepository(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.src_dir = os.path.join(self.temp_dir, "src")
        self.git_dir = os.path.join(self.temp_dir, ".git")

        os.makedirs(self.src_dir, exist_ok=True)
        os.makedirs(self.git_dir, exist_ok=True)

        with open(os.path.join(self.src_dir, "main.py"), "w", encoding="utf-8") as f:
            f.write("print('hello world')\n")

        with open(os.path.join(self.git_dir, "config"), "w", encoding="utf-8") as f:
            f.write("git config data\n")

        with open(os.path.join(self.src_dir, "data.bin"), "wb") as f:
            f.write(b"\x00\x01\x02\x03binary")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_repository_scanning_and_ignore_dirs(self) -> None:
        scanner = RepositoryScanner(self.temp_dir)
        repo = scanner.scan()

        rel_paths = [f.relative_path for f in repo.files]
        self.assertIn("src/main.py", rel_paths)
        self.assertIn("src/data.bin", rel_paths)
        self.assertNotIn(".git/config", rel_paths)

    def test_binary_detection(self) -> None:
        scanner = RepositoryScanner(self.temp_dir)
        repo = scanner.scan()

        file_map = {f.relative_path: f for f in repo.files}
        self.assertFalse(file_map["src/main.py"].is_binary)
        self.assertTrue(file_map["src/data.bin"].is_binary)

    def test_summary_statistics(self) -> None:
        scanner = RepositoryScanner(self.temp_dir)
        repo = scanner.scan()
        summary = repo.summary()

        self.assertEqual(summary["total_files"], 2)
        self.assertEqual(summary["languages"]["python"], 1)


if __name__ == "__main__":
    unittest.main()
