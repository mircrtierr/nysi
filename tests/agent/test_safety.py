"""
Unit tests for Repository Sandboxing and Path Safety.
"""

import os
import tempfile
import unittest
from nysi.agent.safety import validate_repository_path


class TestSafety(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()

    def test_valid_path_inside_repo(self) -> None:
        abs_p, rel_p = validate_repository_path(self.temp_dir, "src/main.py")
        self.assertTrue(abs_p.startswith(os.path.abspath(self.temp_dir)))
        self.assertEqual(rel_p, "src/main.py")

    def test_reject_path_traversal_outside_repo(self) -> None:
        with self.assertRaises(PermissionError):
            validate_repository_path(self.temp_dir, "../outside.py")

    def test_reject_protected_dirs(self) -> None:
        with self.assertRaises(PermissionError):
            validate_repository_path(self.temp_dir, ".git/config")
        with self.assertRaises(PermissionError):
            validate_repository_path(self.temp_dir, ".nysi/index.json")


if __name__ == "__main__":
    unittest.main()
