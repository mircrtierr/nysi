"""
Unit tests for PatchEngine diff generation, validation, and dry-run application.
"""

import os
import shutil
import tempfile
import unittest
from nysi.agent.patcher import PatchEngine


class TestPatcher(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.target_file = os.path.join(self.temp_dir, "sample.py")
        with open(self.target_file, "w", encoding="utf-8") as f:
            f.write("def foo():\n    return 1\n")
        self.engine = PatchEngine()

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_diff_generation_and_validation(self) -> None:
        orig = "def foo():\n    return 1\n"
        new = "def foo():\n    return 2\n"

        patch = self.engine.create_patch("sample.py", orig, new, "Update return value")
        self.assertIn("def foo():", patch.diff)
        self.assertIn("-    return 1", patch.diff)
        self.assertIn("+    return 2", patch.diff)

        valid, msg = self.engine.validate_patch(patch, self.temp_dir)
        self.assertTrue(valid)

    def test_stale_content_patch_rejection(self) -> None:
        orig_stale = "def foo():\n    return 999\n"  # Does not match file on disk
        new = "def foo():\n    return 2\n"

        patch = self.engine.create_patch("sample.py", orig_stale, new)
        valid, msg = self.engine.validate_patch(patch, self.temp_dir)
        self.assertFalse(valid)
        self.assertIn("content on disk has changed", msg)

    def test_dry_run_patch_application(self) -> None:
        orig = "def foo():\n    return 1\n"
        new = "def foo():\n    return 2\n"
        patch = self.engine.create_patch("sample.py", orig, new)

        success, msg = self.engine.apply_patch(patch, self.temp_dir, dry_run=True)
        self.assertTrue(success)
        self.assertIn("Dry-run", msg)

        # Verify disk content was NOT modified
        with open(self.target_file, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), orig)


if __name__ == "__main__":
    unittest.main()
