"""
Unit tests for ToolRegistry and tool execution.
"""

import os
import shutil
import tempfile
import unittest
from nysi.agent.tools import ToolRegistry


class TestTools(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.src_file = os.path.join(self.temp_dir, "test.txt")
        with open(self.src_file, "w", encoding="utf-8") as f:
            f.write("hello world\n")
        self.tools = ToolRegistry(self.temp_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_repository_scan_tool(self) -> None:
        res = self.tools.execute("repository_scan")
        self.assertTrue(res.success)
        self.assertIn("Total Files", res.output)

    def test_get_file_tool(self) -> None:
        res = self.tools.execute("get_file", relative_path="test.txt")
        self.assertTrue(res.success)
        self.assertEqual(res.output, "hello world\n")

    def test_write_file_tool(self) -> None:
        res = self.tools.execute("write_file", relative_path="new.txt", content="new content")
        self.assertTrue(res.success)
        with open(os.path.join(self.temp_dir, "new.txt"), "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), "new content")


if __name__ == "__main__":
    unittest.main()
