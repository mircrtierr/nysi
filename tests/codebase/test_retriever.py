"""
Unit tests for CodeRetriever similarity ranking and symbol match boosting.
"""

import unittest
from nysi.codebase.chunker import CodeChunk
from nysi.codebase.index import CodeIndex
from nysi.codebase.retriever import CodeRetriever


class TestRetriever(unittest.TestCase):

    def setUp(self) -> None:
        self.index = CodeIndex()

        c1 = CodeChunk(
            chunk_id="c1",
            file_path="app/models/student.py",
            language="python",
            symbol_name="Student",
            symbol_type="class",
            start_line=1,
            end_line=10,
            parent_symbol=None,
            source_code="class Student:\n    def __init__(self, name):\n        self.name = name",
        )
        c2 = CodeChunk(
            chunk_id="c2",
            file_path="app/controllers/attendance.py",
            language="python",
            symbol_name="AttendanceController",
            symbol_type="class",
            start_line=1,
            end_line=15,
            parent_symbol=None,
            source_code="class AttendanceController:\n    def record_attendance(self):\n        pass",
        )

        self.index.add(c1)
        self.index.add(c2)
        self.index.build_index()

        self.retriever = CodeRetriever(self.index)

    def test_symbol_boost_retrieval(self) -> None:
        results = self.retriever.retrieve("Where is student record stored?", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk.symbol_name, "Student")

    def test_attendance_retrieval(self) -> None:
        results = self.retriever.retrieve("attendance controller endpoints", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].chunk.symbol_name, "AttendanceController")


if __name__ == "__main__":
    unittest.main()
