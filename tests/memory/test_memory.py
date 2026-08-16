"""
Unit tests for MemoryStore, MemoryRetriever, MemorySummarizer, and MemoryManager.
"""

import os
import shutil
import tempfile
import unittest
from nysi.memory.memory import MemoryManager
from nysi.memory.store import MemoryItem, MemoryStore


class TestMemory(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.temp_dir, "memory_store.json")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_memory_store_persistence(self) -> None:
        store = MemoryStore(filepath=self.db_path)
        item = MemoryItem(content="User prefers Python.", importance=1.5)
        mem_id = store.store(item)

        self.assertEqual(len(store.list_all()), 1)

        # Reload from disk
        new_store = MemoryStore(filepath=self.db_path)
        loaded = new_store.get(mem_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.content, "User prefers Python.")

    def test_memory_manager_remember_and_recall(self) -> None:
        mgr = MemoryManager(filepath=self.db_path)
        mgr.remember("User prefers Python language.", importance=2.0)
        mgr.remember("User lives in New York.", importance=1.0)

        results = mgr.recall("preferred programming language", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertIn("Python", results[0].content)

    def test_memory_forget_and_clear(self) -> None:
        mgr = MemoryManager(filepath=self.db_path)
        mem_id = mgr.remember("Temporary memory.")
        self.assertTrue(mgr.forget(mem_id))
        self.assertEqual(len(mgr.recall("Temporary")), 0)


if __name__ == "__main__":
    unittest.main()
