"""
Unit tests for Paged KV Cache (KVPagePool, BlockTable, PagedKVCache, Prefix Sharing).
"""

import unittest
import numpy as np
from nysi.inference.page_pool import KVPagePool
from nysi.inference.paged_kv_cache import PagedKVCache


class TestPagedKVCache(unittest.TestCase):

    def test_page_pool_allocation_and_free(self) -> None:
        pool = KVPagePool(num_pages=4, num_layers=2, num_kv_heads=2, tokens_per_page=8, head_dim=16)
        self.assertEqual(pool.available_pages(), 4)

        p0 = pool.allocate_page()
        self.assertEqual(p0, 0)
        self.assertEqual(pool.allocated_pages(), 1)

        pool.free_page(p0)
        self.assertEqual(pool.available_pages(), 4)

    def test_paged_kv_cache_update_and_retrieval_equivalence(self) -> None:
        pool = KVPagePool(num_pages=16, num_layers=2, num_kv_heads=2, tokens_per_page=8, head_dim=16)
        cache = PagedKVCache(pool, sequence_id=0)

        k_in = np.random.randn(1, 2, 20, 16)
        v_in = np.random.randn(1, 2, 20, 16)

        cache.update(0, k_in, v_in)
        k_ret, v_ret = cache.retrieve(0)

        self.assertEqual(k_ret.shape, (1, 2, 20, 16))
        np.testing.assert_allclose(k_ret, k_in, atol=1e-5)

    def test_prefix_sharing_fork_and_copy_on_write(self) -> None:
        pool = KVPagePool(num_pages=16, num_layers=1, num_kv_heads=2, tokens_per_page=8, head_dim=16)
        seq_a = PagedKVCache(pool, sequence_id=0)

        k_pref = np.random.randn(1, 2, 16, 16)
        v_pref = np.random.randn(1, 2, 16, 16)
        seq_a.update(0, k_pref, v_pref)

        self.assertEqual(pool.allocated_pages(), 2)

        # Fork sequence B (shares physical prefix pages)
        seq_b = seq_a.fork(sequence_id=1)
        self.assertEqual(pool.allocated_pages(), 2)  # Zero new pages allocated for fork

        # Append unique token to seq_b (triggers Copy-On-Write split)
        seq_b.update(0, np.random.randn(1, 2, 1, 16), np.random.randn(1, 2, 1, 16))
        self.assertEqual(pool.allocated_pages(), 3)  # COW split allocated 1 new page


if __name__ == "__main__":
    unittest.main()
