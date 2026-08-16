"""
Unit tests for AttentionConfig, GroupedQueryAttention (GQA), and MultiQueryAttention (MQA).
"""

import unittest
import numpy as np
from nysi.inference.kv_cache import KVCache
from nysi.nn.attention_config import AttentionConfig
from nysi.nn.gqa import GroupedQueryAttention
from nysi.nn.mqa import MultiQueryAttention


class TestGQAMQA(unittest.TestCase):

    def test_attention_config_validation(self) -> None:
        cfg = AttentionConfig(d_model=32, num_query_heads=8, num_kv_heads=2)
        self.assertEqual(cfg.group_size, 4)
        self.assertTrue(cfg.is_gqa)
        self.assertFalse(cfg.is_mha)

        # Invalid config check
        with self.assertRaises(ValueError):
            AttentionConfig(d_model=32, num_query_heads=7, num_kv_heads=2)

    def test_gqa_forward_shape_and_cache(self) -> None:
        cfg = AttentionConfig(d_model=32, num_query_heads=8, num_kv_heads=2)
        gqa = GroupedQueryAttention(cfg, seed=42)
        x = np.random.randn(2, 4, 32)
        out = gqa.forward(x)
        self.assertEqual(out.shape, (2, 4, 32))

        # Test KV Cache with GQA
        cache = KVCache(num_layers=1, num_query_heads=8, num_kv_heads=2, head_dim=4)
        out1 = gqa.forward(np.random.randn(2, 1, 32), kv_cache=cache, layer_idx=0, start_pos=0)
        self.assertEqual(cache.current_length, 1)

    def test_mqa_forward(self) -> None:
        mqa = MultiQueryAttention(d_model=32, num_query_heads=8, seed=42)
        self.assertTrue(mqa.config.is_mqa)
        self.assertEqual(mqa.config.num_kv_heads, 1)

        x = np.random.randn(2, 4, 32)
        out = mqa.forward(x)
        self.assertEqual(out.shape, (2, 4, 32))


if __name__ == "__main__":
    unittest.main()
