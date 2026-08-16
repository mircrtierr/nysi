"""
Comprehensive Unit & Integration Tests for KVCache and Cached Attention.
"""

import unittest
import numpy as np

from nysi.inference.kv_cache import KVCache
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.multi_head_attention import MultiHeadSelfAttention


class TestKVCache(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_cache_initialization(self) -> None:
        cache = KVCache(num_layers=3)
        self.assertEqual(len(cache), 3)
        self.assertEqual(cache.get_seq_len(0), 0)

        with self.assertRaises(ValueError):
            KVCache(num_layers=0)

    def test_cache_update_and_append_growth(self) -> None:
        cache = KVCache(num_layers=2)
        k1 = np.random.randn(1, 2, 3, 4)  # (B=1, h=2, N=3, d=4)
        v1 = np.random.randn(1, 2, 3, 4)

        k_full, v_full = cache.update(0, k1, v1)
        self.assertEqual(k_full.shape, (1, 2, 3, 4))
        self.assertEqual(cache.get_seq_len(0), 3)

        # Append single token projection (N=1)
        k2 = np.random.randn(1, 2, 1, 4)
        v2 = np.random.randn(1, 2, 1, 4)
        k_full, v_full = cache.update(0, k2, v2)
        self.assertEqual(k_full.shape, (1, 2, 4, 4))
        self.assertEqual(cache.get_seq_len(0), 4)

    def test_cache_reset(self) -> None:
        cache = KVCache(num_layers=2)
        k1 = np.random.randn(1, 2, 3, 4)
        v1 = np.random.randn(1, 2, 3, 4)
        cache.update(0, k1, v1)
        self.assertEqual(cache.get_seq_len(0), 3)

        cache.reset()
        self.assertEqual(cache.get_seq_len(0), 0)
        self.assertIsNone(cache.k_cache[0])

    def test_per_layer_cache_independence(self) -> None:
        cache = KVCache(num_layers=2)
        k_l0 = np.random.randn(1, 2, 3, 4)
        v_l0 = np.random.randn(1, 2, 3, 4)
        k_l1 = np.random.randn(1, 2, 5, 4)
        v_l1 = np.random.randn(1, 2, 5, 4)

        cache.update(0, k_l0, v_l0)
        cache.update(1, k_l1, v_l1)

        self.assertEqual(cache.get_seq_len(0), 3)
        self.assertEqual(cache.get_seq_len(1), 5)

    def test_cached_attention_output_matches_uncached(self) -> None:
        """Verifies multi-head attention output with cache matches uncached output exactly."""
        mha = MultiHeadSelfAttention(d_model=8, num_heads=2, causal=True, seed=42)
        X = np.random.randn(1, 4, 8)

        # Uncached forward pass
        out_uncached = mha.forward(X, use_cache=False)

        # Cached forward pass
        cache = KVCache(num_layers=1)
        out_cached = mha.forward(X, kv_cache=cache, layer_idx=0, use_cache=True)

        np.testing.assert_allclose(out_cached, out_uncached, rtol=1e-6, atol=1e-12)

    def test_cached_language_model_logits_match_uncached(self) -> None:
        """Verifies full TransformerLanguageModel forward pass with cache matches uncached logits."""
        model = TransformerLanguageModel(
            vocab_size=50,
            d_model=8,
            num_heads=2,
            num_layers=2,
            causal=True,
            seed=42,
        )
        token_ids = np.array([[1, 5, 12, 25]], dtype=int)

        # Uncached forward pass
        logits_uncached = model.forward(token_ids, use_cache=False)

        # Cached forward pass
        cache = KVCache(num_layers=2)
        logits_cached = model.forward(token_ids, kv_cache=cache, use_cache=True, start_pos=0)

        np.testing.assert_allclose(logits_cached, logits_uncached, rtol=1e-6, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
