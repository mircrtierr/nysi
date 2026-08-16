"""
Unit tests for Blockwise FlashAttention-style online softmax attention.
"""

import unittest
import numpy as np
from nysi.nn.flash_attention import BlockwiseAttention


class TestFlashAttention(unittest.TestCase):

    def test_blockwise_attention_equivalence_causal(self) -> None:
        np.random.seed(42)
        Q = np.random.randn(2, 4, 32, 16)
        K = np.random.randn(2, 4, 32, 16)
        V = np.random.randn(2, 4, 32, 16)

        naive_out = BlockwiseAttention.naive_attention(Q, K, V, causal=True)
        block_out = BlockwiseAttention.blockwise_attention(Q, K, V, query_block_size=8, key_block_size=8, causal=True)

        err = np.max(np.abs(naive_out - block_out))
        self.assertLess(err, 1e-5)

    def test_blockwise_attention_equivalence_non_causal(self) -> None:
        np.random.seed(42)
        Q = np.random.randn(2, 4, 20, 16)
        K = np.random.randn(2, 4, 20, 16)
        V = np.random.randn(2, 4, 20, 16)

        naive_out = BlockwiseAttention.naive_attention(Q, K, V, causal=False)
        block_out = BlockwiseAttention.blockwise_attention(Q, K, V, query_block_size=7, key_block_size=7, causal=False)

        err = np.max(np.abs(naive_out - block_out))
        self.assertLess(err, 1e-5)


if __name__ == "__main__":
    unittest.main()
