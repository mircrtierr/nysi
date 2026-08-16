"""
Unit tests for HybridConfig, HybridBlock, HybridStack, and HybridCorrectnessVerifier.
"""

import unittest
import numpy as np
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.hybrid_stack import HybridStack
from nysi.research.hybrid_correctness import HybridCorrectnessVerifier


class TestHybrid(unittest.TestCase):

    def test_hybrid_config_validation(self) -> None:
        cfg = HybridConfig(d_model=16, num_attention_heads=2, num_kv_heads=2, d_state=16)
        self.assertEqual(cfg.d_model, 16)

        with self.assertRaises(ValueError):
            HybridConfig(d_model=16, num_attention_heads=3)

    def test_hybrid_block_and_stack(self) -> None:
        cfg = HybridConfig(d_model=16, d_state=16)
        stack = HybridStack(cfg, num_layers=2, seed=42)
        x = np.random.randn(1, 8, 16)

        out = stack.forward(x)
        self.assertEqual(out.shape, (1, 8, 16))

        block = HybridBlock(cfg, seed=42)
        rep = HybridCorrectnessVerifier.verify_all(block, seq_len=8)
        self.assertTrue(rep.residual_correctness)
        self.assertTrue(rep.gate_bounds_valid)
        self.assertTrue(rep.causality_valid)


if __name__ == "__main__":
    unittest.main()
