"""
Unit tests for MergeGate strategies (residual, weighted, learned_gate).
"""

import unittest
import numpy as np
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.merge_gate import MergeGate


class TestMergeGate(unittest.TestCase):

    def test_residual_merge(self) -> None:
        cfg = HybridConfig(d_model=8, merge_strategy="residual")
        gate = MergeGate(cfg)
        xa = np.ones((1, 4, 8))
        xs = np.ones((1, 4, 8)) * 2.0

        out = gate.forward(xa, xs)
        np.testing.assert_allclose(out, np.ones((1, 4, 8)) * 3.0)

    def test_weighted_merge(self) -> None:
        cfg = HybridConfig(d_model=8, attention_ratio=0.7, ssm_ratio=0.3, merge_strategy="weighted")
        gate = MergeGate(cfg)
        xa = np.ones((1, 4, 8)) * 10.0
        xs = np.zeros((1, 4, 8))

        out = gate.forward(xa, xs)
        np.testing.assert_allclose(out, np.ones((1, 4, 8)) * 7.0)

    def test_learned_gate_bounds(self) -> None:
        cfg = HybridConfig(d_model=8, merge_strategy="learned_gate")
        gate = MergeGate(cfg, seed=42)
        xa = np.random.randn(1, 4, 8)
        xs = np.random.randn(1, 4, 8)

        out = gate.forward(xa, xs)
        g_vals = gate.last_gate_values

        self.assertTrue(np.all(g_vals >= 0.0))
        self.assertTrue(np.all(g_vals <= 1.0))


if __name__ == "__main__":
    unittest.main()
