"""
Unit tests for ExpertPacker, HybridMoE, and HybridMoEMemoryAnalyzer.
"""

import unittest
import numpy as np
from nysi.nn.expert_packer import ExpertPacker
from nysi.nn.hybrid_moe import HybridMoE
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.research.hybrid_moe_analysis import HybridMoEMemoryAnalyzer


class TestHybridMoE(unittest.TestCase):

    def test_expert_packer(self) -> None:
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)

        packed = ExpertPacker.pack_expert(moe.experts[0], bit_width=8)
        self.assertLess(packed.memory_bytes(), moe.experts[0].parameter_count() * 8)

        w1, b1, w2, b2 = ExpertPacker.unpack_expert(packed)
        self.assertEqual(w1.shape, (16, 32))

    def test_hybrid_moe_forward_and_analysis(self) -> None:
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 4, 16)

        h_moe = HybridMoE(moe, bit_width=8)
        out = h_moe.forward(x)
        self.assertEqual(out.shape, (1, 4, 16))

        reports = HybridMoEMemoryAnalyzer.analyze_hybrid_moe(moe, x)
        self.assertEqual(len(reports), 3)


if __name__ == "__main__":
    unittest.main()
