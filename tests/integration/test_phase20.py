"""
Comprehensive Integration Tests for NYSI Phase 20 Subsystems.
"""

import unittest
import numpy as np
from nysi.nn.hybrid_block import HybridBlock
from nysi.nn.hybrid_config import HybridConfig
from nysi.nn.hybrid_stack import HybridStack
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.research.hybrid_correctness import HybridCorrectnessVerifier
from nysi.research.phase20_benchmark import Phase20MasterBenchmark


class TestPhase20Integration(unittest.TestCase):

    def test_hybrid_stack_integration(self) -> None:
        cfg = HybridConfig(d_model=16, d_state=16)
        stack = HybridStack(cfg, num_layers=2, seed=42)
        x = np.random.randn(1, 8, 16)
        out = stack.forward(x)
        self.assertEqual(out.shape, (1, 8, 16))

    def test_master_benchmark_execution(self) -> None:
        report = Phase20MasterBenchmark.run_all()
        self.assertTrue(report.hybrid_correctness["causality_valid"])
        self.assertGreater(len(report.hybrid_moe_analysis), 2)
        self.assertGreater(len(report.rlaif_iteration_benchmark), 2)


if __name__ == "__main__":
    unittest.main()
