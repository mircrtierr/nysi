"""
Comprehensive Integration Tests for NYSI Phase 19 Subsystems.
"""

import unittest
import numpy as np
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.quantized_moe import QuantizedMoE
from nysi.nn.rwkv_inspired import RWKVInspiredRecurrence
from nysi.nn.selective_ssm import SelectiveStateSpace
from nysi.nn.ssm_config import StateSpaceConfig
from nysi.nn.state_space import StateSpaceModel
from nysi.research.moe_quantization_analysis import MoEQuantizationAnalyzer
from nysi.research.phase19_benchmark import Phase19MasterBenchmark
from nysi.research.rlaif_benchmark import RLAIFBenchmark
from nysi.research.ssm_correctness import SSMCorrectnessVerifier


class TestPhase19Integration(unittest.TestCase):

    def test_ssm_integration(self) -> None:
        cfg = StateSpaceConfig(d_model=16, d_state=16)
        ssm = StateSpaceModel(cfg)
        rep = SSMCorrectnessVerifier.verify_all(ssm, seq_len=16)
        self.assertTrue(rep.causality_valid)

    def test_quantized_moe_integration(self) -> None:
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 4, 16)

        reports = MoEQuantizationAnalyzer.analyze_moe(moe, x)
        self.assertEqual(len(reports), 3)

    def test_master_benchmark_execution(self) -> None:
        report = Phase19MasterBenchmark.run_all()
        self.assertTrue(report.ssm_correctness["causality_valid"])
        self.assertGreater(len(report.architecture_comparison), 3)


if __name__ == "__main__":
    unittest.main()
