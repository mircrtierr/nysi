"""
Comprehensive Integration Tests for NYSI Phase 18 Subsystems.
"""

import unittest
import numpy as np
from nysi.alignment.alignment_eval import AlignmentEvaluatorExtended
from nysi.nn.expert_capacity import ExpertCapacityManager
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.optimizers.optimizers import AdamW
from nysi.optimizers.schedulers import CosineWithWarmup
from nysi.research.moe_diagnostics import MoEDiagnostics
from nysi.research.precision import PrecisionEvaluator
from nysi.research.scaling import ModelScalingFramework
from nysi.training.curriculum import CurriculumConfig, CurriculumScheduler
from nysi.training.stability import TrainingStabilityMonitor


class TestPhase18Integration(unittest.TestCase):

    def test_moe_diagnostics_integration(self) -> None:
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 4, 16)
        moe.forward(x)

        diag = MoEDiagnostics.analyze_routing(moe.last_routing.expert_utilization, num_experts=4, top_k=2)
        self.assertIn(diag.routing_status, ["BALANCED", "ACCEPTABLE", "IMBALANCED", "COLLAPSED"])

    def test_precision_evaluator_integration(self) -> None:
        arr = np.random.randn(8, 8)
        rep = PrecisionEvaluator.evaluate_format(arr, "FP16")
        self.assertEqual(rep.precision_format, "FP16")
        self.assertGreater(rep.snr_db, 20.0)

    def test_scaling_and_alignment_integration(self) -> None:
        tiers = ModelScalingFramework.evaluate_scaling_tiers()
        self.assertGreater(len(tiers), 3)

        align = AlignmentEvaluatorExtended.evaluate_experiment(
            "DPO", accuracy=0.82, margin=1.40, r_c=0.95, r_r=-0.45, kl=0.18, r_len=38.0, compliance=0.92
        )
        self.assertEqual(align.verdict, "IMPROVED")


if __name__ == "__main__":
    unittest.main()
