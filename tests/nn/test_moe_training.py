"""
Unit tests for MoE Training Functions, Router Z-Loss, and Expert Capacity Manager.
"""

import unittest
import numpy as np
from nysi.nn.expert_capacity import ExpertCapacityManager
from nysi.nn.moe_training import expert_utilization, load_balance_loss, router_z_loss, routing_entropy
from nysi.research.moe_diagnostics import MoEDiagnostics


class TestMoETraining(unittest.TestCase):

    def test_router_z_loss(self) -> None:
        logits = np.random.randn(2, 4, 8)
        z_loss = router_z_loss(logits)
        self.assertGreater(z_loss, 0.0)

    def test_expert_capacity_manager_enforcement(self) -> None:
        cap_mgr = ExpertCapacityManager(num_experts=4, top_k=2, capacity_factor=1.0, min_capacity=2)
        indices = np.array([[0, 1], [0, 1], [0, 2], [0, 3]])  # Expert 0 requested 4 times
        weights = np.ones_like(indices, dtype=float)

        _, w_out, stats = cap_mgr.enforce_capacity(indices, weights, seq_len=4)
        self.assertGreater(stats.dropped_tokens, 0)
        self.assertEqual(stats.capacity_per_expert, 2)

    def test_moe_diagnostics_classification(self) -> None:
        rep = MoEDiagnostics.analyze_routing(np.array([0.25, 0.25, 0.25, 0.25]), num_experts=4, top_k=2)
        self.assertEqual(rep.routing_status, "BALANCED")


if __name__ == "__main__":
    unittest.main()
