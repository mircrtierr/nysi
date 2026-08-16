"""
Unit tests for Sparse Mixture-of-Experts (MoEConfig, TopKRouter, Expert, SparseMoELayer).
"""

import unittest
import numpy as np
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.nn.router import TopKRouter


class TestMoE(unittest.TestCase):

    def test_moe_config_validation(self) -> None:
        cfg = MoEConfig(d_model=32, d_ff=128, num_experts=8, top_k=2)
        self.assertEqual(cfg.num_experts, 8)
        self.assertEqual(cfg.top_k, 2)
        self.assertTrue(cfg.is_sparse)

        with self.assertRaises(ValueError):
            MoEConfig(d_model=32, d_ff=128, num_experts=4, top_k=8)

    def test_topk_router_probabilities_and_loss(self) -> None:
        cfg = MoEConfig(d_model=32, d_ff=128, num_experts=8, top_k=2)
        router = TopKRouter(cfg, seed=42)
        x = np.random.randn(2, 4, 32)
        routing = router.forward(x)

        # Check routing probabilities sum to 1
        sum_p = np.sum(routing.probabilities, axis=-1)
        np.testing.assert_allclose(sum_p, 1.0, atol=1e-5)

        # Check Top-K indices bounds
        self.assertTrue(np.all(routing.indices >= 0))
        self.assertTrue(np.all(routing.indices < 8))

    def test_sparse_moe_layer_forward(self) -> None:
        cfg = MoEConfig(d_model=32, d_ff=128, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(2, 4, 32)
        out = moe.forward(x)

        self.assertEqual(out.shape, (2, 4, 32))
        self.assertGreater(moe.parameter_count(), moe.active_parameter_count())


if __name__ == "__main__":
    unittest.main()
