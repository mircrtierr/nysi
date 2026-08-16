"""
Comprehensive Integration Tests for NYSI Phase 17 Subsystems.
"""

import unittest
import numpy as np
from nysi.alignment.advantage import GAE
from nysi.alignment.dpo import DPOLoss
from nysi.alignment.ppo import PPOTrainer
from nysi.alignment.reward_model import RewardModel
from nysi.inference.page_pool import KVPagePool
from nysi.inference.paged_kv_cache import PagedKVCache
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.moe import SparseMoELayer
from nysi.nn.moe_config import MoEConfig
from nysi.research.moe_benchmark import MoEBenchmark
from nysi.research.paged_cache_benchmark import PagedKVBenchmark


class TestPhase17Integration(unittest.TestCase):

    def test_moe_integration(self) -> None:
        cfg = MoEConfig(d_model=16, d_ff=32, num_experts=4, top_k=2)
        moe = SparseMoELayer(cfg, seed=42)
        x = np.random.randn(1, 4, 16)
        out = moe.forward(x)
        self.assertEqual(out.shape, (1, 4, 16))

    def test_paged_kv_cache_integration(self) -> None:
        pool = KVPagePool(num_pages=8, num_layers=2, num_kv_heads=2, tokens_per_page=8, head_dim=16)
        cache = PagedKVCache(pool, sequence_id=0)

        k_in = np.random.randn(1, 2, 10, 16)
        v_in = np.random.randn(1, 2, 10, 16)
        cache.update(0, k_in, v_in)
        k_ret, v_ret = cache.retrieve(0)
        self.assertEqual(k_ret.shape, (1, 2, 10, 16))

    def test_alignment_pipeline_integration(self) -> None:
        lm = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
        rm = RewardModel(lm, seed=42)
        r = rm.forward(np.array([1, 2, 3]))

        dpo = DPOLoss()
        loss, r_c, r_r, margin = dpo.compute_loss(np.array([r]), np.array([r - 0.5]), np.array([0.0]), np.array([0.0]))
        self.assertGreater(margin, 0.0)


if __name__ == "__main__":
    unittest.main()
