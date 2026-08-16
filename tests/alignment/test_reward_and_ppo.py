"""
Unit tests for RewardModel, PPO Trainer, and GAE Advantage Estimation.
"""

import unittest
import numpy as np
from nysi.alignment.advantage import GAE
from nysi.alignment.ppo import PPOConfig, PPOTrainer
from nysi.alignment.reward_model import RewardModel
from nysi.nn.language_model import TransformerLanguageModel


class TestRewardAndPPO(unittest.TestCase):

    def test_reward_model_forward(self) -> None:
        lm = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
        rm = RewardModel(lm, seed=42)

        input_ids = np.array([1, 5, 9, 12])
        r = rm.forward(input_ids)
        self.assertIsInstance(float(r), float)

    def test_gae_advantage_estimation(self) -> None:
        rewards = np.array([0.5, 0.2, 1.0])
        values = np.array([0.3, 0.4, 0.8, 0.0])

        returns, advs = GAE.compute_advantages(rewards, values, gamma=0.99, lam=0.95)
        self.assertEqual(len(returns), 3)
        self.assertEqual(len(advs), 3)

        adv_norm = GAE.normalize(advs)
        np.testing.assert_allclose(np.mean(adv_norm), 0.0, atol=1e-5)

    def test_ppo_clipped_surrogate_loss(self) -> None:
        ppo = PPOTrainer(PPOConfig(clip_eps=0.2))
        old_log = np.array([-0.5, -0.6, -0.2])
        new_log = np.array([-0.4, -0.7, -0.1])
        advs = np.array([1.0, -0.5, 0.8])

        loss, clip_frac, approx_kl = ppo.compute_policy_loss(old_log, new_log, advs)
        self.assertIsInstance(loss, float)
        self.assertGreaterEqual(clip_frac, 0.0)


if __name__ == "__main__":
    unittest.main()
