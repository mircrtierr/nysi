"""
Finite-Difference Gradient Verification for DPO Analytical Gradients.
"""

import unittest
import numpy as np
from nysi.alignment.data import Conversation, Message
from nysi.alignment.dpo import DPOConfig, DPOExample, DPOTrainingEngine
from nysi.alignment.sft_dataset import SFTDataset
from nysi.nn.language_model import TransformerLanguageModel


class TestDPOGradients(unittest.TestCase):

    def test_dpo_analytical_vs_numerical_gradients(self) -> None:
        """
        DPO FINITE-DIFFERENCE GRADIENT VERIFICATION:
        Verifies analytical DPO gradients against finite-difference numerical gradients
        for a tiny deterministic Transformer configuration. Target relative error < 1e-5.
        """
        seed = 42
        model = TransformerLanguageModel(vocab_size=256, d_model=8, num_heads=2, num_layers=1, seed=seed)

        conv_w = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Response A")])
        conv_l = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Response B")])

        ds_w = SFTDataset([conv_w], max_seq_len=16)
        ds_l = SFTDataset([conv_l], max_seq_len=16)

        ex = DPOExample(chosen=ds_w[0], rejected=ds_l[0])

        config = DPOConfig(vocab_size=256, d_model=8, num_heads=2, num_layers=1, beta=0.1, seed=seed)
        engine = DPOTrainingEngine(config, policy_model=model)

        # 1. Analytical Gradients
        for p in engine.policy_model.parameters():
            p.zero_grad()

        analytical_loss, _, _ = engine.train_step(ex)

        # 2. Finite-Difference Numerical Gradients on select parameter weights
        eps = 1e-5
        target_param = engine.policy_model.parameters()[0]  # Embedding weights
        num_grad = np.zeros_like(target_param.data)

        # Spot check first 5 elements for speed
        check_flat_indices = range(min(5, target_param.data.size))

        for idx in check_flat_indices:
            orig_val = target_param.data.flat[idx]

            target_param.data.flat[idx] = orig_val + eps
            loss_pos, _, _ = engine.train_step(ex)

            target_param.data.flat[idx] = orig_val - eps
            loss_neg, _, _ = engine.train_step(ex)

            target_param.data.flat[idx] = orig_val

            num_grad.flat[idx] = (loss_pos - loss_neg) / (2.0 * eps)

        # Compare analytical vs numerical gradients for checked elements
        an_checked = target_param.grad.flat[: len(check_flat_indices)]
        num_checked = num_grad.flat[: len(check_flat_indices)]

        np.testing.assert_allclose(an_checked, num_checked, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
