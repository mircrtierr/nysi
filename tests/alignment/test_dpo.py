"""
Unit tests for DPOTrainingEngine, frozen reference model verification, and DPO loss calculation.
"""

import shutil
import tempfile
import unittest
import numpy as np
from nysi.alignment.data import Conversation, Message
from nysi.alignment.dpo import DPOConfig, DPOExample, DPOTrainingEngine
from nysi.alignment.sft_dataset import SFTDataset
from nysi.nn.language_model import TransformerLanguageModel


class TestDPO(unittest.TestCase):

    def test_frozen_reference_model_parameters_remain_constant(self) -> None:
        """
        FROZEN REFERENCE MODEL VERIFICATION:
        Verifies that during DPO training, reference model parameters NEVER change
        while policy model parameters update.
        """
        temp_dir = tempfile.mkdtemp()
        try:
            model = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)

            conv_w = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Chosen")])
            conv_l = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Rejected")])

            ds_w = SFTDataset([conv_w], max_seq_len=32)
            ds_l = SFTDataset([conv_l], max_seq_len=32)

            dpo_ex = DPOExample(chosen=ds_w[0], rejected=ds_l[0])

            config = DPOConfig(
                vocab_size=256,
                d_model=16,
                num_heads=2,
                num_layers=1,
                d_ff=32,
                max_seq_len=32,
                total_steps=5,
                checkpoint_dir=temp_dir,
            )

            engine = DPOTrainingEngine(config, policy_model=model)

            ref_params_before = [p.data.copy() for p in engine.reference_model.parameters()]
            pol_params_before = [p.data.copy() for p in engine.policy_model.parameters()]

            engine.train([dpo_ex])

            ref_params_after = [p.data.copy() for p in engine.reference_model.parameters()]
            pol_params_after = [p.data.copy() for p in engine.policy_model.parameters()]

            # 1. Reference parameters MUST BE IDENTICAL
            for p_bef, p_aft in zip(ref_params_before, ref_params_after):
                np.testing.assert_array_equal(p_bef, p_aft)

            # 2. Policy parameters MUST BE UPDATED
            any_changed = any(not np.array_equal(p_bef, p_aft) for p_bef, p_aft in zip(pol_params_before, pol_params_after))
            self.assertTrue(any_changed)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
