"""
End-to-End Alignment Reproducibility Verification for SFT and DPO.
"""

import shutil
import tempfile
import unittest
import numpy as np
from nysi.alignment.data import Conversation, Message
from nysi.alignment.dpo import DPOConfig, DPOExample, DPOTrainingEngine
from nysi.alignment.sft import SFTConfig, SFTTrainingEngine
from nysi.alignment.sft_dataset import SFTDataset


class TestAlignmentReproducibility(unittest.TestCase):

    def test_sft_end_to_end_reproducibility(self) -> None:
        """
        SFT REPRODUCIBILITY VERIFICATION:
        Verifies identical initialization, loss trajectory, and final parameters
        across separate SFT runs given same seed and dataset.
        """
        seed = 42
        convs = [
            Conversation(messages=[Message(role="user", content=f"Q {i}"), Message(role="assistant", content=f"A {i}")])
            for i in range(4)
        ]

        dir1 = tempfile.mkdtemp()
        ds1 = SFTDataset(convs, max_seq_len=32)
        cfg1 = SFTConfig(vocab_size=256, d_model=16, num_heads=2, num_layers=1, total_steps=6, seed=seed, checkpoint_dir=dir1)
        engine1 = SFTTrainingEngine(cfg1)
        hist1 = engine1.train(ds1)
        params1 = [p.data.copy() for p in engine1.model.parameters()]

        dir2 = tempfile.mkdtemp()
        ds2 = SFTDataset(convs, max_seq_len=32)
        cfg2 = SFTConfig(vocab_size=256, d_model=16, num_heads=2, num_layers=1, total_steps=6, seed=seed, checkpoint_dir=dir2)
        engine2 = SFTTrainingEngine(cfg2)
        hist2 = engine2.train(ds2)
        params2 = [p.data.copy() for p in engine2.model.parameters()]

        try:
            # 1. Losses match exactly
            losses1 = [m.training_loss for m in hist1.metrics_list]
            losses2 = [m.training_loss for m in hist2.metrics_list]
            np.testing.assert_allclose(losses1, losses2, rtol=1e-12, atol=1e-12)

            # 2. Final weights match exactly
            for p1, p2 in zip(params1, params2):
                np.testing.assert_array_equal(p1, p2)
        finally:
            shutil.rmtree(dir1, ignore_errors=True)
            shutil.rmtree(dir2, ignore_errors=True)

    def test_dpo_end_to_end_reproducibility(self) -> None:
        """
        DPO REPRODUCIBILITY VERIFICATION:
        Verifies identical loss trajectory and final policy parameters
        across separate DPO runs given same seed and preference dataset.
        """
        seed = 42
        conv_w = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Chosen")])
        conv_l = Conversation(messages=[Message(role="user", content="Q"), Message(role="assistant", content="Rejected")])

        ds_w = SFTDataset([conv_w], max_seq_len=32)
        ds_l = SFTDataset([conv_l], max_seq_len=32)
        ex = DPOExample(chosen=ds_w[0], rejected=ds_l[0])

        dir1 = tempfile.mkdtemp()
        m1 = SFTConfig(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=seed)
        eng1_model = SFTTrainingEngine(m1).model
        cfg1 = DPOConfig(vocab_size=256, d_model=16, num_heads=2, num_layers=1, total_steps=5, seed=seed, checkpoint_dir=dir1)
        eng1 = DPOTrainingEngine(cfg1, policy_model=eng1_model)
        h1 = eng1.train([ex])
        p1 = [p.data.copy() for p in eng1.policy_model.parameters()]

        dir2 = tempfile.mkdtemp()
        m2 = SFTConfig(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=seed)
        eng2_model = SFTTrainingEngine(m2).model
        cfg2 = DPOConfig(vocab_size=256, d_model=16, num_heads=2, num_layers=1, total_steps=5, seed=seed, checkpoint_dir=dir2)
        eng2 = DPOTrainingEngine(cfg2, policy_model=eng2_model)
        h2 = eng2.train([ex])
        p2 = [p.data.copy() for p in eng2.policy_model.parameters()]

        try:
            losses1 = [m.training_loss for m in h1.metrics_list]
            losses2 = [m.training_loss for m in h2.metrics_list]
            np.testing.assert_allclose(losses1, losses2, rtol=1e-12, atol=1e-12)

            for pa, pb in zip(p1, p2):
                np.testing.assert_array_equal(pa, pb)
        finally:
            shutil.rmtree(dir1, ignore_errors=True)
            shutil.rmtree(dir2, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
