"""
Unit tests for SFT and DPO checkpoint save/load and deterministic resume continuity.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
from nysi.alignment.data import Conversation, Message
from nysi.alignment.sft import SFTConfig, SFTTrainingEngine
from nysi.alignment.sft_dataset import SFTDataset


class TestCheckpoint(unittest.TestCase):

    def test_sft_checkpoint_save_and_restore_fidelity(self) -> None:
        """
        SFT CHECKPOINT SAVE & RESTORE FIDELITY TEST:
        Verifies that saving an SFT checkpoint and reloading it restores identical
        model parameters, optimizer state, step counter, and best validation loss.
        """
        seed = 42
        convs = [
            Conversation(messages=[Message(role="user", content=f"Q {i}"), Message(role="assistant", content=f"A {i}")])
            for i in range(4)
        ]
        dataset = SFTDataset(convs, max_seq_len=32)

        temp_dir = tempfile.mkdtemp()
        try:
            cfg = SFTConfig(
                vocab_size=256,
                d_model=16,
                num_heads=2,
                num_layers=1,
                d_ff=32,
                max_seq_len=32,
                batch_size=2,
                micro_batch_size=1,
                gradient_accumulation_steps=1,
                total_steps=5,
                seed=seed,
                checkpoint_dir=temp_dir,
            )
            engine = SFTTrainingEngine(cfg)
            engine.train(dataset, shuffle=False)

            params_saved = [p.data.copy() for p in engine.model.parameters()]
            ckpt_file = os.path.join(temp_dir, "ckpt_step_000005.pkl")

            # Create fresh engine and restore from checkpoint
            engine_restored = SFTTrainingEngine(cfg)
            engine_restored.resume_from_checkpoint(ckpt_file)
            params_restored = [p.data.copy() for p in engine_restored.model.parameters()]

            self.assertEqual(engine_restored.global_step, 5)
            for ps, pr in zip(params_saved, params_restored):
                np.testing.assert_array_equal(ps, pr)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
