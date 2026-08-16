"""
Unit tests for full training resumption and RNG state restoration.
"""

import shutil
import tempfile
import unittest
import numpy as np
from nysi.nn.adamw import AdamW
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.schedulers import WarmupCosineScheduler
from nysi.training.checkpoint import load_training_checkpoint, save_training_checkpoint


class TestFullCheckpoint(unittest.TestCase):

    def test_full_checkpoint_and_rng_restoration(self) -> None:
        temp_dir = tempfile.mkdtemp()
        try:
            ckpt_path = f"{temp_dir}/ckpt.pkl"

            model = TransformerLanguageModel(vocab_size=30, d_model=16, num_heads=2, num_layers=1, seed=42)
            opt = AdamW(model.parameters(), lr=1e-3)
            sched = WarmupCosineScheduler(opt, warmup_steps=5, total_steps=50, max_lr=1e-3)

            # Advance model state & set initial seed
            model.parameters()[0].data += 0.5
            np.random.seed(999)

            # Save checkpoint (captures current RNG state S_0)
            save_training_checkpoint(
                filepath=ckpt_path,
                model=model,
                optimizer=opt,
                scheduler=sched,
                step=10,
                epoch=2,
                best_val_loss=1.23,
            )

            # Generate first random float from RNG state S_0
            rand_val1 = np.random.randn()

            # Alter RNG state to random seed S_other
            np.random.seed(111)

            fresh_model = TransformerLanguageModel(vocab_size=30, d_model=16, num_heads=2, num_layers=1, seed=1)
            fresh_opt = AdamW(fresh_model.parameters(), lr=1e-3)
            fresh_sched = WarmupCosineScheduler(fresh_opt, warmup_steps=5, total_steps=50, max_lr=1e-3)

            meta = load_training_checkpoint(
                filepath=ckpt_path,
                model=fresh_model,
                optimizer=fresh_opt,
                scheduler=fresh_sched,
                restore_rng=True,
            )

            self.assertEqual(meta["step"], 10)
            self.assertEqual(meta["epoch"], 2)
            self.assertAlmostEqual(meta["best_val_loss"], 1.23)

            # Verify model weights restored
            np.testing.assert_allclose(fresh_model.parameters()[0].data, model.parameters()[0].data)

            # Generate first random float from restored RNG state (must match S_0 output rand_val1)
            rand_val2 = np.random.randn()
            self.assertEqual(rand_val1, rand_val2)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
