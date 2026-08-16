"""
Unit tests for TrainingStabilityMonitor and TrainingCheckpoint resume equivalence.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
from nysi.nn.language_model import TransformerLanguageModel
from nysi.nn.tensor import Tensor
from nysi.training.checkpoint import TrainingCheckpoint
from nysi.training.stability import TrainingStabilityMonitor


class TestStabilityAndCheckpoint(unittest.TestCase):

    def test_gradient_norm_clipping(self) -> None:
        p = Tensor(np.array([10.0, 20.0]))
        p.grad = np.array([3.0, 4.0])  # Norm = 5.0

        coeff = TrainingStabilityMonitor.clip_grad_norm([p], max_norm=1.0)
        self.assertAlmostEqual(coeff, 0.2, places=4)
        np.testing.assert_allclose(p.grad, np.array([0.6, 0.8]), atol=1e-4)

    def test_checkpoint_exact_resumption_equivalence(self) -> None:
        model1 = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=42)
        temp_dir = tempfile.mkdtemp()
        ckpt_path = os.path.join(temp_dir, "ckpt.npz")

        try:
            meta = TrainingCheckpoint.save_checkpoint(ckpt_path, model1, step=10, seed=42)
            self.assertEqual(meta.step, 10)

            model2 = TransformerLanguageModel(vocab_size=256, d_model=16, num_heads=2, num_layers=1, seed=99)
            TrainingCheckpoint.load_checkpoint(ckpt_path, model2)

            self.assertTrue(TrainingCheckpoint.verify_equivalence(model1, model2))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
