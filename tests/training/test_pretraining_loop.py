"""
Unit tests for PretrainingLoop and cross-entropy loss computation.
"""

import unittest
import numpy as np
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.optimizers.optimizers import AdamW
from nysi.training.pretraining_loop import PretrainingLoop


class TestPretrainingLoop(unittest.TestCase):

    def test_cross_entropy_loss_and_gradients(self) -> None:
        logits = np.random.randn(1, 4, 16)
        targets = np.random.randint(0, 16, size=(1, 4))

        loss, grad = PretrainingLoop.compute_cross_entropy_loss(logits, targets)

        self.assertGreater(loss, 0.0)
        self.assertEqual(grad.shape, (1, 4, 16))
        np.testing.assert_allclose(np.sum(grad), 0.0, atol=1e-10)

    def test_train_step_execution(self) -> None:
        ffn = FeedForwardNetwork(d_model=16, seed=42)
        opt = AdamW(ffn.parameters(), lr=1e-3)

        inp = np.random.randint(0, 16, size=(1, 4))
        tgt = np.random.randint(0, 16, size=(1, 4))

        metrics = PretrainingLoop.train_step(ffn, opt, inp, tgt)
        self.assertGreater(metrics.perplexity, 1.0)
        self.assertGreater(metrics.tokens_per_second, 0.0)


if __name__ == "__main__":
    unittest.main()
