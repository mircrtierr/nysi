"""
Unit tests for GradientChecker (analytical vs finite-difference numerical gradients).
"""

import unittest
import numpy as np
from nysi.nn.feed_forward import FeedForwardNetwork
from nysi.research.gradient_checker import GradientChecker
from nysi.training.pretraining_loop import PretrainingLoop


class TestGradientChecker(unittest.TestCase):

    def test_finite_difference_gradient_checker(self) -> None:
        ffn = FeedForwardNetwork(d_model=8, seed=42)
        inp = np.random.randn(1, 2, 8)
        tgt = np.random.randint(0, 8, size=(1, 2))

        # Populate analytical gradients
        out = ffn.forward(inp)
        loss, grad = PretrainingLoop.compute_cross_entropy_loss(out, tgt)
        ffn.backward(grad)

        reports = GradientChecker.check_layer_gradients(
            ffn, inp, tgt, PretrainingLoop.compute_cross_entropy_loss, epsilon=1e-5
        )

        self.assertGreater(len(reports), 0)
        for r in reports:
            self.assertTrue(r.is_gradient_correct)


if __name__ == "__main__":
    unittest.main()
