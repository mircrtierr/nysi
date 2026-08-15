"""
Unit tests for MSELoss and CrossEntropyLoss.
"""

import unittest
import numpy as np
from nysi.nn.losses import CrossEntropyLoss, MSELoss


class TestLosses(unittest.TestCase):

    def test_mse_loss(self) -> None:
        loss_fn = MSELoss()
        pred = np.array([[1.0, 2.0], [3.0, 4.0]])
        target = np.array([[1.0, 1.0], [1.0, 1.0]])

        # Diff: [[0, 1], [2, 3]] -> sq: [[0, 1], [4, 9]] -> sum=14 -> mean=3.5
        loss_val = loss_fn.forward(pred, target)
        self.assertAlmostEqual(loss_val, 3.5)

        grad = loss_fn.backward()
        expected_grad = (2.0 / 4) * (pred - target)
        np.testing.assert_allclose(grad, expected_grad)

    def test_cross_entropy_loss(self) -> None:
        loss_fn = CrossEntropyLoss()
        preds = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
        targets = np.array([0, 1])  # Class indices

        loss_val = loss_fn.forward(preds, targets)
        # Expected loss: -0.5 * (log(0.7) + log(0.8)) = -0.5 * (-0.35667 + -0.22314) ~ 0.2899
        self.assertGreater(loss_val, 0.0)
        self.assertLess(loss_val, 0.5)

        grad = loss_fn.backward()
        self.assertEqual(grad.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
