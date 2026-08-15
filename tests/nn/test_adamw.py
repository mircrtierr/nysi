"""
Comprehensive Unit & Integration Tests for AdamW Optimizer.
"""

import unittest
import numpy as np

from nysi.nn.adamw import AdamW
from nysi.nn.tensor import Tensor


class TestAdamW(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_initialization_and_validation(self) -> None:
        p1 = Tensor(np.ones((2, 2)), requires_grad=True)
        opt = AdamW([p1], lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01)
        self.assertEqual(opt.lr, 1e-3)
        self.assertEqual(opt.t, 0)

        with self.assertRaises(ValueError):
            AdamW([p1], lr=0.0)
        with self.assertRaises(ValueError):
            AdamW([p1], betas=(1.5, 0.999))
        with self.assertRaises(ValueError):
            AdamW([p1], weight_decay=-0.01)

    def test_parameter_updates_and_momentum(self) -> None:
        w_data = np.ones((2, 2), dtype=np.float64)
        p = Tensor(w_data.copy(), requires_grad=True)
        opt = AdamW([p], lr=0.1, weight_decay=0.0)

        p.grad = np.full((2, 2), 0.5, dtype=np.float64)
        opt.step()

        self.assertEqual(opt.t, 1)
        self.assertFalse(np.allclose(p.data, w_data))
        self.assertTrue(np.all(p.data < w_data))  # Gradient descent reduces positive parameters

    def test_decoupled_weight_decay_parameter_grouping(self) -> None:
        """2D weights get weight decay, 1D vectors (biases/LN params) do not."""
        w_2d = Tensor(np.ones((2, 2)), requires_grad=True)
        b_1d = Tensor(np.ones((2,)), requires_grad=True)

        w_2d.grad = np.zeros((2, 2))
        b_1d.grad = np.zeros((2,))

        opt = AdamW([w_2d, b_1d], lr=0.1, weight_decay=0.1)
        opt.step()

        # w_2d should decrease due to weight decay even with zero gradient
        self.assertLess(np.mean(w_2d.data), 1.0)
        # b_1d should remain unchanged at 1.0 because 1D arrays are excluded from weight decay
        np.testing.assert_allclose(b_1d.data, np.ones((2,)))

    def test_zero_grad(self) -> None:
        p = Tensor(np.ones((2, 2)), requires_grad=True)
        p.grad = np.ones((2, 2))
        opt = AdamW([p])
        opt.zero_grad()
        np.testing.assert_allclose(p.grad, np.zeros((2, 2)))

    def test_state_dict_and_load_state_dict(self) -> None:
        p = Tensor(np.ones((2, 2)), requires_grad=True)
        opt = AdamW([p], lr=0.05, weight_decay=0.02)
        p.grad = np.ones((2, 2))
        opt.step()

        state = opt.state_dict()
        self.assertEqual(state["t"], 1)

        p2 = Tensor(np.ones((2, 2)), requires_grad=True)
        opt2 = AdamW([p2], lr=0.01)
        opt2.load_state_dict(state)

        self.assertEqual(opt2.t, 1)
        self.assertEqual(opt2.lr, 0.05)
        np.testing.assert_allclose(opt2.m[0], opt.m[0])
        np.testing.assert_allclose(opt2.v[0], opt.v[0])


if __name__ == "__main__":
    unittest.main()
