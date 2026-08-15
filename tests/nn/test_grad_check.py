"""
Unit tests for numerical gradient checking using finite differences.
"""

import unittest
import numpy as np
from nysi.nn.activations import ReLU, Sigmoid, Softmax, Tanh
from nysi.nn.grad_check import check_gradient
from nysi.nn.layers import Linear
from nysi.nn.losses import CrossEntropyLoss, MSELoss
from nysi.nn.sequential import Sequential


class TestGradientCheck(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)
        self.X = np.random.randn(4, 3)
        self.Y_cls = np.array([0, 1, 0, 1])
        self.Y_reg = np.random.randn(4, 2)

    def test_gradient_check_single_linear_mse(self) -> None:
        model = Linear(3, 2, seed=42)
        loss_fn = MSELoss()
        passed, errors = check_gradient(model, loss_fn, self.X, self.Y_reg, eps=1e-5, threshold=1e-5)
        self.assertTrue(passed, f"Gradient check failed for Linear + MSE. Rel errors: {errors}")
        for err in errors:
            self.assertLess(err, 1e-5)

    def test_gradient_check_sequential_classification(self) -> None:
        model = Sequential([
            Linear(3, 4, seed=10),
            Tanh(),
            Linear(4, 2, seed=11),
            Softmax(),
        ])
        loss_fn = CrossEntropyLoss()
        passed, errors = check_gradient(model, loss_fn, self.X, self.Y_cls, eps=1e-5, threshold=1e-5)
        self.assertTrue(passed, f"Gradient check failed for Sequential + Softmax + CrossEntropy. Rel errors: {errors}")
        for err in errors:
            self.assertLess(err, 1e-5)

    def test_gradient_check_relu_sigmoid(self) -> None:
        model = Sequential([
            Linear(3, 4, seed=20),
            ReLU(),
            Linear(4, 2, seed=21),
            Sigmoid(),
        ])
        loss_fn = MSELoss()
        passed, errors = check_gradient(model, loss_fn, self.X, self.Y_reg, eps=1e-5, threshold=1e-5)
        self.assertTrue(passed, f"Gradient check failed for Sequential + ReLU + Sigmoid + MSE. Rel errors: {errors}")
        for err in errors:
            self.assertLess(err, 1e-5)


if __name__ == "__main__":
    unittest.main()
