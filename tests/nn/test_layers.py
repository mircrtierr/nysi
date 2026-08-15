"""
Unit tests for Linear Layer.
"""

import unittest
import numpy as np
from nysi.nn.layers import Linear


class TestLinearLayer(unittest.TestCase):

    def test_linear_forward_shape(self) -> None:
        layer = Linear(in_features=4, out_features=3, seed=42)
        X = np.ones((5, 4))
        Y = layer.forward(X)
        self.assertEqual(Y.shape, (5, 3))

    def test_linear_backward_gradients(self) -> None:
        layer = Linear(in_features=2, out_features=2, seed=42)
        X = np.array([[1.0, 2.0]], dtype=np.float64)
        Y = layer.forward(X)

        grad_output = np.array([[0.5, -0.5]], dtype=np.float64)
        grad_input = layer.backward(grad_output)

        self.assertEqual(grad_input.shape, (1, 2))
        self.assertEqual(layer.weights.grad.shape, (2, 2))
        self.assertEqual(layer.bias.grad.shape, (2,))

        # Manual math check:
        # dL/dW = x^T * grad_output = [[1], [2]] * [[0.5, -0.5]] = [[0.5, -0.5], [1.0, -1.0]]
        expected_grad_W = np.array([[0.5, -0.5], [1.0, -1.0]])
        np.testing.assert_allclose(layer.weights.grad, expected_grad_W)


if __name__ == "__main__":
    unittest.main()
