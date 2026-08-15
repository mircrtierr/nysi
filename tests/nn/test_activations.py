"""
Unit tests for activation functions (ReLU, Sigmoid, Tanh, Softmax).
"""

import unittest
import numpy as np
from nysi.nn.activations import ReLU, Sigmoid, Softmax, Tanh


class TestActivations(unittest.TestCase):

    def test_relu(self) -> None:
        relu = ReLU()
        X = np.array([-2.0, -0.5, 0.0, 1.5, 3.0])
        Y = relu.forward(X)
        np.testing.assert_array_equal(Y, np.array([0.0, 0.0, 0.0, 1.5, 3.0]))

        grad_out = np.ones(5)
        grad_in = relu.backward(grad_out)
        np.testing.assert_array_equal(grad_in, np.array([0.0, 0.0, 0.0, 1.0, 1.0]))

    def test_sigmoid(self) -> None:
        sigmoid = Sigmoid()
        X = np.array([0.0])
        Y = sigmoid.forward(X)
        self.assertAlmostEqual(Y[0], 0.5)

        grad_in = sigmoid.backward(np.array([1.0]))
        self.assertAlmostEqual(grad_in[0], 0.25)

    def test_tanh(self) -> None:
        tanh = Tanh()
        X = np.array([0.0])
        Y = tanh.forward(X)
        self.assertAlmostEqual(Y[0], 0.0)

        grad_in = tanh.backward(np.array([1.0]))
        self.assertAlmostEqual(grad_in[0], 1.0)

    def test_softmax_numerical_stability(self) -> None:
        softmax = Softmax()
        # Large logits that would overflow naive exp(x)
        large_logits = np.array([[1000.0, 1000.0, 1000.0]])
        probs = softmax.forward(large_logits)
        np.testing.assert_allclose(probs, np.array([[1/3, 1/3, 1/3]]))
        self.assertAlmostEqual(np.sum(probs), 1.0)


if __name__ == "__main__":
    unittest.main()
