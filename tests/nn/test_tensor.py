"""
Unit tests for Tensor container.
"""

import unittest
import numpy as np
from nysi.nn.tensor import Tensor


class TestTensor(unittest.TestCase):

    def test_tensor_creation_and_shape(self) -> None:
        data = [[1.0, 2.0], [3.0, 4.0]]
        t = Tensor(data, requires_grad=True)
        self.assertEqual(t.shape, (2, 2))
        self.assertEqual(t.ndim, 2)
        self.assertIsNotNone(t.grad)
        self.assertEqual(t.grad.shape, (2, 2))
        np.testing.assert_array_equal(t.grad, np.zeros((2, 2)))

    def test_tensor_zero_grad(self) -> None:
        t = Tensor([1.0, 2.0, 3.0])
        t.grad += np.array([0.5, -1.2, 3.0])
        self.assertTrue(np.any(t.grad != 0))
        t.zero_grad()
        np.testing.assert_array_equal(t.grad, np.zeros(3))


if __name__ == "__main__":
    unittest.main()
