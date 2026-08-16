"""
Unit tests for NativeEngine C/C++ SIMD wrapper and NumPy fallback.
"""

import unittest
import numpy as np
from nysi.native.wrapper import NativeEngine


class TestNative(unittest.TestCase):

    def test_native_engine_availability_check(self) -> None:
        available = NativeEngine.is_available()
        self.assertIsInstance(available, bool)

    def test_matmul_numerical_equivalence(self) -> None:
        np.random.seed(42)
        A = np.random.randn(4, 8)
        B = np.random.randn(8, 6)

        expected = np.matmul(A, B)
        actual = NativeEngine.matmul(A, B)

        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_softmax_numerical_equivalence(self) -> None:
        np.random.seed(42)
        X = np.random.randn(3, 5)

        max_vals = np.max(X, axis=-1, keepdims=True)
        e_x = np.exp(X - max_vals)
        expected = e_x / np.sum(e_x, axis=-1, keepdims=True)

        actual = NativeEngine.softmax(X)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
