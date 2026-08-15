"""
Comprehensive Unit & Integration Tests for Language Model Head.
"""

import unittest
import numpy as np

from nysi.nn.grad_check import check_gradient
from nysi.nn.lm_head import LanguageModelHead
from nysi.nn.losses import MSELoss


class TestLanguageModelHead(unittest.TestCase):

    def setUp(self) -> None:
        np.random.seed(42)

    def test_initialization_and_attributes(self) -> None:
        lm_head = LanguageModelHead(d_model=16, vocab_size=100, seed=42)
        self.assertEqual(lm_head.d_model, 16)
        self.assertEqual(lm_head.vocab_size, 100)

    def test_parameter_shapes(self) -> None:
        lm_head = LanguageModelHead(d_model=16, vocab_size=300, seed=42)
        params = lm_head.parameters()
        self.assertEqual(len(params), 2)  # W_vocab, b_vocab
        self.assertEqual(lm_head.proj.weights.shape, (16, 300))
        self.assertEqual(lm_head.proj.bias.shape, (300,))

    def test_2d_and_3d_forward(self) -> None:
        lm_head = LanguageModelHead(d_model=8, vocab_size=50, seed=42)
        H_2d = np.random.randn(4, 8)
        logits_2d = lm_head.forward(H_2d)
        self.assertEqual(logits_2d.shape, (4, 50))

        H_3d = np.random.randn(2, 4, 8)
        logits_3d = lm_head.forward(H_3d)
        self.assertEqual(logits_3d.shape, (2, 4, 50))

    def test_backward_shapes(self) -> None:
        lm_head = LanguageModelHead(d_model=8, vocab_size=20, seed=42)
        H_3d = np.random.randn(2, 4, 8)
        _ = lm_head.forward(H_3d)
        grad_H = lm_head.backward(np.ones((2, 4, 20)))
        self.assertEqual(grad_H.shape, (2, 4, 8))

    def test_finite_difference_gradient_check(self) -> None:
        lm_head = LanguageModelHead(d_model=4, vocab_size=10, seed=42)
        loss_fn = MSELoss()
        H = np.random.default_rng(42).normal(size=(3, 4))
        Logits_target = np.random.default_rng(43).normal(size=(3, 10))

        passed, errors = check_gradient(lm_head, loss_fn, H, Logits_target, eps=1e-7, threshold=1e-5)
        self.assertTrue(passed, f"LanguageModelHead gradient check failed. Max Rel Error: {max(errors):.2e}")
        self.assertLess(max(errors), 1e-5)

    def test_numerical_stability(self) -> None:
        lm_head = LanguageModelHead(d_model=4, vocab_size=10, seed=42)
        H_large = np.array([
            [-1000.0, 500.0, -100.0, 0.0],
            [100.0, -500.0, 1000.0, 50.0],
        ])
        logits = lm_head.forward(H_large)
        self.assertFalse(np.isnan(logits).any())
        self.assertFalse(np.isinf(logits).any())


if __name__ == "__main__":
    unittest.main()
